"""Optional native C++ CPU backend and extension loader.

The native engine is built from ``native/cpp`` using CMake + pybind11 and is
entirely optional: when the extension is absent this module reports an honest
status and the device manager falls back to the NumPy reference backend.
"""

from __future__ import annotations

import glob
import importlib
import importlib.util
import os
import pathlib
import threading

import numpy as np

from .base import ExecutionBackend, UnsupportedOperationError
from .config import ExecutionConfig, default_cpu_threads

_LOCK = threading.Lock()
_STATUS: dict | None = None
_BLAS_CONFIGURED = False
_ENV_VAR = "NEURALPY_NATIVE_LIB"


def _candidate_paths() -> list[str]:
    paths: list[str] = []
    env_path = os.environ.get(_ENV_VAR)
    if env_path:
        paths.append(env_path)
    package_dir = pathlib.Path(__file__).resolve().parent
    repo_native = package_dir.parent.parent / "native" / "cpp" / "build"
    for directory in (package_dir, repo_native):
        for pattern in ("_neuralpy_cpu*.so", "_neuralpy_cpu*.pyd", "_neuralpy_cpu*.dylib"):
            paths.extend(sorted(glob.glob(str(directory / pattern))))
    return paths


def _load_extension():
    """Return ``(module, description)`` or raise ``ImportError``/``OSError``."""
    for path in _candidate_paths():
        if not os.path.isfile(path):
            continue
        name = "_neuralpy_cpu"
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, path
    # Also allow an extension placed on sys.path (e.g. custom installation).
    try:
        module = importlib.import_module("_neuralpy_cpu")
        return module, getattr(module, "__file__", "<sys.path>")
    except ImportError:
        pass
    raise ImportError(
        "NeuralPy native CPU extension is not built. "
        "Build it with: python scripts/build_native.py"
    )


def native_status(refresh: bool = False) -> dict:
    """Return cached native extension availability and metadata.

    The result always has ``available`` (bool), ``module`` (module or None),
    ``path`` (str or None) and ``error`` (str or None).
    """
    global _STATUS
    if _STATUS is not None and not refresh:
        return _STATUS
    with _LOCK:
        if _STATUS is not None and not refresh:
            return _STATUS
        try:
            module, path = _load_extension()
        except Exception as exc:  # pragma: no cover - depends on local build
            _STATUS = {
                "available": False,
                "module": None,
                "path": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
        else:
            _STATUS = {
                "available": True,
                "module": module,
                "path": path,
                "error": None,
            }
        return _STATUS


def clear_native_cache() -> None:
    """Forget cached extension status (mainly for tests/build reloads)."""
    global _STATUS, _BLAS_CONFIGURED
    with _LOCK:
        _STATUS = None
        _BLAS_CONFIGURED = False


def native_available() -> bool:
    return bool(native_status()["available"])


def _configure_blas_once(ext) -> None:
    global _BLAS_CONFIGURED
    if _BLAS_CONFIGURED:
        return
    with _LOCK:
        if _BLAS_CONFIGURED:
            return
        # Prefer the BLAS wheel bundled with NumPy/SciPy when no system BLAS
        # is installed; the C++ loader also probes system libraries/process.
        candidates = []
        try:
            numpy_root = pathlib.Path(np.__file__).resolve().parent.parent
            libs_dir = numpy_root / "numpy.libs"
            if libs_dir.is_dir():
                for pattern in ("libscipy_openblas*.so*", "libopenblas*.so*", "libcblas*.so*"):
                    candidates.extend(sorted(glob.glob(str(libs_dir / pattern))))
        except Exception:
            pass
        env_blas = os.environ.get("NEURALPY_BLAS_LIB")
        if env_blas:
            candidates.insert(0, env_blas)
        if hasattr(ext, "configure_blas"):
            for candidate in candidates:
                try:
                    ext.configure_blas(str(candidate))
                except Exception:
                    continue
                try:
                    if ext.blas_info() != "builtin-gemm":
                        break
                except Exception:
                    break
            else:
                try:
                    ext.configure_blas("")
                except Exception:
                    pass
        _BLAS_CONFIGURED = True


class NativeCPUBackend(ExecutionBackend):
    """Compiled C++17 CPU engine (float32/float64 dense/activation/loss/optimizer kernels)."""

    name = "native-cpu"
    device = "cpu"
    is_reference = False
    prefers_native_ops = True

    def __init__(
        self,
        config: ExecutionConfig | None = None,
        *,
        selection_reason: str | None = None,
        _module=None,
    ):
        if config is None:
            config = ExecutionConfig(device="cpu")
        super().__init__(config)
        if _module is None:
            status = native_status()
            if not status["available"]:
                raise ImportError(status["error"] or "native extension unavailable")
            module = status["module"]
        else:
            module = _module
        self._module = module
        self._selection_reason = selection_reason
        self._resolved_device = "cpu"
        _configure_blas_once(module)
        resolved_threads = int(
            config.cpu_threads if config.cpu_threads is not None else default_cpu_threads()
        )
        if hasattr(module, "set_num_threads"):
            module.set_num_threads(resolved_threads)
        if hasattr(module, "set_blas_threads"):
            # Keep the BLAS pool aligned with OpenMP so the elementwise/bias
            # stages are not starved by spinning BLAS workers. OpenBLAS thread
            # count is process-global, so the most recently created native
            # backend determines both pools' thread count.
            module.set_blas_threads(resolved_threads)

    # --------------------------------------------------------------- metadata
    def capabilities(self) -> dict:
        info = {}
        try:
            raw = self._module.info()
            info.update(raw)
        except Exception as exc:  # pragma: no cover - defensive
            info["info_error"] = str(exc)
        info.setdefault("kind", "native")
        info["accelerated"] = True
        info["native_extension"] = True
        info["extension_path"] = native_status().get("path")
        try:
            info["active_threads"] = int(self._module.get_num_threads())
        except Exception:
            info["active_threads"] = self.config.cpu_threads or default_cpu_threads()
        return info

    # ------------------------------------------------------------- validation
    _FLOAT_DTYPES = (np.dtype(np.float32), np.dtype(np.float64))

    @classmethod
    def _is_float(cls, arr) -> bool:
        return isinstance(arr, np.ndarray) and arr.dtype in cls._FLOAT_DTYPES

    @classmethod
    def _require_float(cls, name, arr, *, ndim=None, allow_none=False):
        if arr is None:
            if allow_none:
                return None
            raise UnsupportedOperationError(f"{name} is required")
        if not isinstance(arr, np.ndarray):
            arr = np.asarray(arr)
        if arr.dtype not in cls._FLOAT_DTYPES:
            raise UnsupportedOperationError(
                f"native {name} requires float32 or float64 arrays, got dtype {arr.dtype}"
            )
        if not arr.flags.c_contiguous:
            raise UnsupportedOperationError(f"native {name} requires a C-contiguous array")
        if ndim is not None and arr.ndim != ndim:
            raise UnsupportedOperationError(
                f"native {name} requires {ndim}-D array, got shape {arr.shape}"
            )
        return arr

    @classmethod
    def _require_same_dtype(cls, name, *arrays):
        dtype = None
        for arr in arrays:
            if arr is None:
                continue
            if dtype is None:
                dtype = arr.dtype
            elif arr.dtype != dtype:
                raise UnsupportedOperationError(
                    f"native {name} requires matching dtypes, got {dtype} and {arr.dtype}"
                )

    @classmethod
    def _require_bool(cls, name, arr):
        if not isinstance(arr, np.ndarray):
            arr = np.asarray(arr)
        if arr.dtype != np.bool_:
            raise UnsupportedOperationError(f"native {name} requires bool array")
        if not arr.flags.c_contiguous:
            raise UnsupportedOperationError(f"native {name} requires a C-contiguous array")
        return arr

    # ---------------------------------------------------------------- dense
    def dense_forward(self, x, weight, bias=None):
        x = self._require_float("dense input", x, ndim=2)
        w = self._require_float("dense weight", weight, ndim=2)
        b = self._require_float("dense bias", bias, ndim=1, allow_none=True)
        self._require_same_dtype("dense input/weight/bias", x, w, b)
        if x.shape[1] != w.shape[0]:
            raise UnsupportedOperationError("dense input/weight shapes do not match")
        if b is not None and b.shape[0] != w.shape[1]:
            raise UnsupportedOperationError("dense bias shape does not match weight")
        return self._module.dense_forward(x, w, b)

    def dense_backward(self, grad, x, weight, weight_grad, bias_grad=None, overwrite_weight_grad=False):
        grad = self._require_float("dense grad", grad, ndim=2)
        x = self._require_float("dense input", x, ndim=2)
        w = self._require_float("dense weight", weight, ndim=2)
        wg = self._require_float("dense weight_grad", weight_grad, ndim=2)
        bg = self._require_float("dense bias_grad", bias_grad, ndim=1, allow_none=True)
        self._require_same_dtype("dense grad/input/weight/weight_grad", grad, x, w, wg, bg)
        if grad.shape[1] != w.shape[1] or x.shape[0] != grad.shape[0] or x.shape[1] != w.shape[0]:
            raise UnsupportedOperationError("dense backward shapes do not match")
        if wg.shape != w.shape:
            raise UnsupportedOperationError("dense weight_grad shape does not match weight")
        if bg is not None and bg.shape[0] != w.shape[1]:
            raise UnsupportedOperationError("dense bias_grad shape does not match weight")
        if not wg.flags.writeable or (bg is not None and not bg.flags.writeable):
            raise UnsupportedOperationError("dense gradient buffers must be writeable")
        return self._module.dense_backward(grad, x, w, wg, bg, bool(overwrite_weight_grad))

    # ---------------------------------------------------------- activations
    def relu_forward(self, x):
        x = self._require_float("relu input", x)
        return self._module.relu_forward(x)

    def relu_backward(self, grad, mask):
        grad = self._require_float("relu grad", grad)
        mask = self._require_bool("relu mask", mask)
        if mask.shape != grad.shape:
            raise UnsupportedOperationError("relu mask shape does not match gradient")
        return self._module.relu_backward(grad, mask)

    def leaky_relu_forward(self, x, alpha: float):
        x = self._require_float("leaky_relu input", x)
        return self._module.leaky_relu_forward(x, float(alpha))

    def leaky_relu_backward(self, grad, slope):
        grad = self._require_float("leaky_relu grad", grad)
        slope = self._require_float("leaky_relu slope", slope)
        self._require_same_dtype("leaky_relu grad/slope", grad, slope)
        if slope.shape != grad.shape:
            raise UnsupportedOperationError("leaky_relu slope shape does not match gradient")
        return self._module.leaky_relu_backward(grad, slope)

    def sigmoid_forward(self, x):
        x = self._require_float("sigmoid input", x)
        return self._module.sigmoid_forward(x)

    def sigmoid_backward(self, grad, out):
        grad = self._require_float("sigmoid grad", grad)
        out = self._require_float("sigmoid output", out)
        self._require_same_dtype("sigmoid grad/output", grad, out)
        return self._module.sigmoid_backward(grad, out)

    def tanh_forward(self, x):
        x = self._require_float("tanh input", x)
        return self._module.tanh_forward(x)

    def tanh_backward(self, grad, out):
        grad = self._require_float("tanh grad", grad)
        out = self._require_float("tanh output", out)
        self._require_same_dtype("tanh grad/output", grad, out)
        return self._module.tanh_backward(grad, out)

    def gelu_forward(self, x):
        x = self._require_float("gelu input", x)
        return self._module.gelu_forward(x)

    def gelu_backward(self, grad, x, tanh_u):
        grad = self._require_float("gelu grad", grad)
        x = self._require_float("gelu input", x)
        tanh_u = self._require_float("gelu tanh_u", tanh_u)
        self._require_same_dtype("gelu grad/input/tanh_u", grad, x, tanh_u)
        return self._module.gelu_backward(grad, x, tanh_u)

    def softmax_forward(self, x, axis: int = -1):
        x = self._require_float("softmax input", x)
        if x.ndim == 0 or x.size == 0:
            raise UnsupportedOperationError("native softmax requires a non-empty array")
        norm_axis = axis if axis >= 0 else x.ndim + axis
        if norm_axis != x.ndim - 1:
            raise UnsupportedOperationError("native softmax supports only the last axis")
        return self._module.softmax_forward(x)

    def softmax_backward(self, grad, out, axis: int = -1):
        grad = self._require_float("softmax grad", grad)
        out = self._require_float("softmax output", out)
        self._require_same_dtype("softmax grad/output", grad, out)
        if grad.shape != out.shape or out.ndim == 0 or out.size == 0:
            raise UnsupportedOperationError("native softmax backward shape mismatch")
        norm_axis = axis if axis >= 0 else out.ndim + axis
        if norm_axis != out.ndim - 1:
            raise UnsupportedOperationError("native softmax backward supports only the last axis")
        return self._module.softmax_backward(grad, out)

    # --------------------------------------------------------------- losses
    def mse_loss(self, pred, target):
        p = self._require_float("mse prediction", pred)
        t = self._require_float("mse target", target)
        self._require_same_dtype("mse prediction/target", p, t)
        if p.shape != t.shape or p.size == 0:
            raise UnsupportedOperationError("native mse requires matching non-empty shapes")
        return self._module.mse_loss(p, t)

    def mae_loss(self, pred, target):
        p = self._require_float("mae prediction", pred)
        t = self._require_float("mae target", target)
        self._require_same_dtype("mae prediction/target", p, t)
        if p.shape != t.shape or p.size == 0:
            raise UnsupportedOperationError("native mae requires matching non-empty shapes")
        return self._module.mae_loss(p, t)

    def huber_loss(self, pred, target, delta: float):
        p = self._require_float("huber prediction", pred)
        t = self._require_float("huber target", target)
        self._require_same_dtype("huber prediction/target", p, t)
        if p.shape != t.shape or p.size == 0:
            raise UnsupportedOperationError("native huber requires matching non-empty shapes")
        return self._module.huber_loss(p, t, float(delta))

    def cross_entropy_loss(
        self,
        logits,
        labels,
        label_smoothing: float = 0.0,
        class_weights=None,
        ignore_index=None,
    ):
        z = self._require_float("cross_entropy logits", logits, ndim=2)
        if not isinstance(labels, np.ndarray):
            labels = np.asarray(labels)
        if labels.dtype != np.int64 or not labels.flags.c_contiguous:
            raise UnsupportedOperationError("native cross_entropy requires contiguous int64 labels")
        if z.size == 0 or labels.ndim != 1 or labels.shape[0] != z.shape[0]:
            raise UnsupportedOperationError("native cross_entropy shape mismatch")
        if class_weights is not None:
            class_weights = self._require_float("cross_entropy class_weights", class_weights, ndim=1)
            self._require_same_dtype("cross_entropy logits/class_weights", z, class_weights)
            if class_weights.shape[0] != z.shape[1]:
                raise UnsupportedOperationError("native cross_entropy class_weights length mismatch")
        if ignore_index is not None:
            if (
                isinstance(ignore_index, (bool, np.bool_))
                or not isinstance(ignore_index, (int, np.integer))
            ):
                raise UnsupportedOperationError("invalid ignore_index")
            ignore_index = int(ignore_index)
        try:
            return self._module.cross_entropy_loss(
                z, labels, float(label_smoothing), class_weights, ignore_index
            )
        except ValueError as exc:
            raise UnsupportedOperationError(f"native cross_entropy rejected input: {exc}") from exc

    def binary_cross_entropy_loss(self, logits, targets):
        z = self._require_float("bce prediction", logits)
        t = self._require_float("bce target", targets)
        self._require_same_dtype("bce prediction/target", z, t)
        if z.shape != t.shape or z.size == 0:
            raise UnsupportedOperationError("native bce requires matching non-empty shapes")
        return self._module.binary_cross_entropy_loss(z, t)

    # ------------------------------------------------------------- optimizers
    def optimizer_step(self, optimizer, eligible):
        from ..optimizers.adam import Adam
        from ..optimizers.adamw import AdamW
        from ..optimizers.rmsprop import RMSProp
        from ..optimizers.sgd import SGD

        kind = type(optimizer)
        if kind is SGD:
            mode = "sgd"
        elif kind is AdamW:
            mode = "adamw"
        elif kind is Adam:
            mode = "adam"
        elif kind is RMSProp:
            mode = "rmsprop"
        else:
            return False

        # Validate every parameter and state array before mutating anything so
        # a fallback can run the reference loop on untouched data/state.
        prepared = []
        for name, param, grad in eligible:
            data = param.data
            if (
                not isinstance(data, np.ndarray)
                or not isinstance(grad, np.ndarray)
                or data.dtype not in self._FLOAT_DTYPES
                or grad.dtype != data.dtype
                or not data.flags.c_contiguous
                or not grad.flags.c_contiguous
                or data.shape != grad.shape
                or not data.flags.writeable
            ):
                return False
            state = optimizer.state.get(name)
            if state is not None and not isinstance(state, dict):
                return False
            if state is None:
                state = {}
                create_state = True
            else:
                create_state = False
            item = {
                "name": name,
                "param": param,
                "data": data,
                "grad": grad,
                "state": state,
                "create_state": create_state,
            }
            if mode == "sgd":
                buf = state.get("momentum_buffer") if optimizer.momentum != 0.0 else None
                if buf is not None and (
                    not isinstance(buf, np.ndarray)
                    or buf.dtype != data.dtype
                    or not buf.flags.c_contiguous
                    or buf.shape != data.shape
                    or not buf.flags.writeable
                ):
                    return False
                item["buffer"] = buf
                item["new_buffer"] = buf is None and optimizer.momentum != 0.0
                # Do not allocate yet; just verify allocation will succeed.
            elif mode in ("adam", "adamw"):
                m = state.get("exp_avg")
                v = state.get("exp_avg_sq")
                # Reference Adam either initialises both moments together or
                # requires both to already exist; let the reference handle
                # unusual partial state dicts.
                if (m is None) != (v is None):
                    return False
                vmax = state.get("max_exp_avg_sq") if optimizer.amsgrad else None
                for arr in (m, v, vmax):
                    if arr is not None and (
                        not isinstance(arr, np.ndarray)
                        or arr.dtype != data.dtype
                        or not arr.flags.c_contiguous
                        or arr.shape != data.shape
                        or not arr.flags.writeable
                    ):
                        return False
                item["m"] = m
                item["v"] = v
                item["vmax"] = vmax
                item["new_m"] = m is None
                item["new_v"] = v is None
                item["new_vmax"] = vmax is None and bool(optimizer.amsgrad)
                item["update_max"] = vmax is not None
            else:  # rmsprop
                sq = state.get("square_avg")
                grad_avg = state.get("grad_avg") if optimizer.centered else None
                buf = state.get("momentum_buffer") if optimizer.momentum > 0.0 else None
                for arr in (sq, grad_avg, buf):
                    if arr is not None and (
                        not isinstance(arr, np.ndarray)
                        or arr.dtype != data.dtype
                        or not arr.flags.c_contiguous
                        or arr.shape != data.shape
                        or not arr.flags.writeable
                    ):
                        return False
                item["sq"] = sq
                item["grad_avg"] = grad_avg
                item["buffer"] = buf
                item["new_sq"] = sq is None
                item["new_grad_avg"] = grad_avg is None and bool(optimizer.centered)
                item["new_buffer"] = buf is None and optimizer.momentum > 0.0
            prepared.append(item)

        # All validation passed: perform the updates.
        mod = self._module
        if mode == "sgd":
            lr = optimizer.lr
            momentum = optimizer.momentum
            dampening = optimizer.dampening
            nesterov = optimizer.nesterov
            for item in prepared:
                data, grad, state = item["data"], item["grad"], item["state"]
                wd = optimizer.weight_decay if (optimizer.weight_decay > 0.0 and item["param"].decay) else 0.0
                if item["new_buffer"]:
                    buf = np.empty_like(data)
                    first_step = True
                else:
                    buf = item["buffer"]
                    first_step = False
                mod.sgd_step(
                    data, grad, buf, float(lr), float(momentum), float(dampening),
                    bool(nesterov), float(wd), bool(first_step),
                )
                if item["create_state"]:
                    optimizer.state[item["name"]] = state
                if item["new_buffer"]:
                    state["momentum_buffer"] = buf
                if item["param"].mask is not None:
                    item["param"].apply_mask()
        elif mode in ("adam", "adamw"):
            beta1, beta2 = optimizer.betas
            lr = optimizer.lr
            eps = optimizer.eps
            for item in prepared:
                data, grad, state = item["data"], item["grad"], item["state"]
                step = int(state.get("step", 0)) + 1
                m = np.zeros_like(data) if item["new_m"] else item["m"]
                v = np.zeros_like(data) if item["new_v"] else item["v"]
                if optimizer.amsgrad:
                    if item["new_vmax"]:
                        vmax = np.empty_like(v)
                    else:
                        vmax = item["vmax"]
                else:
                    vmax = None
                bias1 = 1.0 - beta1 ** step
                bias2 = 1.0 - beta2 ** step
                sqrt_bias2 = float(np.sqrt(bias2))
                offset = eps * sqrt_bias2
                scale = lr * sqrt_bias2 / bias1
                coupled = bool(optimizer._coupled_weight_decay)
                wd = optimizer.weight_decay if (coupled and optimizer.weight_decay > 0.0 and item["param"].decay) else 0.0
                if not coupled and optimizer.weight_decay > 0.0 and item["param"].decay:
                    decay_factor = 1.0 - lr * optimizer.weight_decay
                else:
                    decay_factor = 1.0
                mod.adam_step(
                    data, grad, m, v, vmax,
                    float(lr), float(beta1), float(beta2), float(eps), int(step),
                    float(wd), bool(coupled), float(decay_factor),
                    bool(item["update_max"]), bool(optimizer.amsgrad),
                )
                if item["create_state"]:
                    optimizer.state[item["name"]] = state
                state["step"] = step
                state["exp_avg"] = m
                state["exp_avg_sq"] = v
                if vmax is not None:
                    state["max_exp_avg_sq"] = vmax
                if item["param"].mask is not None:
                    item["param"].apply_mask()
        else:  # rmsprop
            for item in prepared:
                data, grad, state = item["data"], item["grad"], item["state"]
                sq = np.zeros_like(data) if item["new_sq"] else item["sq"]
                grad_avg = (
                    np.zeros_like(data)
                    if item["new_grad_avg"]
                    else item["grad_avg"]
                )
                if optimizer.momentum > 0.0:
                    buf = np.zeros_like(data) if item["new_buffer"] else item["buffer"]
                else:
                    buf = None
                wd = optimizer.weight_decay if (optimizer.weight_decay > 0.0 and item["param"].decay) else 0.0
                mod.rmsprop_step(
                    data, grad, sq, grad_avg, buf,
                    float(optimizer.lr), float(optimizer.alpha), float(optimizer.eps),
                    float(optimizer.momentum), bool(optimizer.centered),
                    float(wd),
                )
                if item["create_state"]:
                    optimizer.state[item["name"]] = state
                state["square_avg"] = sq
                if optimizer.centered:
                    state["grad_avg"] = grad_avg
                if optimizer.momentum > 0.0:
                    state["momentum_buffer"] = buf
                if item["param"].mask is not None:
                    item["param"].apply_mask()
        return True


__all__ = [
    "NativeCPUBackend",
    "native_available",
    "native_status",
    "clear_native_cache",
]

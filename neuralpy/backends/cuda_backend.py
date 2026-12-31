"""Optional CUDA execution backend (genuine GPU compute).

The backend has two layers:

* **Op-level methods** (:class:`CudaBackend`) mirror the native CPU protocol
  (``dense_forward``, ``relu_backward``, ``mse_loss``, ``optimizer_step`` ...).
  Each call stages host arrays onto the device, runs a CUDA kernel or cuBLAS
  GEMM, and copies the result back.  They integrate transparently with every
  existing NeuralPy layer/loss/optimizer through the ``prefers_native_ops``
  dispatch, and are the basis for numerical-parity tests.

* **A device-resident sequential executor** (:class:`CudaSequentialExecutor`)
  keeps parameters and activations on the GPU across a whole forward/backward
  pass, so a training step only transfers the batch, the logits/gradient and
  the weight gradients instead of every intermediate tensor.  It is used
  automatically by :class:`~neuralpy.core.model.Sequential` when the model is a
  supported stack of ``Dense`` + activation layers.

CUDA compute is float32 only (consumer GPUs have poor float64 throughput).
Requests for float64 raise :class:`UnsupportedOperationError`, which the layer
dispatch turns into a NumPy fallback, so float64 models keep working.
"""

from __future__ import annotations

import contextlib
import ctypes
import glob
import importlib.util
import os
import pathlib
import threading
import weakref

import numpy as np

from .base import ExecutionBackend, UnsupportedOperationError
from .config import ExecutionConfig
from .memory import OutOfMemoryError, cuda_memory_info, memory_manager

_LOCK = threading.RLock()
_STATUS: dict | None = None
_PRELOAD_DONE = False
_ENV_VAR = "NEURALPY_CUDA_LIB"
_ENV_LIBDIR = "NEURALPY_CUDA_LIBDIR"


def _candidate_paths() -> list[str]:
    paths: list[str] = []
    env_path = os.environ.get(_ENV_VAR)
    if env_path:
        paths.append(env_path)
    package_dir = pathlib.Path(__file__).resolve().parent
    repo_native = package_dir.parent.parent / "native" / "cuda" / "build"
    for directory in (package_dir, repo_native):
        for pattern in ("_neuralpy_cuda*.so", "_neuralpy_cuda*.pyd", "_neuralpy_cuda*.dylib"):
            paths.extend(sorted(glob.glob(str(directory / pattern))))
    return paths


def _preload_cuda_libraries() -> None:
    """Best-effort ``RTLD_GLOBAL`` preload of libcudart/libcublas.

    The extension is linked with an rpath pointing at the toolkit's ``lib``
    directory when built with ``scripts/build_cuda.py``.  When it is not (for
    example a hand-built extension), preloading the libraries here lets the
    dynamic linker resolve the symbols at import time.
    """
    global _PRELOAD_DONE
    with _LOCK:
        if _PRELOAD_DONE:
            return
        _PRELOAD_DONE = True
    dirs: list[pathlib.Path] = []
    env_dir = os.environ.get(_ENV_LIBDIR)
    if env_dir:
        dirs.append(pathlib.Path(env_dir))
    for path in _candidate_paths():
        dirs.append(pathlib.Path(path).resolve().parent)
    for name in ("libcudart.so.13", "libcudart.so", "libcublas.so.13", "libcublas.so"):
        for directory in dirs:
            candidate = directory / name
            if candidate.is_file():
                try:
                    ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
                break
        else:
            try:
                ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass


def _load_extension():
    _preload_cuda_libraries()
    for path in _candidate_paths():
        if not os.path.isfile(path):
            continue
        spec = importlib.util.spec_from_file_location("_neuralpy_cuda", path)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, path
    try:
        module = importlib.import_module("_neuralpy_cuda")
        return module, getattr(module, "__file__", "<sys.path>")
    except ImportError:
        pass
    raise ImportError(
        "NeuralPy CUDA extension is not built. Build it with: python scripts/build_cuda.py"
    )


def cuda_status(refresh: bool = False) -> dict:
    """Return cached CUDA extension availability and metadata."""
    global _STATUS
    if _STATUS is not None and not refresh:
        return _STATUS
    with _LOCK:
        if _STATUS is not None and not refresh:
            return _STATUS
        try:
            module, path = _load_extension()
            info = dict(module.info())
            _STATUS = {
                "available": True,
                "module": module,
                "path": path,
                "error": None,
                "info": info,
                "device_count": int(info.get("device_count", 0)),
            }
        except Exception as exc:  # pragma: no cover - depends on local build
            _STATUS = {
                "available": False,
                "module": None,
                "path": None,
                "error": f"{type(exc).__name__}: {exc}",
                "info": {},
                "device_count": 0,
            }
        return _STATUS


def clear_cuda_cache() -> None:
    global _STATUS, _PRELOAD_DONE
    with _LOCK:
        _STATUS = None
        _PRELOAD_DONE = False


def cuda_available() -> bool:
    return bool(cuda_status()["available"])


def cuda_extension():
    """Return the loaded CUDA extension module, or ``None`` when unavailable."""
    status = cuda_status()
    return status["module"] if status["available"] else None


def _require_f32(name, arr, *, ndim=None, allow_none=False):
    if arr is None:
        if allow_none:
            return None
        raise UnsupportedOperationError(f"{name} is required")
    if not isinstance(arr, np.ndarray):
        arr = np.asarray(arr)
    if arr.dtype != np.float32:
        raise UnsupportedOperationError(
            f"CUDA {name} requires float32 arrays, got dtype {arr.dtype}"
        )
    if not arr.flags.c_contiguous:
        raise UnsupportedOperationError(f"CUDA {name} requires a C-contiguous array")
    if ndim is not None and arr.ndim != ndim:
        raise UnsupportedOperationError(
            f"CUDA {name} requires {ndim}-D array, got shape {arr.shape}"
        )
    return arr


class CudaBackend(ExecutionBackend):
    """Genuine GPU backend backed by the ``_neuralpy_cuda`` extension."""

    name = "cuda"
    device = "cuda"
    is_reference = False
    prefers_native_ops = True

    def __init__(self, config: ExecutionConfig | None = None, *, selection_reason: str | None = None,
                 device_index: int = 0, _module=None):
        if config is None:
            config = ExecutionConfig(device="cuda")
        super().__init__(config)
        if _module is None:
            status = cuda_status()
            if not status["available"]:
                raise ImportError(status["error"] or "CUDA extension unavailable")
            module = status["module"]
        else:
            module = _module
        self._ext = module
        self._selection_reason = selection_reason
        self._device_index = int(device_index)
        self._resolved_device = "cuda"
        try:
            self._ext.set_device(self._device_index)
        except Exception:
            pass
        self._pool = memory_manager().gpu_pool()
        if self._pool is None:
            # Fall back to a private pool if the shared one is unavailable.
            from .memory import BufferPool

            self._pool = BufferPool(self._ext.malloc_bytes, self._ext.free_bytes, name="cuda-private")
        memory_manager().set_gpu_fraction(config.gpu_memory_fraction)

    # --------------------------------------------------------------- metadata
    def capabilities(self) -> dict:
        info = {}
        try:
            info.update(dict(self._ext.info()))
        except Exception as exc:  # pragma: no cover - defensive
            info["info_error"] = str(exc)
        info.setdefault("kind", "cuda")
        info["accelerated"] = True
        info["device_index"] = self._device_index
        mem = cuda_memory_info(self._device_index)
        if mem is not None:
            info["free_memory"] = mem.free_bytes
            info["total_memory"] = mem.total_bytes
        return info

    @property
    def available(self) -> bool:
        return True

    # ------------------------------------------------------------- staging
    @contextlib.contextmanager
    def _staged(self, *arrays):
        handles = []
        try:
            for arr in arrays:
                if arr is None:
                    handles.append(None)
                    continue
                ptr = self._pool.acquire(arr.nbytes)
                self._ext.upload(ptr, arr)
                handles.append(ptr)
            yield handles
        finally:
            for arr, ptr in zip(arrays, handles):
                if ptr is not None:
                    self._pool.release(ptr, arr.nbytes)

    def _alloc(self, shape, dtype=np.float32):
        out = np.empty(shape, dtype=dtype)
        ptr = self._pool.acquire(out.nbytes)
        return ptr, out

    def _free(self, ptr, out):
        self._pool.release(ptr, out.nbytes)

    # ---------------------------------------------------------------- dense
    def dense_forward(self, x, weight, bias=None):
        x = _require_f32("dense input", x, ndim=2)
        w = _require_f32("dense weight", weight, ndim=2)
        b = _require_f32("dense bias", bias, ndim=1, allow_none=True)
        if x.shape[1] != w.shape[0]:
            raise UnsupportedOperationError("dense input/weight shapes do not match")
        m, k = x.shape
        n = w.shape[1]
        if b is not None and b.shape[0] != n:
            raise UnsupportedOperationError("dense bias shape does not match weight")
        out = np.empty((m, n), dtype=np.float32)
        with self._staged(x, w, b) as (px, pw, pb):
            po = self._pool.acquire(out.nbytes)
            try:
                self._ext.dense_forward(px, pw, pb or 0, po, m, k, n, b is not None)
                self._ext.download(out, po)
            finally:
                self._pool.release(po, out.nbytes)
        return out

    def dense_backward(self, grad, x, weight, weight_grad, bias_grad=None, overwrite_weight_grad=False):
        grad = _require_f32("dense grad", grad, ndim=2)
        x = _require_f32("dense input", x, ndim=2)
        w = _require_f32("dense weight", weight, ndim=2)
        wg = _require_f32("dense weight_grad", weight_grad, ndim=2)
        bg = _require_f32("dense bias_grad", bias_grad, ndim=1, allow_none=True)
        m, k = x.shape
        n = w.shape[1]
        if grad.shape != (m, n) or wg.shape != w.shape:
            raise UnsupportedOperationError("dense backward shapes do not match")
        dx = np.empty((m, k), dtype=np.float32)
        with self._staged(grad, x, w, wg, bg) as (pg, px, pw, pwg, pbg):
            pdx = self._pool.acquire(dx.nbytes)
            try:
                self._ext.dense_backward(pg, px, pw, pwg, pbg or 0, pdx, m, k, n,
                                         bg is not None, bool(overwrite_weight_grad))
                self._ext.download(dx, pdx)
                self._ext.download(wg, pwg)
                if bg is not None:
                    self._ext.download(bg, pbg)
            finally:
                self._pool.release(pdx, dx.nbytes)
        return dx

    # ---------------------------------------------------------- activations
    def relu_forward(self, x):
        x = _require_f32("relu input", x)
        out = np.empty_like(x)
        mask = np.empty(x.shape, dtype=np.uint8)
        with self._staged(x) as (px,):
            po = self._pool.acquire(out.nbytes)
            pm = self._pool.acquire(mask.nbytes)
            try:
                self._ext.relu_forward(px, po, pm, x.size)
                self._ext.download(out, po)
                self._ext.download(mask, pm)
            finally:
                self._pool.release(po, out.nbytes)
                self._pool.release(pm, mask.nbytes)
        return out, mask.astype(bool)

    def relu_backward(self, grad, mask):
        grad = _require_f32("relu grad", grad)
        mask = np.ascontiguousarray(mask, dtype=np.uint8)
        if mask.shape != grad.shape:
            raise UnsupportedOperationError("relu mask shape does not match gradient")
        out = np.empty_like(grad)
        with self._staged(grad, mask) as (pg, pm):
            po = self._pool.acquire(out.nbytes)
            try:
                self._ext.relu_backward(pg, pm, po, grad.size)
                self._ext.download(out, po)
            finally:
                self._pool.release(po, out.nbytes)
        return out

    def leaky_relu_forward(self, x, alpha: float):
        x = _require_f32("leaky_relu input", x)
        out = np.empty_like(x)
        slope = np.empty_like(x)
        with self._staged(x) as (px,):
            po = self._pool.acquire(out.nbytes)
            ps = self._pool.acquire(slope.nbytes)
            try:
                self._ext.leaky_relu_forward(px, po, ps, x.size, float(alpha))
                self._ext.download(out, po)
                self._ext.download(slope, ps)
            finally:
                self._pool.release(po, out.nbytes)
                self._pool.release(ps, slope.nbytes)
        return out, slope

    def leaky_relu_backward(self, grad, slope):
        grad = _require_f32("leaky_relu grad", grad)
        slope = _require_f32("leaky_relu slope", slope)
        if slope.shape != grad.shape:
            raise UnsupportedOperationError("leaky_relu slope shape does not match gradient")
        out = np.empty_like(grad)
        with self._staged(grad, slope) as (pg, ps):
            po = self._pool.acquire(out.nbytes)
            try:
                self._ext.leaky_relu_backward(pg, ps, po, grad.size)
                self._ext.download(out, po)
            finally:
                self._pool.release(po, out.nbytes)
        return out

    def sigmoid_forward(self, x):
        x = _require_f32("sigmoid input", x)
        return self._elementwise("sigmoid_forward", x)

    def sigmoid_backward(self, grad, out):
        grad = _require_f32("sigmoid grad", grad)
        out = _require_f32("sigmoid output", out)
        return self._elementwise2("sigmoid_backward", grad, out)

    def tanh_forward(self, x):
        x = _require_f32("tanh input", x)
        return self._elementwise("tanh_forward", x)

    def tanh_backward(self, grad, out):
        grad = _require_f32("tanh grad", grad)
        out = _require_f32("tanh output", out)
        return self._elementwise2("tanh_backward", grad, out)

    def gelu_forward(self, x):
        x = _require_f32("gelu input", x)
        out = np.empty_like(x)
        tanh_u = np.empty_like(x)
        with self._staged(x) as (px,):
            po = self._pool.acquire(out.nbytes)
            pt = self._pool.acquire(tanh_u.nbytes)
            try:
                self._ext.gelu_forward(px, po, pt, x.size)
                self._ext.download(out, po)
                self._ext.download(tanh_u, pt)
            finally:
                self._pool.release(po, out.nbytes)
                self._pool.release(pt, tanh_u.nbytes)
        return out, tanh_u

    def gelu_backward(self, grad, x, tanh_u):
        grad = _require_f32("gelu grad", grad)
        x = _require_f32("gelu input", x)
        tanh_u = _require_f32("gelu tanh_u", tanh_u)
        out = np.empty_like(grad)
        with self._staged(grad, x, tanh_u) as (pg, px, pt):
            po = self._pool.acquire(out.nbytes)
            try:
                self._ext.gelu_backward(pg, px, pt, po, grad.size)
                self._ext.download(out, po)
            finally:
                self._pool.release(po, out.nbytes)
        return out

    def _elementwise(self, op, x):
        out = np.empty_like(x)
        with self._staged(x) as (px,):
            po = self._pool.acquire(out.nbytes)
            try:
                getattr(self._ext, op)(px, po, x.size)
                self._ext.download(out, po)
            finally:
                self._pool.release(po, out.nbytes)
        return out

    def _elementwise2(self, op, a, b):
        if a.shape != b.shape:
            raise UnsupportedOperationError(f"CUDA {op} shape mismatch")
        out = np.empty_like(a)
        with self._staged(a, b) as (pa, pb):
            po = self._pool.acquire(out.nbytes)
            try:
                getattr(self._ext, op)(pa, pb, po, a.size)
                self._ext.download(out, po)
            finally:
                self._pool.release(po, out.nbytes)
        return out

    def softmax_forward(self, x, axis: int = -1):
        x = _require_f32("softmax input", x)
        if x.ndim == 0 or x.size == 0:
            raise UnsupportedOperationError("CUDA softmax requires a non-empty array")
        norm_axis = axis if axis >= 0 else x.ndim + axis
        if norm_axis != x.ndim - 1:
            raise UnsupportedOperationError("CUDA softmax supports only the last axis")
        cols = x.shape[-1]
        rows = x.size // cols
        out = np.empty_like(x)
        with self._staged(x) as (px,):
            po = self._pool.acquire(out.nbytes)
            try:
                self._ext.softmax_forward(px, po, rows, cols)
                self._ext.download(out, po)
            finally:
                self._pool.release(po, out.nbytes)
        return out

    def softmax_backward(self, grad, out, axis: int = -1):
        grad = _require_f32("softmax grad", grad)
        out = _require_f32("softmax output", out)
        if grad.shape != out.shape or out.ndim == 0 or out.size == 0:
            raise UnsupportedOperationError("CUDA softmax backward shape mismatch")
        norm_axis = axis if axis >= 0 else out.ndim + axis
        if norm_axis != out.ndim - 1:
            raise UnsupportedOperationError("CUDA softmax backward supports only the last axis")
        cols = out.shape[-1]
        rows = out.size // cols
        res = np.empty_like(out)
        with self._staged(grad, out) as (pg, po):
            pr = self._pool.acquire(res.nbytes)
            try:
                self._ext.softmax_backward(pg, po, pr, rows, cols)
                self._ext.download(res, pr)
            finally:
                self._pool.release(pr, res.nbytes)
        return res

    # --------------------------------------------------------------- losses
    def _loss(self, op, pred, target, extra=()):
        p = _require_f32("loss prediction", pred)
        t = _require_f32("loss target", target)
        if p.shape != t.shape or p.size == 0:
            raise UnsupportedOperationError("CUDA loss requires matching non-empty shapes")
        grad = np.empty_like(p)
        with self._staged(p, t) as (pp, pt):
            pg = self._pool.acquire(grad.nbytes)
            try:
                loss = getattr(self._ext, op)(pp, pt, pg, p.size, *extra)
                self._ext.download(grad, pg)
            finally:
                self._pool.release(pg, grad.nbytes)
        return float(loss), grad

    def mse_loss(self, pred, target):
        return self._loss("mse_loss", pred, target)

    def mae_loss(self, pred, target):
        return self._loss("mae_loss", pred, target)

    def huber_loss(self, pred, target, delta: float):
        return self._loss("huber_loss", pred, target, (float(delta),))

    def binary_cross_entropy_loss(self, logits, targets):
        return self._loss("binary_cross_entropy_loss", logits, targets)

    def cross_entropy_loss(self, logits, labels, label_smoothing=0.0, class_weights=None,
                           ignore_index=None):
        z = _require_f32("cross_entropy logits", logits, ndim=2)
        labels = np.ascontiguousarray(labels, dtype=np.int64)
        if z.size == 0 or labels.ndim != 1 or labels.shape[0] != z.shape[0]:
            raise UnsupportedOperationError("CUDA cross_entropy shape mismatch")
        batch, classes = z.shape
        weights = None
        if class_weights is not None:
            weights = _require_f32("cross_entropy class_weights", class_weights, ndim=1)
            if weights.shape[0] != classes:
                raise UnsupportedOperationError("CUDA cross_entropy class_weights length mismatch")
        has_ignore = ignore_index is not None
        ig = int(ignore_index) if has_ignore else 0
        grad = np.empty_like(z)
        with self._staged(z, labels, weights) as (pz, pl, pw):
            pg = self._pool.acquire(grad.nbytes)
            try:
                loss = self._ext.cross_entropy_loss(
                    pz, pl, pg, batch, classes, float(label_smoothing), pw or 0,
                    weights is not None, has_ignore, ig,
                )
                self._ext.download(grad, pg)
            finally:
                self._pool.release(pg, grad.nbytes)
        return float(loss), grad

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

        prepared = []
        for name, param, grad in eligible:
            data = param.data
            if (
                not isinstance(data, np.ndarray)
                or not isinstance(grad, np.ndarray)
                or data.dtype != np.float32
                or grad.dtype != np.float32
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
            item = {"name": name, "param": param, "data": data, "grad": grad,
                    "state": state, "create_state": create_state}
            if mode == "sgd":
                buf = state.get("momentum_buffer") if optimizer.momentum != 0.0 else None
                if buf is not None and (buf.dtype != np.float32 or buf.shape != data.shape
                                        or not buf.flags.c_contiguous):
                    return False
                item["buffer"] = buf
                item["new_buffer"] = buf is None and optimizer.momentum != 0.0
            elif mode in ("adam", "adamw"):
                m = state.get("exp_avg")
                v = state.get("exp_avg_sq")
                if (m is None) != (v is None):
                    return False
                vmax = state.get("max_exp_avg_sq") if optimizer.amsgrad else None
                for arr in (m, v, vmax):
                    if arr is not None and (arr.dtype != np.float32 or arr.shape != data.shape
                                            or not arr.flags.c_contiguous):
                        return False
                item.update(m=m, v=v, vmax=vmax, new_m=m is None, new_v=v is None,
                            new_vmax=vmax is None and bool(optimizer.amsgrad),
                            update_max=vmax is not None)
            else:
                sq = state.get("square_avg")
                grad_avg = state.get("grad_avg") if optimizer.centered else None
                buf = state.get("momentum_buffer") if optimizer.momentum > 0.0 else None
                for arr in (sq, grad_avg, buf):
                    if arr is not None and (arr.dtype != np.float32 or arr.shape != data.shape
                                            or not arr.flags.c_contiguous):
                        return False
                item.update(sq=sq, grad_avg=grad_avg, buffer=buf, new_sq=sq is None,
                            new_grad_avg=grad_avg is None and bool(optimizer.centered),
                            new_buffer=buf is None and optimizer.momentum > 0.0)
            prepared.append(item)

        ext = self._ext
        if mode == "sgd":
            for item in prepared:
                data, grad, state = item["data"], item["grad"], item["state"]
                wd = optimizer.weight_decay if (optimizer.weight_decay > 0.0 and item["param"].decay) else 0.0
                buf = np.empty_like(data) if item["new_buffer"] else item["buffer"]
                first_step = item["new_buffer"]
                with self._staged(data, grad, buf) as (pd, pg, pb):
                    ext.sgd_step(pd, pg, pb or 0, data.size, float(optimizer.lr),
                                 float(optimizer.momentum), float(optimizer.dampening),
                                 bool(optimizer.nesterov), float(wd), bool(first_step),
                                 buf is not None)
                    ext.download(data, pd)
                    if buf is not None:
                        ext.download(buf, pb)
                if item["create_state"]:
                    optimizer.state[item["name"]] = state
                if item["new_buffer"]:
                    state["momentum_buffer"] = buf
                if item["param"].mask is not None:
                    item["param"].apply_mask()
        elif mode in ("adam", "adamw"):
            beta1, beta2 = optimizer.betas
            for item in prepared:
                data, grad, state = item["data"], item["grad"], item["state"]
                step = int(state.get("step", 0)) + 1
                m = np.zeros_like(data) if item["new_m"] else item["m"]
                v = np.zeros_like(data) if item["new_v"] else item["v"]
                vmax = None
                if optimizer.amsgrad:
                    vmax = np.empty_like(v) if item["new_vmax"] else item["vmax"]
                coupled = bool(optimizer._coupled_weight_decay)
                wd = optimizer.weight_decay if (coupled and optimizer.weight_decay > 0.0 and item["param"].decay) else 0.0
                if not coupled and optimizer.weight_decay > 0.0 and item["param"].decay:
                    decay_factor = 1.0 - optimizer.lr * optimizer.weight_decay
                else:
                    decay_factor = 1.0
                with self._staged(data, grad, m, v, vmax) as (pd, pg, pm, pv, pvm):
                    ext.adam_step(pd, pg, pm, pv, pvm or 0, data.size, float(optimizer.lr),
                                  float(beta1), float(beta2), float(optimizer.eps), int(step),
                                  float(wd), bool(coupled), float(decay_factor),
                                  bool(item["update_max"]), bool(optimizer.amsgrad),
                                  vmax is not None)
                    ext.download(data, pd)
                    ext.download(m, pm)
                    ext.download(v, pv)
                    if vmax is not None:
                        ext.download(vmax, pvm)
                if item["create_state"]:
                    optimizer.state[item["name"]] = state
                state["step"] = step
                state["exp_avg"] = m
                state["exp_avg_sq"] = v
                if vmax is not None:
                    state["max_exp_avg_sq"] = vmax
                if item["param"].mask is not None:
                    item["param"].apply_mask()
        else:
            for item in prepared:
                data, grad, state = item["data"], item["grad"], item["state"]
                sq = np.zeros_like(data) if item["new_sq"] else item["sq"]
                grad_avg = np.zeros_like(data) if item["new_grad_avg"] else item["grad_avg"]
                buf = None
                if optimizer.momentum > 0.0:
                    buf = np.zeros_like(data) if item["new_buffer"] else item["buffer"]
                wd = optimizer.weight_decay if (optimizer.weight_decay > 0.0 and item["param"].decay) else 0.0
                with self._staged(data, grad, sq, grad_avg, buf) as (pd, pg, psq, pga, pb):
                    ext.rmsprop_step(pd, pg, psq, pga or 0, pb or 0, data.size,
                                     float(optimizer.lr), float(optimizer.alpha),
                                     float(optimizer.eps), float(optimizer.momentum),
                                     bool(optimizer.centered), float(wd),
                                     grad_avg is not None, buf is not None)
                    ext.download(data, pd)
                    ext.download(sq, psq)
                    if grad_avg is not None:
                        ext.download(grad_avg, pga)
                    if buf is not None:
                        ext.download(buf, pb)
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

    # ------------------------------------------------------- model execution
    def model_executor(self, model):
        """Return a cached device-resident executor for ``model`` or ``None``."""
        return _executor_for(self, model)

    def invalidate_model_executor(self, model) -> None:
        with _EXEC_LOCK:
            _EXECUTORS.pop(model, None)

    def optimizer_step_for_model(self, model, optimizer, eligible):
        executor = self.model_executor(model)
        if executor is not None and hasattr(executor, "optimizer_step"):
            if executor.optimizer_step(optimizer, eligible):
                return True
        return self.optimizer_step(optimizer, eligible)


# ---------------------------------------------------------------------------
# Device-resident sequential executor
# ---------------------------------------------------------------------------
_EXECUTORS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_EXEC_LOCK = threading.Lock()

_DENSE = "dense"
_ACTIVATIONS = {
    "ReLU": "relu",
    "LeakyReLU": "leaky_relu",
    "Sigmoid": "sigmoid",
    "Tanh": "tanh",
    "GELU": "gelu",
    "Softmax": "softmax",
}


def _executor_for(backend, model) -> "CudaSequentialExecutor | None":
    with _EXEC_LOCK:
        entry = _EXECUTORS.get(model)
        if entry is not None:
            n_layers, executor = entry
            if n_layers == len(getattr(model, "layers", [])):
                return executor
        try:
            executor = CudaSequentialExecutor(backend, model)
        except UnsupportedOperationError:
            executor = None
        except Exception:
            executor = None
        _EXECUTORS[model] = (len(getattr(model, "layers", [])), executor)
        return executor


class _Dev:
    """A device buffer with cached shape metadata."""

    __slots__ = ("ptr", "nbytes", "shape")

    def __init__(self, pool, nbytes, shape):
        self.nbytes = int(nbytes)
        self.shape = shape
        self.ptr = pool.acquire(self.nbytes)

    def release(self, pool):
        pool.release(self.ptr, self.nbytes)


class CudaSequentialExecutor:
    """Runs a ``Dense`` + activation ``Sequential`` model entirely on the GPU.

    Parameters and their gradients live in device buffers; only the input
    batch, the output logits, the incoming gradient and the weight gradients
    cross the PCIe bus.  Intermediate activations never leave the device.
    """

    def __init__(self, backend: CudaBackend, model):
        layers = list(getattr(model, "layers", []))
        if not layers:
            raise UnsupportedOperationError("empty model")
        self.backend = backend
        self.ext = backend._ext
        self.pool = backend._pool
        self.model = model
        self.plan = []
        width = None
        for layer in layers:
            kind = type(layer).__name__
            if kind == "Dense":
                w = layer.W.data
                if w.dtype != np.float32:
                    raise UnsupportedOperationError("executor requires float32 parameters")
                if width is not None and width != layer.n_in:
                    raise UnsupportedOperationError("dense width mismatch")
                width = layer.n_out
                self.plan.append({"kind": _DENSE, "layer": layer, "width": width,
                                  "in_width": layer.n_in})
            elif kind in _ACTIVATIONS:
                if kind == "Softmax" and getattr(layer, "axis", -1) not in (-1,):
                    raise UnsupportedOperationError("executor supports softmax on the last axis")
                if width is None:
                    raise UnsupportedOperationError("activation before first Dense")
                self.plan.append({"kind": _ACTIVATIONS[kind], "layer": layer, "width": width})
            else:
                raise UnsupportedOperationError(f"executor does not support layer {kind}")
        self.input_width = self.plan[0]["in_width"] if self.plan[0]["kind"] == _DENSE else None
        self._batch = None
        self._bufs = []  # activation buffers per layer index
        self._params = []  # per dense plan entry: dict of device buffers
        self._opt_state = {}  # optimizer state kept on the device
        # ``True`` once the device parameter buffers hold the current host
        # weights.  ``forward`` uploads them; the optimizer step uploads them
        # defensively when they are not known to be current (for example when a
        # model's forward did not go through this executor), so the device
        # optimizer can never read uninitialised VRAM.
        self._weights_current = False
        self._lock = threading.RLock()
        self._alloc_params()

    # ------------------------------------------------------------ allocation
    def _alloc_params(self):
        for entry in self.plan:
            if entry["kind"] != _DENSE:
                self._params.append(None)
                continue
            layer = entry["layer"]
            w = layer.W.data
            b = layer.b.data if layer.use_bias else None
            info = {
                "w": _Dev(self.pool, w.nbytes, w.shape),
                "wg": _Dev(self.pool, w.nbytes, w.shape),
                "b": _Dev(self.pool, b.nbytes, b.shape) if b is not None else None,
                "bg": _Dev(self.pool, b.nbytes, b.shape) if b is not None else None,
            }
            self._params.append(info)

    def _ensure_batch(self, batch: int):
        if self._batch == batch:
            return
        for buf in self._bufs:
            for dev in buf.values():
                if isinstance(dev, _Dev):
                    dev.release(self.pool)
        self._bufs = []
        # ``bufs[j].out`` is the forward activation at index j (0 = input,
        # j+1 = output of plan[j]); ``bufs[j].grad`` is the gradient w.r.t.
        # that activation.  Keeping them separate means a layer's backward can
        # still read the previous layer's cached forward output.
        widths = [self.input_width] + [e["width"] for e in self.plan]
        for idx, width in enumerate(widths):
            nbytes = batch * width * 4
            entry = {
                "out": _Dev(self.pool, nbytes, (batch, width)),
                "grad": _Dev(self.pool, nbytes, (batch, width)),
            }
            if idx > 0:
                kind = self.plan[idx - 1]["kind"]
                if kind == "relu":
                    entry["mask"] = _Dev(self.pool, batch * width, (batch, width))
                elif kind == "leaky_relu":
                    entry["slope"] = _Dev(self.pool, nbytes, (batch, width))
                elif kind == "gelu":
                    entry["tanh_u"] = _Dev(self.pool, nbytes, (batch, width))
            self._bufs.append(entry)
        self._batch = batch

    # ---------------------------------------------------------------- forward
    def _upload_params(self):
        for entry, params in zip(self.plan, self._params):
            if entry["kind"] != _DENSE:
                continue
            layer = entry["layer"]
            self.ext.upload(params["w"].ptr, np.ascontiguousarray(layer.W.data))
            if params["b"] is not None:
                self.ext.upload(params["b"].ptr, np.ascontiguousarray(layer.b.data))
        self._weights_current = True

    def forward(self, x, training=None):
        with self._lock:
            return self._forward_locked(x, training)

    def _forward_locked(self, x, training=None):
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim != 2:
            raise UnsupportedOperationError("executor expects a 2-D batch")
        batch = x.shape[0]
        if x.shape[1] != self.input_width:
            raise UnsupportedOperationError("executor input width mismatch")
        self._ensure_batch(batch)
        self._upload_params()
        self.ext.upload(self._bufs[0]["out"].ptr, x)
        for idx, entry in enumerate(self.plan):
            src = self._bufs[idx]["out"]
            dst = self._bufs[idx + 1]["out"]
            kind = entry["kind"]
            if kind == _DENSE:
                layer = entry["layer"]
                params = self._params[idx]
                self.ext.dense_forward(src.ptr, params["w"].ptr,
                                       params["b"].ptr if params["b"] else 0,
                                       dst.ptr, batch, layer.n_in, layer.n_out,
                                       params["b"] is not None)
            elif kind == "relu":
                self.ext.relu_forward(src.ptr, dst.ptr, self._bufs[idx + 1]["mask"].ptr, src.nbytes // 4)
            elif kind == "leaky_relu":
                self.ext.leaky_relu_forward(src.ptr, dst.ptr, self._bufs[idx + 1]["slope"].ptr,
                                            src.nbytes // 4, float(entry["layer"].alpha))
            elif kind == "sigmoid":
                self.ext.sigmoid_forward(src.ptr, dst.ptr, src.nbytes // 4)
            elif kind == "tanh":
                self.ext.tanh_forward(src.ptr, dst.ptr, src.nbytes // 4)
            elif kind == "gelu":
                self.ext.gelu_forward(src.ptr, dst.ptr, self._bufs[idx + 1]["tanh_u"].ptr,
                                      src.nbytes // 4)
            elif kind == "softmax":
                self.ext.softmax_forward(src.ptr, dst.ptr, batch, entry["width"])
            else:  # pragma: no cover - plan is validated in __init__
                raise UnsupportedOperationError(f"unknown plan kind {kind}")
        out = np.empty((batch, self.plan[-1]["width"]), dtype=np.float32)
        self.ext.download(out, self._bufs[-1]["out"].ptr)
        return out

    # --------------------------------------------------------------- backward
    def backward(self, grad):
        with self._lock:
            return self._backward_locked(grad)

    def _backward_locked(self, grad):
        grad = np.ascontiguousarray(grad, dtype=np.float32)
        batch = self._batch
        if grad.shape != (batch, self.plan[-1]["width"]):
            raise UnsupportedOperationError("executor gradient shape mismatch")
        # Zero the weight-gradient accumulators for this batch.
        for entry, params in zip(self.plan, self._params):
            if entry["kind"] != _DENSE:
                continue
            self.ext.memset_zero(params["wg"].ptr, params["wg"].nbytes)
            if params["bg"] is not None:
                self.ext.memset_zero(params["bg"].ptr, params["bg"].nbytes)
        self.ext.upload(self._bufs[-1]["grad"].ptr, grad)
        for idx in range(len(self.plan) - 1, -1, -1):
            entry = self.plan[idx]
            kind = entry["kind"]
            upstream = self._bufs[idx + 1]["grad"]  # gradient w.r.t. this layer's output
            downstream = self._bufs[idx]["grad"]  # becomes dx (grad w.r.t. this layer's input)
            if kind == _DENSE:
                layer = entry["layer"]
                params = self._params[idx]
                self.ext.dense_backward(upstream.ptr, self._bufs[idx]["out"].ptr,
                                        params["w"].ptr, params["wg"].ptr,
                                        params["bg"].ptr if params["bg"] else 0,
                                        downstream.ptr, batch, layer.n_in, layer.n_out,
                                        params["b"] is not None, True)
                self.ext.download(layer.W.grad, params["wg"].ptr)
                if params["bg"] is not None:
                    self.ext.download(layer.b.grad, params["bg"].ptr)
            elif kind == "relu":
                self.ext.relu_backward(upstream.ptr, self._bufs[idx + 1]["mask"].ptr,
                                       downstream.ptr, upstream.nbytes // 4)
            elif kind == "leaky_relu":
                self.ext.leaky_relu_backward(upstream.ptr, self._bufs[idx + 1]["slope"].ptr,
                                             downstream.ptr, upstream.nbytes // 4)
            elif kind == "sigmoid":
                self.ext.sigmoid_backward(upstream.ptr, self._bufs[idx + 1]["out"].ptr,
                                          downstream.ptr, upstream.nbytes // 4)
            elif kind == "tanh":
                self.ext.tanh_backward(upstream.ptr, self._bufs[idx + 1]["out"].ptr,
                                       downstream.ptr, upstream.nbytes // 4)
            elif kind == "gelu":
                self.ext.gelu_backward(upstream.ptr, self._bufs[idx]["out"].ptr,
                                       self._bufs[idx + 1]["tanh_u"].ptr, downstream.ptr,
                                       upstream.nbytes // 4)
            elif kind == "softmax":
                self.ext.softmax_backward(upstream.ptr, self._bufs[idx + 1]["out"].ptr,
                                          downstream.ptr, batch, entry["width"])
        dx = np.empty((batch, self.input_width), dtype=np.float32)
        self.ext.download(dx, self._bufs[0]["grad"].ptr)
        return dx

    def close(self):
        for buf in self._bufs:
            for dev in buf.values():
                if isinstance(dev, _Dev):
                    dev.release(self.pool)
        self._bufs = []
        for params in self._params:
            if params is None:
                continue
            for dev in params.values():
                if isinstance(dev, _Dev):
                    dev.release(self.pool)
        self._params = []
        for state in self._opt_state.values():
            for dev in state.values():
                if isinstance(dev, _Dev):
                    dev.release(self.pool)
        self._opt_state = {}
        self._batch = None
        self._weights_current = False

    # ----------------------------------------------------- device optimizer
    def _param_device_map(self):
        """Map host parameter objects to their device (data, grad) buffers."""
        mapping = {}
        for entry, params in zip(self.plan, self._params):
            if entry["kind"] != _DENSE:
                continue
            layer = entry["layer"]
            mapping[id(layer.W)] = (params["w"], params["wg"])
            if layer.use_bias:
                mapping[id(layer.b)] = (params["b"], params["bg"])
        return mapping

    def optimizer_step(self, optimizer, eligible):
        """Run the optimizer on the GPU with device-resident state.

        Returns ``False`` (falling back to the host loop) for optimizers or
        parameters the executor does not manage.
        """
        with self._lock:
            return self._optimizer_step_locked(optimizer, eligible)

    def _optimizer_step_locked(self, optimizer, eligible):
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

        mapping = self._param_device_map()
        for name, param, grad in eligible:
            if id(param) not in mapping:
                return False
            if not isinstance(grad, np.ndarray) or grad.dtype != np.float32:
                return False

        # Safety net: never let the device optimizer read uninitialised VRAM.
        # ``forward`` uploads the weights, but a model whose forward did not go
        # through this executor (or a host-side weight mutation since the last
        # forward) leaves the device buffers stale, so refresh them here.
        if not self._weights_current:
            self._upload_params()

        ext = self.ext
        for name, param, grad in eligible:
            data_dev, grad_dev = mapping[id(param)]
            # Upload the host gradient so gradient clipping applied by the
            # trainer is honoured.
            ext.upload(grad_dev.ptr, np.ascontiguousarray(grad))
            state = self._opt_state.setdefault(name, {})
            # If a checkpoint restored host optimizer state, seed the device
            # state from it (once) so training resumes from the saved moments.
            self._seed_device_state_from_host(optimizer, name, state)
            wd = optimizer.weight_decay if (optimizer.weight_decay > 0.0 and param.decay) else 0.0
            n = param.data.size
            if mode == "sgd":
                buf = state.get("momentum_buffer")
                new_buf = buf is None and optimizer.momentum != 0.0
                if new_buf:
                    buf = _Dev(self.pool, param.data.nbytes, param.data.shape)
                    state["momentum_buffer"] = buf
                ext.sgd_step(data_dev.ptr, grad_dev.ptr, buf.ptr if buf else 0, n,
                             float(optimizer.lr), float(optimizer.momentum),
                             float(optimizer.dampening), bool(optimizer.nesterov),
                             float(wd), bool(new_buf), buf is not None)
            elif mode in ("adam", "adamw"):
                beta1, beta2 = optimizer.betas
                m = state.get("exp_avg")
                v = state.get("exp_avg_sq")
                if m is None:
                    m = _Dev(self.pool, param.data.nbytes, param.data.shape)
                    v = _Dev(self.pool, param.data.nbytes, param.data.shape)
                    ext.memset_zero(m.ptr, m.nbytes)
                    ext.memset_zero(v.ptr, v.nbytes)
                    state["exp_avg"] = m
                    state["exp_avg_sq"] = v
                vmax = None
                if optimizer.amsgrad:
                    vmax = state.get("max_exp_avg_sq")
                    if vmax is None:
                        vmax = _Dev(self.pool, param.data.nbytes, param.data.shape)
                        ext.memset_zero(vmax.ptr, vmax.nbytes)
                        state["max_exp_avg_sq"] = vmax
                step = int(state.get("step", 0)) + 1
                state["step"] = step
                coupled = bool(optimizer._coupled_weight_decay)
                wd_c = optimizer.weight_decay if (coupled and optimizer.weight_decay > 0.0 and param.decay) else 0.0
                if not coupled and optimizer.weight_decay > 0.0 and param.decay:
                    decay_factor = 1.0 - optimizer.lr * optimizer.weight_decay
                else:
                    decay_factor = 1.0
                ext.adam_step(data_dev.ptr, grad_dev.ptr, m.ptr, v.ptr,
                              vmax.ptr if vmax else 0, n, float(optimizer.lr),
                              float(beta1), float(beta2), float(optimizer.eps), int(step),
                              float(wd_c), bool(coupled), float(decay_factor),
                              bool(vmax is not None), bool(optimizer.amsgrad), vmax is not None)
            else:  # rmsprop
                sq = state.get("square_avg")
                if sq is None:
                    sq = _Dev(self.pool, param.data.nbytes, param.data.shape)
                    ext.memset_zero(sq.ptr, sq.nbytes)
                    state["square_avg"] = sq
                grad_avg = None
                if optimizer.centered:
                    grad_avg = state.get("grad_avg")
                    if grad_avg is None:
                        grad_avg = _Dev(self.pool, param.data.nbytes, param.data.shape)
                        ext.memset_zero(grad_avg.ptr, grad_avg.nbytes)
                        state["grad_avg"] = grad_avg
                buf = None
                if optimizer.momentum > 0.0:
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = _Dev(self.pool, param.data.nbytes, param.data.shape)
                        ext.memset_zero(buf.ptr, buf.nbytes)
                        state["momentum_buffer"] = buf
                ext.rmsprop_step(data_dev.ptr, grad_dev.ptr, sq.ptr,
                                 grad_avg.ptr if grad_avg else 0,
                                 buf.ptr if buf else 0, n, float(optimizer.lr),
                                 float(optimizer.alpha), float(optimizer.eps),
                                 float(optimizer.momentum), bool(optimizer.centered),
                                 float(wd), grad_avg is not None, buf is not None)
            # Keep the host parameter in sync with the device update.
            ext.download(param.data, data_dev.ptr)
            if param.mask is not None:
                param.apply_mask()

        # Register device<->host state hooks so ``state_dict()`` /
        # ``load_state_dict()`` (checkpoints) capture and restore the
        # GPU-resident moments without a per-step host sync.
        optimizer._device_state_sync = lambda: self._sync_optimizer_state(optimizer)
        optimizer._device_state_restore = (
            lambda restored: self._restore_optimizer_state(restored)
        )
        return True

    def _seed_device_state_from_host(self, optimizer, name, state) -> None:
        """Seed missing device state slots from a restored host state (once)."""
        host = optimizer.state.get(name)
        if not isinstance(host, dict) or not host:
            return
        for key, value in host.items():
            if key in state:
                continue
            if isinstance(value, np.ndarray):
                dev = _Dev(self.pool, value.nbytes, value.shape)
                self.ext.upload(dev.ptr, np.ascontiguousarray(value, dtype=np.float32))
                state[key] = dev
            else:
                state[key] = value

    def _sync_optimizer_state(self, optimizer) -> None:
        """Download the device optimizer state into ``optimizer.state`` (host)."""
        with self._lock:
            for name, state in self._opt_state.items():
                host = optimizer.state.setdefault(name, {})
                for key, value in state.items():
                    if isinstance(value, _Dev):
                        out = np.empty(value.shape, dtype=np.float32)
                        self.ext.download(out, value.ptr)
                        host[key] = out
                    else:
                        host[key] = value

    def _restore_optimizer_state(self, restored: dict) -> None:
        """Upload a restored host optimizer state to the device."""
        with self._lock:
            for name, host in restored.items():
                if not isinstance(host, dict):
                    continue
                state = self._opt_state.setdefault(name, {})
                for key, value in host.items():
                    if isinstance(value, np.ndarray):
                        dev = state.get(key)
                        if not isinstance(dev, _Dev) or dev.shape != value.shape:
                            dev = _Dev(self.pool, value.nbytes, value.shape)
                            state[key] = dev
                        self.ext.upload(
                            dev.ptr, np.ascontiguousarray(value, dtype=np.float32)
                        )
                    else:
                        state[key] = value


__all__ = [
    "CudaBackend",
    "CudaSequentialExecutor",
    "cuda_available",
    "cuda_status",
    "cuda_extension",
    "clear_cuda_cache",
]

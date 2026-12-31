"""Automatic backend selection.

:func:`select_backend` inspects the actual capabilities of the machine (CPU
cores, native extension, CUDA device and free VRAM) together with the model's
dimensions, batch size and dtype, and returns a concrete backend plus a
human-readable explanation of the decision.

The selector deliberately does **not** choose CUDA just because a GPU exists:
small models are faster on the CPU because the per-step host/device transfer
cost dominates, and float64 models are kept off the GPU because the CUDA
kernels are float32-only.
"""

from __future__ import annotations

import threading
import weakref

import numpy as np

from .base import ExecutionBackend
from .config import ExecutionConfig, default_cpu_threads
from .cuda_backend import cuda_available, cuda_status
from .memory import cuda_memory_info
from .native_backend import native_available, native_status

# A model must do at least this many FLOPs per sample before the GPU's fixed
# per-step transfer cost is worth paying.
_MIN_GPU_FLOPS_PER_SAMPLE = 1.0e6

# Cache the per-model decision so repeated forward/optimizer calls do not
# re-probe the GPU on every step.
_MODEL_CHOICES: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_CHOICE_LOCK = threading.Lock()


def _model_stats(model, batch_size):
    """Return ``(param_count, flops_per_sample, dtype, widths)`` for a model."""
    if model is None:
        return 0, 0.0, None, []
    params = 0
    flops = 0.0
    dtype = None
    for p in model.parameters():
        params += p.data.size
        if dtype is None:
            dtype = p.data.dtype
    layers = list(getattr(model, "layers", []))
    for layer in layers:
        if type(layer).__name__ == "Dense":
            flops += 2.0 * layer.n_in * layer.n_out
    return params, flops, dtype, layers


def _gpu_budget(config: ExecutionConfig) -> int:
    mem = cuda_memory_info()
    if mem is None or mem.free_bytes is None:
        return 0
    fraction = float(config.gpu_memory_fraction)
    return max(0, int(mem.free_bytes * fraction) - 64 * 1024 * 1024)


def select_backend(model=None, config: ExecutionConfig | None = None, *, batch_size: int = 32,
                   dtype=None):
    """Choose a backend and explain the decision.

    Returns ``(backend, explanation)`` where ``explanation`` is a JSON-friendly
    dict with the chosen device, the reason and the considered alternatives.
    """
    from .device import get_backend

    if config is None:
        config = ExecutionConfig(device="auto")
    params, flops, model_dtype, layers = _model_stats(model, batch_size)
    if dtype is None:
        dtype = model_dtype if model_dtype is not None else np.dtype(np.float64)
    dtype = np.dtype(dtype)
    alternatives = {}
    alternatives["numpy"] = "always available reference backend"
    alternatives["cpu"] = (
        "native C++ CPU extension available"
        if native_available()
        else f"native extension unavailable ({native_status().get('error')})"
    )
    gpu_ok = cuda_available()
    alternatives["cuda"] = (
        f"CUDA extension available ({cuda_status()['info'].get('device_name', 'GPU')})"
        if gpu_ok
        else f"CUDA extension unavailable ({cuda_status().get('error')})"
    )

    def _cpu_choice(reason):
        if native_available():
            backend = get_backend(config.with_device("cpu"))
            return backend, {
                "selected": "cpu",
                "reason": reason,
                "alternatives": alternatives,
                "params": params,
                "flops_per_sample": flops,
                "dtype": str(dtype),
            }
        backend = get_backend(config.with_device("numpy"))
        return backend, {
            "selected": "numpy",
            "reason": reason + "; native CPU extension unavailable, using NumPy reference",
            "alternatives": alternatives,
            "params": params,
            "flops_per_sample": flops,
            "dtype": str(dtype),
        }

    if not gpu_ok:
        return _cpu_choice("CUDA is not available on this machine")

    if dtype != np.dtype(np.float32):
        return _cpu_choice(
            f"model dtype is {dtype}; CUDA kernels are float32-only "
            "(cast the model with model.astype(np.float32) to use the GPU)"
        )

    budget = _gpu_budget(config)
    if budget <= 0:
        return _cpu_choice("no usable free GPU memory detected")

    # Estimate the device footprint of the whole model.
    param_bytes = params * 4
    est_full = param_bytes * 2 + 2 * param_bytes  # params + grads + Adam moments
    est_full += batch_size * 4 * 4 * 256  # rough activation allowance

    if flops < _MIN_GPU_FLOPS_PER_SAMPLE:
        return _cpu_choice(
            f"model is small ({flops:.0f} FLOPs/sample < {_MIN_GPU_FLOPS_PER_SAMPLE:.0e}); "
            "CPU is faster than paying the host/device transfer cost"
        )

    if est_full <= budget:
        backend = get_backend(config.with_device("cuda"))
        return backend, {
            "selected": "cuda",
            "reason": (
                f"float32 model with {flops:.0f} FLOPs/sample and an estimated "
                f"{est_full} bytes of device memory fits in the {budget}-byte budget"
            ),
            "alternatives": alternatives,
            "params": params,
            "flops_per_sample": flops,
            "estimated_device_bytes": est_full,
            "budget_bytes": budget,
            "dtype": str(dtype),
        }

    # The whole model does not fit but some layers might: hybrid placement.
    from .hybrid_backend import estimate_layer_bytes

    fits = 0
    for layer in layers:
        if type(layer).__name__ != "Dense":
            continue
        if estimate_layer_bytes(layer, batch_size, 4)["total"] <= budget:
            fits += 1
    if fits > 0:
        backend = get_backend(config.with_device("hybrid"))
        return backend, {
            "selected": "hybrid",
            "reason": (
                f"model needs an estimated {est_full} bytes but only {budget} bytes are "
                f"available; {fits} dense layer(s) fit on the GPU and the rest run on the CPU"
            ),
            "alternatives": alternatives,
            "params": params,
            "flops_per_sample": flops,
            "estimated_device_bytes": est_full,
            "budget_bytes": budget,
            "gpu_candidate_layers": fits,
            "dtype": str(dtype),
        }

    return _cpu_choice(
        f"model needs an estimated {est_full} bytes and no dense layer fits in the "
        f"{budget}-byte GPU budget"
    )


class AutoBackend(ExecutionBackend):
    """A backend that resolves to the best available backend for the workload.

    Standalone operations resolve without model context (native CPU when
    available).  When attached to a model, :meth:`model_executor` re-runs the
    selection with the model's dimensions and dtype.
    """

    name = "auto"
    device = "auto"
    is_reference = False
    prefers_native_ops = True

    def __init__(self, config: ExecutionConfig | None = None, *, selection_reason: str | None = None):
        if config is None:
            config = ExecutionConfig(device="auto")
        super().__init__(config)
        self._selection_reason = selection_reason
        self._resolved_device = "auto"
        self._op_backend = None
        self._op_explanation = None
        self._model_explanation = None

    def _resolve_ops(self) -> ExecutionBackend:
        if self._op_backend is None:
            backend, explanation = select_backend(None, self.config)
            self._op_backend = backend
            self._op_explanation = explanation
        return self._op_backend

    def capabilities(self) -> dict:
        backend = self._resolve_ops()
        info = {
            "kind": "auto",
            "accelerated": backend.name != "numpy",
            "resolved_backend": backend.name,
            "resolution": self._op_explanation,
        }
        if self._model_explanation is not None:
            info["model_resolution"] = self._model_explanation
        return info

    @property
    def available(self) -> bool:
        return True

    def model_executor(self, model):
        backend, explanation = _cached_choice(model, self.config)
        self._model_explanation = explanation
        self._resolved_device = backend.name
        return backend.model_executor(model)

    # --------------------------------------------------- op-level delegation
    def dense_forward(self, *a, **k):
        return self._resolve_ops().dense_forward(*a, **k)

    def dense_backward(self, *a, **k):
        return self._resolve_ops().dense_backward(*a, **k)

    def relu_forward(self, *a, **k):
        return self._resolve_ops().relu_forward(*a, **k)

    def relu_backward(self, *a, **k):
        return self._resolve_ops().relu_backward(*a, **k)

    def leaky_relu_forward(self, *a, **k):
        return self._resolve_ops().leaky_relu_forward(*a, **k)

    def leaky_relu_backward(self, *a, **k):
        return self._resolve_ops().leaky_relu_backward(*a, **k)

    def sigmoid_forward(self, *a, **k):
        return self._resolve_ops().sigmoid_forward(*a, **k)

    def sigmoid_backward(self, *a, **k):
        return self._resolve_ops().sigmoid_backward(*a, **k)

    def tanh_forward(self, *a, **k):
        return self._resolve_ops().tanh_forward(*a, **k)

    def tanh_backward(self, *a, **k):
        return self._resolve_ops().tanh_backward(*a, **k)

    def gelu_forward(self, *a, **k):
        return self._resolve_ops().gelu_forward(*a, **k)

    def gelu_backward(self, *a, **k):
        return self._resolve_ops().gelu_backward(*a, **k)

    def softmax_forward(self, *a, **k):
        return self._resolve_ops().softmax_forward(*a, **k)

    def softmax_backward(self, *a, **k):
        return self._resolve_ops().softmax_backward(*a, **k)

    def mse_loss(self, *a, **k):
        return self._resolve_ops().mse_loss(*a, **k)

    def mae_loss(self, *a, **k):
        return self._resolve_ops().mae_loss(*a, **k)

    def huber_loss(self, *a, **k):
        return self._resolve_ops().huber_loss(*a, **k)

    def binary_cross_entropy_loss(self, *a, **k):
        return self._resolve_ops().binary_cross_entropy_loss(*a, **k)

    def cross_entropy_loss(self, *a, **k):
        return self._resolve_ops().cross_entropy_loss(*a, **k)

    def optimizer_step(self, optimizer, eligible):
        return self._resolve_ops().optimizer_step(optimizer, eligible)

    def optimizer_step_for_model(self, model, optimizer, eligible):
        backend, explanation = _cached_choice(model, self.config)
        self._model_explanation = explanation
        return backend.optimizer_step_for_model(model, optimizer, eligible)

    def invalidate_model_executor(self, model) -> None:
        with _CHOICE_LOCK:
            _MODEL_CHOICES.pop(model, None)


def _cached_choice(model, config):
    """Return ``(backend, explanation)`` for ``model``, cached per layer count."""
    n_layers = len(getattr(model, "layers", []))
    with _CHOICE_LOCK:
        entry = _MODEL_CHOICES.get(model)
        if entry is not None and entry[0] == n_layers:
            return entry[1], entry[2]
    backend, explanation = select_backend(model, config)
    with _CHOICE_LOCK:
        _MODEL_CHOICES[model] = (n_layers, backend, explanation)
    return backend, explanation


__all__ = ["select_backend", "AutoBackend"]

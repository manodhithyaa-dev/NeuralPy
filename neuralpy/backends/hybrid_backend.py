"""Hybrid CPU/GPU execution with layer-level placement.

The hybrid backend runs a model across the CPU and the GPU at the same time.
A placement policy inspects each layer's parameters, activations, gradients and
optimizer state, compares the estimate against the GPU memory budget, and
decides where each layer runs.  Layers placed on the GPU keep their parameters
and activations device-resident; layers placed on the CPU run through the
native/NumPy backend.  Activations are transferred only at the boundaries
between a GPU run and a CPU run, never between two layers on the same device.

This is genuine combined execution: on a machine with a small GPU the policy
places the compute-heavy layers on the GPU and the rest on the CPU, so a model
that does not fit in VRAM still trains with GPU acceleration for the part that
does fit.  It does **not** remove the total system memory limit – the host RAM
still has to hold the CPU-placed parameters and activations.
"""

from __future__ import annotations

import threading
import weakref

import numpy as np

from .base import ExecutionBackend, UnsupportedOperationError
from .config import ExecutionConfig
from .cuda_backend import CudaBackend, _Dev, cuda_available, cuda_status
from .memory import cuda_memory_info

_DENSE = "dense"
_ACTIVATIONS = {
    "ReLU": "relu",
    "LeakyReLU": "leaky_relu",
    "Sigmoid": "sigmoid",
    "Tanh": "tanh",
    "GELU": "gelu",
    "Softmax": "softmax",
}


def _layer_kind(layer):
    name = type(layer).__name__
    if name == "Dense":
        return _DENSE
    return _ACTIVATIONS.get(name)


def estimate_layer_bytes(layer, batch: int, dtype_bytes: int = 4) -> dict:
    """Estimate per-layer memory: parameters, gradients, optimizer state, activations."""
    kind = _layer_kind(layer)
    params = 0
    if kind == _DENSE:
        params = layer.W.data.size + (layer.b.data.size if layer.b is not None else 0)
        width = layer.n_out
    else:
        width = getattr(layer, "n_out", None)
    param_bytes = params * dtype_bytes
    grad_bytes = param_bytes
    opt_bytes = 2 * param_bytes
    act_bytes = 0 if width is None else batch * width * dtype_bytes * 4
    return {
        "params": param_bytes,
        "grads": grad_bytes,
        "optimizer": opt_bytes,
        "activations": act_bytes,
        "total": param_bytes + grad_bytes + opt_bytes + act_bytes,
    }


def plan_placement(model, *, gpu_budget_bytes: int, batch: int, dtype_bytes: int = 4,
                   min_flops: float = 2.0e5):
    """Return ``(placements, explanation)`` for a sequential model.

    ``placements`` is a list of ``"gpu"``/``"cpu"`` aligned with ``model.layers``.
    The policy puts compute-heavy ``Dense`` layers on the GPU while the memory
    budget allows, then extends GPU placement to neighbouring activations to
    avoid boundary transfers, and leaves everything else on the CPU.
    """
    layers = list(getattr(model, "layers", []))
    n = len(layers)
    placements = ["cpu"] * n
    if not cuda_available() or gpu_budget_bytes <= 0:
        return placements, {
            "reason": "CUDA unavailable or no GPU memory budget; all layers on CPU",
            "gpu_layers": 0,
            "budget_bytes": gpu_budget_bytes,
        }

    dense_candidates = []
    for idx, layer in enumerate(layers):
        if _layer_kind(layer) != _DENSE:
            continue
        flops = 2.0 * layer.n_in * layer.n_out
        dense_candidates.append((flops, idx))
    dense_candidates.sort(reverse=True)

    used = 0
    gpu_dense = []
    for flops, idx in dense_candidates:
        if flops < min_flops:
            continue
        est = estimate_layer_bytes(layers[idx], batch, dtype_bytes)["total"]
        if used + est <= gpu_budget_bytes:
            used += est
            gpu_dense.append(idx)

    for idx in gpu_dense:
        placements[idx] = "gpu"

    for idx, layer in enumerate(layers):
        if _layer_kind(layer) in (None, _DENSE):
            continue
        left_gpu = idx > 0 and placements[idx - 1] == "gpu"
        right_gpu = idx + 1 < n and placements[idx + 1] == "gpu"
        if left_gpu or right_gpu:
            placements[idx] = "gpu"

    gpu_layers = sum(1 for p in placements if p == "gpu")
    explanation = {
        "reason": (
            f"placed {gpu_layers}/{n} layers on the GPU "
            f"({len(gpu_dense)} dense layers, {used} bytes estimated) "
            f"within a {gpu_budget_bytes}-byte budget"
        ),
        "gpu_layers": gpu_layers,
        "gpu_dense_layers": len(gpu_dense),
        "estimated_gpu_bytes": used,
        "budget_bytes": gpu_budget_bytes,
    }
    return placements, explanation


class HybridBackend(ExecutionBackend):
    """Runs a model across CPU and GPU with layer-level placement."""

    name = "hybrid"
    device = "hybrid"
    is_reference = False
    prefers_native_ops = True

    def __init__(self, config: ExecutionConfig | None = None, *, selection_reason: str | None = None,
                 _cuda: CudaBackend | None = None, _cpu=None):
        if config is None:
            config = ExecutionConfig(device="hybrid")
        super().__init__(config)
        self._selection_reason = selection_reason
        self._resolved_device = "hybrid"
        if _cuda is None:
            if not cuda_available():
                raise ImportError(cuda_status()["error"] or "CUDA extension unavailable")
            _cuda = CudaBackend(config.with_device("cuda"))
        self._cuda = _cuda
        if _cpu is None:
            from .device import get_backend

            _cpu = get_backend(config.with_device("cpu"))
        self._cpu = _cpu
        self._last_plan: dict | None = None

    # --------------------------------------------------------------- metadata
    def capabilities(self) -> dict:
        info = {
            "kind": "hybrid",
            "accelerated": True,
            "cpu_backend": self._cpu.name,
            "cuda_backend": self._cuda.name,
        }
        mem = cuda_memory_info()
        if mem is not None:
            info["free_memory"] = mem.free_bytes
            info["total_memory"] = mem.total_bytes
        if self._last_plan is not None:
            info["placement"] = self._last_plan
        return info

    @property
    def available(self) -> bool:
        return True

    # ------------------------------------------------ op-level delegation
    # Standalone ops run on the CPU backend; the GPU is exercised through the
    # model executor, which keeps tensors device-resident.
    def dense_forward(self, *args, **kwargs):
        return self._cpu.dense_forward(*args, **kwargs)

    def dense_backward(self, *args, **kwargs):
        return self._cpu.dense_backward(*args, **kwargs)

    def relu_forward(self, *args, **kwargs):
        return self._cpu.relu_forward(*args, **kwargs)

    def relu_backward(self, *args, **kwargs):
        return self._cpu.relu_backward(*args, **kwargs)

    def leaky_relu_forward(self, *args, **kwargs):
        return self._cpu.leaky_relu_forward(*args, **kwargs)

    def leaky_relu_backward(self, *args, **kwargs):
        return self._cpu.leaky_relu_backward(*args, **kwargs)

    def sigmoid_forward(self, *args, **kwargs):
        return self._cpu.sigmoid_forward(*args, **kwargs)

    def sigmoid_backward(self, *args, **kwargs):
        return self._cpu.sigmoid_backward(*args, **kwargs)

    def tanh_forward(self, *args, **kwargs):
        return self._cpu.tanh_forward(*args, **kwargs)

    def tanh_backward(self, *args, **kwargs):
        return self._cpu.tanh_backward(*args, **kwargs)

    def gelu_forward(self, *args, **kwargs):
        return self._cpu.gelu_forward(*args, **kwargs)

    def gelu_backward(self, *args, **kwargs):
        return self._cpu.gelu_backward(*args, **kwargs)

    def softmax_forward(self, *args, **kwargs):
        return self._cpu.softmax_forward(*args, **kwargs)

    def softmax_backward(self, *args, **kwargs):
        return self._cpu.softmax_backward(*args, **kwargs)

    def mse_loss(self, *args, **kwargs):
        return self._cpu.mse_loss(*args, **kwargs)

    def mae_loss(self, *args, **kwargs):
        return self._cpu.mae_loss(*args, **kwargs)

    def huber_loss(self, *args, **kwargs):
        return self._cpu.huber_loss(*args, **kwargs)

    def binary_cross_entropy_loss(self, *args, **kwargs):
        return self._cpu.binary_cross_entropy_loss(*args, **kwargs)

    def cross_entropy_loss(self, *args, **kwargs):
        return self._cpu.cross_entropy_loss(*args, **kwargs)

    def optimizer_step(self, optimizer, eligible):
        return self._cpu.optimizer_step(optimizer, eligible)

    def optimizer_step_for_model(self, model, optimizer, eligible):
        # The hybrid executor keeps parameters on the device, but the optimizer
        # update runs through the CPU backend so gradient clipping and masks
        # behave exactly as in the reference implementation.
        return self._cpu.optimizer_step_for_model(model, optimizer, eligible)

    # ------------------------------------------------------- model execution
    def gpu_budget_bytes(self, batch: int) -> int:
        mem = cuda_memory_info()
        if mem is None or mem.free_bytes is None:
            return 0
        fraction = float(self.config.gpu_memory_fraction)
        return max(0, int(mem.free_bytes * fraction) - 64 * 1024 * 1024)

    def model_executor(self, model):
        return _hybrid_executor_for(self, model)

    def invalidate_model_executor(self, model) -> None:
        with _HYBRID_LOCK:
            _HYBRID_EXECUTORS.pop(model, None)


_HYBRID_EXECUTORS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_HYBRID_LOCK = threading.Lock()


def _hybrid_executor_for(backend, model):
    with _HYBRID_LOCK:
        entry = _HYBRID_EXECUTORS.get(model)
        n_layers = len(getattr(model, "layers", []))
        if entry is not None and entry[0] == n_layers:
            return entry[1]
        try:
            executor = HybridSequentialExecutor(backend, model)
        except UnsupportedOperationError:
            executor = None
        except Exception:
            executor = None
        _HYBRID_EXECUTORS[model] = (n_layers, executor)
        return executor


class HybridSequentialExecutor:
    """Executes a sequential model with per-layer CPU/GPU placement."""

    def __init__(self, backend: HybridBackend, model):
        layers = list(getattr(model, "layers", []))
        if not layers:
            raise UnsupportedOperationError("empty model")
        self.backend = backend
        self.cuda = backend._cuda
        self.ext = backend._cuda._ext
        self.pool = backend._cuda._pool
        self.model = model
        self.layers = layers
        width = None
        kinds = []
        for layer in layers:
            kind = _layer_kind(layer)
            if kind is None:
                raise UnsupportedOperationError(
                    f"hybrid executor does not support {type(layer).__name__}"
                )
            if kind == _DENSE:
                if layer.W.data.dtype != np.float32:
                    raise UnsupportedOperationError("hybrid executor requires float32 parameters")
                if width is not None and width != layer.n_in:
                    raise UnsupportedOperationError("dense width mismatch")
                width = layer.n_out
            else:
                if kind == "softmax" and getattr(layer, "axis", -1) != -1:
                    raise UnsupportedOperationError("hybrid supports softmax on the last axis")
                if width is None:
                    raise UnsupportedOperationError("activation before first Dense")
            kinds.append(kind)
        self.kinds = kinds
        self.widths = []
        self.in_widths = []
        w = None
        iw = None
        for layer, kind in zip(layers, kinds):
            if kind == _DENSE:
                w = layer.n_out
                iw = layer.n_in
            self.widths.append(w)
            self.in_widths.append(iw)
        self.input_width = self.in_widths[0] if kinds[0] == _DENSE else None
        self._batch = None
        self._placements = None
        self._gpu_params = {}
        self._gpu_bufs = {}
        self._gpu_inputs = {}
        self._explanation = None
        self._lock = threading.RLock()

    # ------------------------------------------------------------- placement
    def _ensure_placement(self, batch: int):
        budget = self.backend.gpu_budget_bytes(batch)
        placements, explanation = plan_placement(
            self.model, gpu_budget_bytes=budget, batch=batch, dtype_bytes=4
        )
        self._placements = placements
        self._explanation = explanation
        self.backend._last_plan = explanation
        for idx, (layer, kind) in enumerate(zip(self.layers, self.kinds)):
            if placements[idx] != "gpu" or kind != _DENSE:
                continue
            if idx in self._gpu_params:
                continue
            w_arr = layer.W.data
            b_arr = layer.b.data if layer.use_bias else None
            self._gpu_params[idx] = {
                "w": _Dev(self.pool, w_arr.nbytes, w_arr.shape),
                "wg": _Dev(self.pool, w_arr.nbytes, w_arr.shape),
                "b": _Dev(self.pool, b_arr.nbytes, b_arr.shape) if b_arr is not None else None,
                "bg": _Dev(self.pool, b_arr.nbytes, b_arr.shape) if b_arr is not None else None,
            }

    def _ensure_batch(self, batch: int):
        if self._batch == batch:
            return
        for buf in self._gpu_bufs.values():
            for dev in buf.values():
                if isinstance(dev, _Dev):
                    dev.release(self.pool)
        self._gpu_bufs = {}
        self._gpu_inputs = {}
        for idx, (layer, kind) in enumerate(zip(self.layers, self.kinds)):
            if self._placements[idx] != "gpu":
                continue
            out_w = self.widths[idx]
            in_w = self.in_widths[idx]
            entry = {
                "out": _Dev(self.pool, batch * out_w * 4, (batch, out_w)),
                "grad": _Dev(self.pool, batch * in_w * 4, (batch, in_w)),
                "in": _Dev(self.pool, batch * in_w * 4, (batch, in_w)),
                "outgrad": _Dev(self.pool, batch * out_w * 4, (batch, out_w)),
            }
            if kind == "relu":
                entry["mask"] = _Dev(self.pool, batch * out_w, (batch, out_w))
            elif kind == "leaky_relu":
                entry["slope"] = _Dev(self.pool, batch * out_w * 4, (batch, out_w))
            elif kind == "gelu":
                entry["tanh_u"] = _Dev(self.pool, batch * out_w * 4, (batch, out_w))
            self._gpu_bufs[idx] = entry
        self._batch = batch

    def _upload_params(self):
        for idx, params in self._gpu_params.items():
            layer = self.layers[idx]
            self.ext.upload(params["w"].ptr, np.ascontiguousarray(layer.W.data))
            if params["b"] is not None:
                self.ext.upload(params["b"].ptr, np.ascontiguousarray(layer.b.data))

    # ---------------------------------------------------------------- forward
    def forward(self, x, training=None):
        with self._lock:
            return self._forward_locked(x, training)

    def _forward_locked(self, x, training=None):
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim != 2:
            raise UnsupportedOperationError("hybrid executor expects a 2-D batch")
        batch = x.shape[0]
        if x.shape[1] != self.input_width:
            raise UnsupportedOperationError("hybrid executor input width mismatch")
        self._ensure_placement(batch)
        self._ensure_batch(batch)
        self._upload_params()
        current = ("host", x)
        for idx, (layer, kind) in enumerate(zip(self.layers, self.kinds)):
            if self._placements[idx] == "gpu":
                current = self._forward_gpu(idx, kind, layer, current, batch)
            else:
                if current[0] == "dev":
                    current = ("host", self._download(current[1]))
                current = ("host", layer.forward(current[1], training=training))
        if current[0] == "dev":
            current = ("host", self._download(current[1]))
        return current[1]

    def _forward_gpu(self, idx, kind, layer, current, batch):
        bufs = self._gpu_bufs[idx]
        if current[0] == "host":
            dev = bufs["in"]
            self.ext.upload(dev.ptr, np.ascontiguousarray(current[1], dtype=np.float32))
        else:
            dev = current[1]
        self._gpu_inputs[idx] = dev
        out = bufs["out"]
        if kind == _DENSE:
            params = self._gpu_params[idx]
            self.ext.dense_forward(dev.ptr, params["w"].ptr,
                                   params["b"].ptr if params["b"] else 0, out.ptr,
                                   batch, layer.n_in, layer.n_out, params["b"] is not None)
        elif kind == "relu":
            self.ext.relu_forward(dev.ptr, out.ptr, bufs["mask"].ptr, dev.nbytes // 4)
        elif kind == "leaky_relu":
            self.ext.leaky_relu_forward(dev.ptr, out.ptr, bufs["slope"].ptr,
                                        dev.nbytes // 4, float(layer.alpha))
        elif kind == "sigmoid":
            self.ext.sigmoid_forward(dev.ptr, out.ptr, dev.nbytes // 4)
        elif kind == "tanh":
            self.ext.tanh_forward(dev.ptr, out.ptr, dev.nbytes // 4)
        elif kind == "gelu":
            self.ext.gelu_forward(dev.ptr, out.ptr, bufs["tanh_u"].ptr, dev.nbytes // 4)
        elif kind == "softmax":
            self.ext.softmax_forward(dev.ptr, out.ptr, batch, self.widths[idx])
        return ("dev", out)

    # --------------------------------------------------------------- backward
    def backward(self, grad):
        with self._lock:
            return self._backward_locked(grad)

    def _backward_locked(self, grad):
        grad = np.ascontiguousarray(grad, dtype=np.float32)
        batch = self._batch
        if grad.shape != (batch, self.widths[-1]):
            raise UnsupportedOperationError("hybrid executor gradient shape mismatch")
        for idx, params in self._gpu_params.items():
            self.ext.memset_zero(params["wg"].ptr, params["wg"].nbytes)
            if params["bg"] is not None:
                self.ext.memset_zero(params["bg"].ptr, params["bg"].nbytes)
        current = ("host", grad)
        for idx in range(len(self.layers) - 1, -1, -1):
            layer = self.layers[idx]
            kind = self.kinds[idx]
            if self._placements[idx] == "gpu":
                current = self._backward_gpu(idx, kind, layer, current, batch)
            else:
                if current[0] == "dev":
                    current = ("host", self._download(current[1]))
                current = ("host", layer.backward(current[1]))
        if current[0] == "dev":
            current = ("host", self._download(current[1]))
        return current[1]

    def _backward_gpu(self, idx, kind, layer, current, batch):
        bufs = self._gpu_bufs[idx]
        if current[0] == "host":
            gdev = bufs["outgrad"]
            self.ext.upload(gdev.ptr, np.ascontiguousarray(current[1], dtype=np.float32))
        else:
            gdev = current[1]
        x_dev = self._gpu_inputs[idx]
        dx = bufs["grad"]
        if kind == _DENSE:
            params = self._gpu_params[idx]
            self.ext.dense_backward(gdev.ptr, x_dev.ptr, params["w"].ptr, params["wg"].ptr,
                                    params["bg"].ptr if params["bg"] else 0, dx.ptr,
                                    batch, layer.n_in, layer.n_out, params["b"] is not None, True)
            self.ext.download(layer.W.grad, params["wg"].ptr)
            if params["bg"] is not None:
                self.ext.download(layer.b.grad, params["bg"].ptr)
        elif kind == "relu":
            self.ext.relu_backward(gdev.ptr, bufs["mask"].ptr, dx.ptr, gdev.nbytes // 4)
        elif kind == "leaky_relu":
            self.ext.leaky_relu_backward(gdev.ptr, bufs["slope"].ptr, dx.ptr, gdev.nbytes // 4)
        elif kind == "sigmoid":
            self.ext.sigmoid_backward(gdev.ptr, bufs["out"].ptr, dx.ptr, gdev.nbytes // 4)
        elif kind == "tanh":
            self.ext.tanh_backward(gdev.ptr, bufs["out"].ptr, dx.ptr, gdev.nbytes // 4)
        elif kind == "gelu":
            self.ext.gelu_backward(gdev.ptr, x_dev.ptr, bufs["tanh_u"].ptr, dx.ptr,
                                   gdev.nbytes // 4)
        elif kind == "softmax":
            self.ext.softmax_backward(gdev.ptr, bufs["out"].ptr, dx.ptr, batch, self.widths[idx])
        return ("dev", dx)

    # ------------------------------------------------------------- transfers
    def _download(self, dev):
        out = np.empty(dev.shape, dtype=np.float32)
        self.ext.download(out, dev.ptr)
        return out

    def close(self):
        for buf in self._gpu_bufs.values():
            for d in buf.values():
                if isinstance(d, _Dev):
                    d.release(self.pool)
        self._gpu_bufs = {}
        for params in self._gpu_params.values():
            for d in params.values():
                if isinstance(d, _Dev):
                    d.release(self.pool)
        self._gpu_params = {}
        self._batch = None


__all__ = [
    "HybridBackend",
    "HybridSequentialExecutor",
    "plan_placement",
    "estimate_layer_bytes",
]

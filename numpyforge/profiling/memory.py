"""Parameter / optimizer memory accounting and ``tracemalloc`` tracking."""

from __future__ import annotations

import tracemalloc

import numpy as np


def _validate_itemsize(itemsize):
    """Validate an optional storage item size in bytes."""
    if itemsize is None:
        return None
    if isinstance(itemsize, (bool, np.bool_)) or not isinstance(itemsize, (int, np.integer)):
        raise TypeError(f"itemsize must be a positive integer or None, got {type(itemsize).__name__}")
    if int(itemsize) <= 0:
        raise ValueError(f"itemsize must be positive, got {itemsize!r}")
    return int(itemsize)


def _iter_named_parameters(model):
    if hasattr(model, "named_parameters"):
        return list(model.named_parameters())
    raise TypeError("Expected a Module/Model with named_parameters()")


def parameter_memory(model, trainable_only: bool = False, itemsize: int | None = None) -> dict:
    """Byte usage of parameter arrays (``itemsize`` overrides the storage dtype)."""
    itemsize = _validate_itemsize(itemsize)
    by_param = {}
    total = 0
    for name, p in _iter_named_parameters(model):
        if trainable_only and not p.requires_grad:
            continue
        size = int(p.size)
        nbytes = size * (itemsize if itemsize is not None else p.data.dtype.itemsize)
        by_param[name] = int(nbytes)
        total += int(nbytes)
    return {
        "total_bytes": int(total),
        "total_mb": total / (1024.0**2),
        "by_parameter": by_param,
    }


def buffer_memory(model) -> dict:
    """Byte usage of registered buffers (BatchNorm running stats etc.)."""
    by_buffer = {}
    total = 0
    for name, buf in model.named_buffers():
        nbytes = int(np.asarray(buf).nbytes)
        by_buffer[name] = nbytes
        total += nbytes
    return {"total_bytes": int(total), "total_mb": total / (1024.0**2), "by_buffer": by_buffer}


def gradient_memory(model, itemsize: int | None = None) -> int:
    """Bytes required to store one gradient array per parameter."""
    itemsize = _validate_itemsize(itemsize)
    total = 0
    for _, p in _iter_named_parameters(model):
        size = int(p.size)
        elem = itemsize if itemsize is not None else (p.grad.dtype.itemsize if p.grad is not None else 8)
        total += size * int(elem)
    return int(total)


def optimizer_state_memory(optimizer) -> dict:
    """Actual byte usage of optimizer state arrays (empty before first step)."""
    state = optimizer.state_dict().get("state", {}) if hasattr(optimizer, "state_dict") else getattr(optimizer, "state", {})
    by_param = {}
    total = 0
    for name, st in state.items():
        nbytes = 0
        for value in st.values():
            if isinstance(value, np.ndarray):
                nbytes += int(value.nbytes)
        if nbytes:
            by_param[name] = nbytes
            total += nbytes
    return {"total_bytes": int(total), "total_mb": total / (1024.0**2), "by_parameter": by_param}


def estimate_training_memory(
    model,
    optimizer_slots: int | None = None,
    itemsize: int | None = None,
) -> dict:
    """Rough lower-bound memory for a model's state during training.

    Includes:
      * parameter arrays,
      * buffer arrays,
      * one gradient array per parameter,
      * ``optimizer_slots`` arrays per trainable parameter.  When
        ``optimizer_slots`` is ``None`` (the default) the count is taken from
        ``model.optimizer.state_slots`` when available (Adam/AdamW: 2, or 3 with
        AMSGrad; SGD with momentum: 1; plain SGD: 0), falling back to 2.  Pass
        an explicit integer to override.  If the optimizer has already
        allocated real state arrays, their actual size is used instead of the
        estimate.

    **Not included**: intermediate activations of a forward pass (depends on
    batch size and architecture), Python object overhead, temporary arrays.
    """
    if optimizer_slots is not None:
        if isinstance(optimizer_slots, (bool, np.bool_)) or not isinstance(optimizer_slots, (int, np.integer)):
            raise TypeError(f"optimizer_slots must be an integer, got {type(optimizer_slots).__name__}")
        if optimizer_slots < 0:
            raise ValueError(f"optimizer_slots must be a non-negative integer, got {optimizer_slots!r}")
        optimizer_slots = int(optimizer_slots)
    itemsize = _validate_itemsize(itemsize)
    params = parameter_memory(model, trainable_only=False, itemsize=itemsize)
    trainable = parameter_memory(model, trainable_only=True, itemsize=itemsize)
    buffers = buffer_memory(model)
    grads = gradient_memory(model, itemsize=itemsize)
    actual_opt = None
    opt = getattr(model, "optimizer", None)
    if opt is not None:
        actual_opt = optimizer_state_memory(opt)["total_bytes"]
    if optimizer_slots is not None:
        slots = optimizer_slots
    elif opt is not None:
        slots = int(getattr(opt, "state_slots", 2))
    else:
        slots = 2
    estimated_opt = int(trainable["total_bytes"]) * int(slots)
    opt_bytes = actual_opt if actual_opt else estimated_opt
    # Trainable parameters are a subset of all parameters, so summing the
    # optimizer estimate with all parameters never double counts.
    total = int(params["total_bytes"]) + int(buffers["total_bytes"]) + int(grads) + int(opt_bytes)
    return {
        "parameter_bytes": int(params["total_bytes"]),
        "trainable_parameter_bytes": int(trainable["total_bytes"]),
        "buffer_bytes": int(buffers["total_bytes"]),
        "gradient_bytes": int(grads),
        "optimizer_state_bytes": int(opt_bytes),
        "optimizer_bytes_source": "actual" if actual_opt else f"estimated({slots} slots per trainable param)",
        "total_bytes": int(total),
        "total_mb": total / (1024.0**2),
        "notes": "Excludes forward/backward activation memory, temporaries and Python overhead.",
    }


class MemoryTracker:
    """Context manager tracking Python/NumPy allocations with :mod:`tracemalloc`.

    Example
    -------
    >>> with MemoryTracker() as tracker:
    ...     out = model.predict(x)
    >>> tracker.peak_bytes, tracker.current_bytes
    """

    def __init__(self):
        self.enabled = True
        self._started_tracemalloc = False
        self._active = False
        self.before_bytes = 0
        self.current_bytes = 0
        self.peak_bytes = 0
        self.delta_bytes = 0
        self.delta_peak_bytes = 0

    def __enter__(self):
        if not self.enabled:
            return self
        self._started_tracemalloc = not tracemalloc.is_tracing()
        if self._started_tracemalloc:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()
        self.before_bytes, _ = tracemalloc.get_traced_memory()
        self._active = True
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self._active:
            return False
        current, peak = tracemalloc.get_traced_memory()
        self.current_bytes = int(current)
        self.peak_bytes = int(peak)
        self.delta_bytes = int(current - self.before_bytes)
        self.delta_peak_bytes = int(max(0, peak - self.before_bytes))
        self._active = False
        if self._started_tracemalloc:
            tracemalloc.stop()
        return False

    def to_dict(self) -> dict:
        return {
            "before_bytes": int(self.before_bytes),
            "current_bytes": int(self.current_bytes),
            "peak_bytes": int(self.peak_bytes),
            "delta_bytes": int(self.delta_bytes),
            "delta_peak_bytes": int(self.delta_peak_bytes),
            "delta_mb": self.delta_bytes / (1024.0**2),
            "delta_peak_mb": self.delta_peak_bytes / (1024.0**2),
        }


__all__ = [
    "parameter_memory",
    "buffer_memory",
    "gradient_memory",
    "optimizer_state_memory",
    "estimate_training_memory",
    "MemoryTracker",
]

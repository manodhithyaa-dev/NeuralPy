"""Low-level timing helpers and model benchmarks."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..utils.validation import check_positive_int


@dataclass
class TimingResult:
    """Summary of repeated wall-clock timings (all times in milliseconds)."""

    name: str
    repeats: int
    mean_ms: float
    median_ms: float
    min_ms: float
    max_ms: float
    std_ms: float
    total_s: float
    samples: int | None = None
    per_sample_ms: float | None = None
    samples_per_second: float | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "repeats": self.repeats,
            "mean_ms": self.mean_ms,
            "median_ms": self.median_ms,
            "min_ms": self.min_ms,
            "max_ms": self.max_ms,
            "std_ms": self.std_ms,
            "total_s": self.total_s,
            "samples": self.samples,
            "per_sample_ms": self.per_sample_ms,
            "samples_per_second": self.samples_per_second,
            **dict(self.extra),
        }


def _check_non_negative_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def time_function(
    fn,
    repeats: int = 5,
    warmup: int = 1,
    name: str = "call",
    samples: int | None = None,
) -> TimingResult:
    """Time ``fn()`` with ``warmup`` untimed calls and ``repeats`` timed calls.

    ``samples`` optionally gives the number of examples processed per call so
    throughput fields can be filled in.
    """
    repeats = check_positive_int(repeats, "repeats")
    warmup = _check_non_negative_int(warmup, "warmup")
    if samples is not None:
        if isinstance(samples, (bool, np.bool_)) or not isinstance(samples, (int, np.integer)) or samples <= 0:
            raise ValueError(f"samples must be a positive integer, got {samples!r}")
        samples = int(samples)
    for _ in range(warmup):
        fn()
    timings = np.empty(repeats, dtype=np.float64)
    start_all = time.perf_counter()
    for i in range(repeats):
        t0 = time.perf_counter()
        fn()
        timings[i] = (time.perf_counter() - t0) * 1000.0
    total_s = time.perf_counter() - start_all
    mean_ms = float(np.mean(timings))
    per_sample = None if samples is None else mean_ms / samples
    throughput = None if samples is None else 1000.0 * samples / mean_ms if mean_ms > 0 else None
    return TimingResult(
        name=name,
        repeats=repeats,
        mean_ms=mean_ms,
        median_ms=float(np.median(timings)),
        min_ms=float(np.min(timings)),
        max_ms=float(np.max(timings)),
        std_ms=float(np.std(timings)),
        total_s=float(total_s),
        samples=samples,
        per_sample_ms=per_sample,
        samples_per_second=throughput,
    )


def snapshot_model_state(model) -> dict:
    """Copy all parameter/buffer arrays and optimizer state for later restoration."""
    state = {"model": {k: np.array(v, copy=True) for k, v in model.state_dict().items()}}
    opt = getattr(model, "optimizer", None)
    if opt is not None and hasattr(opt, "state_dict"):
        state["optimizer"] = opt.state_dict()
    return state


def restore_model_state(model, snapshot: dict) -> None:
    """Restore a snapshot created by :func:`snapshot_model_state`."""
    model.load_state_dict(snapshot["model"], strict=True)
    opt = getattr(model, "optimizer", None)
    if opt is not None and "optimizer" in snapshot:
        opt.load_state_dict(snapshot["optimizer"])


def benchmark_forward(model, x, training: bool = False, repeats: int = 10, warmup: int = 1) -> TimingResult:
    """Time ``model.forward(x, training=training)``."""
    arr = np.asarray(x)
    samples = int(arr.shape[0]) if arr.ndim > 0 else None
    return time_function(
        lambda: model.forward(arr, training=training),
        repeats=repeats,
        warmup=warmup,
        name="forward",
        samples=samples,
    )


def benchmark_inference(model, x, batch_size: int | None = None, repeats: int = 10, warmup: int = 1) -> TimingResult:
    """Time eval-mode ``model.predict(x, batch_size)`` (weights are not mutated)."""
    arr = np.asarray(x)
    samples = int(arr.shape[0]) if arr.ndim > 0 else None
    return time_function(
        lambda: model.predict(arr, batch_size=batch_size),
        repeats=repeats,
        warmup=warmup,
        name="inference",
        samples=samples,
    )


def benchmark_forward_backward(model, x, y=None, repeats: int = 5, warmup: int = 1) -> TimingResult:
    """Time forward + loss + backward (no optimizer step), restoring state afterwards.

    Parameter gradients are left populated from the last measured pass;
    weights, buffers and optimizer state are restored to their pre-benchmark
    values.
    """
    X = np.asarray(x)
    if y is None:
        if not getattr(model, "self_supervised", False):
            raise ValueError("y is required for benchmark_forward_backward")
        Y = X
    else:
        Y = np.asarray(y)
    snapshot = snapshot_model_state(model)
    samples = int(X.shape[0]) if X.ndim > 0 else None
    try:
        result = time_function(
            lambda: model.loss_and_gradients(X, Y, training=True),
            repeats=repeats,
            warmup=warmup,
            name="forward_backward",
            samples=samples,
        )
    finally:
        restore_model_state(model, snapshot)
    return result


def benchmark_training_step(model, x, y=None, repeats: int = 5, warmup: int = 1) -> TimingResult:
    """Time full training steps (forward + backward + optimizer step).

    Weights, buffers and optimizer state are restored afterwards, so the
    benchmark does not change the model.  Random number generator streams are
    *not* restored (dropout / VAE / denoising noise advance).
    """
    X = np.asarray(x)
    if y is None:
        if not getattr(model, "self_supervised", False):
            raise ValueError("y is required for benchmark_training_step")
        Y = X
    else:
        Y = np.asarray(y)
    snapshot = snapshot_model_state(model)
    samples = int(X.shape[0]) if X.ndim > 0 else None
    try:
        # Dropout and other stochastic layers should follow training mode.
        result = time_function(
            lambda: model.train_step(X, Y),
            repeats=repeats,
            warmup=warmup,
            name="training_step",
            samples=samples,
        )
    finally:
        restore_model_state(model, snapshot)
    return result


def benchmark_model(
    model,
    x,
    y=None,
    repeats: int = 5,
    warmup: int = 1,
    batch_size: int | None = None,
) -> dict:
    """Convenience benchmark returning parameter counts and timing dicts."""
    from .memory import parameter_memory

    forward = benchmark_forward(model, x, training=False, repeats=repeats, warmup=warmup)
    inference = benchmark_inference(model, x, batch_size=batch_size, repeats=repeats, warmup=warmup)
    out = {
        "model": type(model).__name__,
        "params": int(model.count_params(trainable_only=False)),
        "trainable_params": int(model.count_params(trainable_only=True)),
        "memory_bytes": parameter_memory(model)["total_bytes"],
        "forward": forward.to_dict(),
        "inference": inference.to_dict(),
    }
    if y is not None or getattr(model, "self_supervised", False):
        if model.loss_fn is not None and model.optimizer is not None:
            out["forward_backward"] = benchmark_forward_backward(
                model, x, y, repeats=repeats, warmup=warmup
            ).to_dict()
            out["training_step"] = benchmark_training_step(
                model, x, y, repeats=repeats, warmup=warmup
            ).to_dict()
    return out


__all__ = [
    "TimingResult",
    "time_function",
    "snapshot_model_state",
    "restore_model_state",
    "benchmark_forward",
    "benchmark_inference",
    "benchmark_forward_backward",
    "benchmark_training_step",
    "benchmark_model",
]

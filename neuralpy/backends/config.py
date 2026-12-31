"""Execution configuration for NeuralPy's pluggable compute backends."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

VALID_DEVICES = ("numpy", "cpu", "cuda", "hybrid", "auto")

_DEVICE_ALIASES = {
    "numpy": "numpy",
    "reference": "numpy",
    "cpu": "cpu",
    "c++": "cpu",
    "cpp": "cpu",
    "native": "cpu",
    "cuda": "cuda",
    "gpu": "cuda",
    "hybrid": "hybrid",
    "auto": "auto",
    "automatic": "auto",
}


def normalize_device(device: str) -> str:
    """Return the canonical device name, raising on invalid/unknown values."""
    if not isinstance(device, str):
        raise TypeError(f"device must be a string, got {type(device).__name__}")
    key = device.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in _DEVICE_ALIASES:
        allowed = ", ".join(repr(v) for v in VALID_DEVICES)
        raise ValueError(f"Unknown device {device!r}. Expected one of: {allowed}")
    return _DEVICE_ALIASES[key]


def _positive_int_or_none(value, name: str):
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a positive integer or None, got {type(value).__name__}")
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return value


def _probability(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, got bool")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}") from exc
    if not np.isfinite(value) or value <= 0.0 or value > 1.0:
        raise ValueError(f"{name} must be in (0, 1], got {value}")
    return value


def _bool_flag(value, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return bool(value)


@dataclass(frozen=True)
class ExecutionConfig:
    """Immutable execution settings shared by models and backends.

    Parameters
    ----------
    device : {"numpy", "cpu", "cuda", "hybrid", "auto"}
        Requested execution device. ``"numpy"`` always selects the reference
        implementation. ``"cpu"`` prefers the compiled C++ engine and falls
        back to the NumPy reference if it was not built. ``"cuda"`` and
        ``"hybrid"`` are reserved for the GPU stages and currently raise a
        clear :class:`DeviceUnavailableError` when requested.
    cpu_threads : int, optional
        Number of CPU worker threads requested for native OpenMP kernels and
        coordinated BLAS workers. ``None`` uses :func:`default_cpu_threads`
        (detected physical CPU cores, capped at available logical CPUs).
    gpu_memory_fraction : float
        Fraction of total device memory the GPU stages may use (0, 1].
    allow_offloading : bool
        Permit moving idle tensors between host RAM and device memory once the
        memory-management stage is implemented. Stored now so configuration
        is forward-compatible.
    allow_prefetch : bool
        Permit prefetching the next device tensor once asynchronous transfer
        support is implemented.
    async_transfers : bool
        Prefer asynchronous host-device copies when available.
    """

    device: str = "auto"
    cpu_threads: int | None = None
    gpu_memory_fraction: float = 0.85
    allow_offloading: bool = True
    allow_prefetch: bool = True
    async_transfers: bool = True

    def __post_init__(self):
        object.__setattr__(self, "device", normalize_device(self.device))
        object.__setattr__(self, "cpu_threads", _positive_int_or_none(self.cpu_threads, "cpu_threads"))
        object.__setattr__(
            self, "gpu_memory_fraction", _probability(self.gpu_memory_fraction, "gpu_memory_fraction")
        )
        object.__setattr__(self, "allow_offloading", _bool_flag(self.allow_offloading, "allow_offloading"))
        object.__setattr__(self, "allow_prefetch", _bool_flag(self.allow_prefetch, "allow_prefetch"))
        object.__setattr__(self, "async_transfers", _bool_flag(self.async_transfers, "async_transfers"))

    def with_device(self, device: str) -> "ExecutionConfig":
        """Return a copy with ``device`` replaced (all other settings kept)."""
        return replace(self, device=normalize_device(device))

    def to_dict(self) -> dict:
        return {
            "device": self.device,
            "cpu_threads": self.cpu_threads,
            "gpu_memory_fraction": self.gpu_memory_fraction,
            "allow_offloading": self.allow_offloading,
            "allow_prefetch": self.allow_prefetch,
            "async_transfers": self.async_transfers,
        }


def _available_logical_cpus() -> int:
    try:
        affinity = getattr(os, "sched_getaffinity", None)
        if affinity is not None:
            return max(1, len(affinity(0)))
    except (AttributeError, OSError):
        pass
    return max(1, os.cpu_count() or 1)


def _physical_cpu_count() -> int:
    """Best-effort physical core count (prefers cores over SMT siblings).

    OpenMP and OpenBLAS both spawn thread pools. On SMT machines using every
    logical CPU for both pools oversubscribes the cores and can make the
    native backend dramatically slower than the single-pool NumPy path, so the
    default targets physical cores when Linux exposes them in ``/proc/cpuinfo``.
    """
    logical = _available_logical_cpus()
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return logical
    pairs = set()
    for block in text.strip().split("\n\n"):
        physical_id = None
        core_id = None
        for line in block.splitlines():
            if line.startswith("physical id"):
                physical_id = line.split(":", 1)[-1].strip()
            elif line.startswith("core id"):
                core_id = line.split(":", 1)[-1].strip()
        if physical_id is not None and core_id is not None:
            pairs.add((physical_id, core_id))
    if pairs:
        return max(1, min(logical, len(pairs)))
    return logical


def default_cpu_threads(cpu_threads: int | None = None) -> int:
    """Resolve a concrete thread count for native CPU kernels.

    Explicit ``cpu_threads`` values are returned unchanged. ``None`` selects
    detected physical CPU cores so OpenMP and BLAS worker pools do not
    oversubscribe SMT siblings.
    """
    if cpu_threads is not None:
        return int(cpu_threads)
    return _physical_cpu_count()


__all__ = [
    "VALID_DEVICES",
    "ExecutionConfig",
    "default_cpu_threads",
    "normalize_device",
]

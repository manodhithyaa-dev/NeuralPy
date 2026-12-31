"""Memory management for NeuralPy's execution backends.

This module provides three things:

* **Host/device memory introspection** – :func:`host_memory_info` and
  :func:`cuda_memory_info` report process RAM and CUDA device memory without
  requiring the CUDA extension (the driver is queried through ``libcuda``).
* **Reusable buffer pools** – :class:`BufferPool` recycles temporary buffers of
  the same shape/dtype so hot training loops do not repeatedly allocate and
  free large arrays.  Device pools recycle CUDA allocations through the native
  CUDA extension.
* **A process-wide :class:`MemoryManager`** – tracks reservations, detects
  memory pressure and raises a clear :class:`OutOfMemoryError` instead of
  letting an allocation fail deep inside a kernel.

Everything here is thread-safe: pools and the manager guard their state with a
lock.  Correctness never depends on the pool (a miss simply allocates), so
memory management can never change numerical results.
"""

from __future__ import annotations

import ctypes
import os
import threading
from dataclasses import dataclass, field

import numpy as np

from .base import BackendError

__all__ = [
    "OutOfMemoryError",
    "MemoryInfo",
    "host_memory_info",
    "cuda_memory_info",
    "BufferPool",
    "MemoryManager",
    "memory_manager",
]


class OutOfMemoryError(BackendError):
    """Raised when a backend cannot satisfy an allocation request."""


@dataclass(frozen=True)
class MemoryInfo:
    """A snapshot of memory usage for one memory space."""

    total_bytes: int | None
    free_bytes: int | None
    used_bytes: int | None
    kind: str = "unknown"

    @property
    def available(self) -> bool:
        return self.total_bytes is not None

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "total_bytes": self.total_bytes,
            "free_bytes": self.free_bytes,
            "used_bytes": self.used_bytes,
        }


# --------------------------------------------------------------------- host RAM
def _read_meminfo() -> dict:
    info = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                key, _, rest = line.partition(":")
                value = rest.strip().split()
                if value:
                    try:
                        info[key] = int(value[0]) * 1024
                    except ValueError:
                        pass
    except OSError:
        pass
    return info


def _process_rss_bytes() -> int | None:
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as handle:
            fields = handle.read().split()
        if len(fields) >= 2:
            return int(fields[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        pass
    return None


def host_memory_info() -> MemoryInfo:
    """Return total/free/used host RAM in bytes (best effort)."""
    info = _read_meminfo()
    total = info.get("MemTotal")
    free = info.get("MemAvailable") or info.get("MemFree")
    used = None
    if total is not None and free is not None:
        used = total - free
    if total is None:
        try:
            total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            free = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            used = total - free
        except (ValueError, OSError):
            pass
    return MemoryInfo(total, free, used, kind="host")


# --------------------------------------------------------------------- device
_CUDA_LIB = None
_CUDA_LIB_TRIED = False
_CUDA_LOCK = threading.Lock()


def _load_cuda_driver():
    global _CUDA_LIB, _CUDA_LIB_TRIED
    with _CUDA_LOCK:
        if _CUDA_LIB_TRIED:
            return _CUDA_LIB
        _CUDA_LIB_TRIED = True
        for name in ("libcuda.so.1", "libcuda.so"):
            try:
                _CUDA_LIB = ctypes.CDLL(name)
                break
            except OSError:
                continue
        return _CUDA_LIB


def cuda_memory_info(device_index: int = 0) -> MemoryInfo | None:
    """Return CUDA device memory usage, or ``None`` when no driver is present.

    The CUDA runtime API (through the extension) is preferred because it owns
    the device context; the raw driver query only works once a context exists.
    """
    try:
        from .cuda_backend import cuda_extension

        ext = cuda_extension()
    except Exception:
        ext = None
    if ext is not None:
        try:
            free_bytes, total_bytes = ext.mem_info()
            total_b = int(total_bytes)
            free_b = int(free_bytes)
            return MemoryInfo(total_b, free_b, total_b - free_b, kind="cuda")
        except Exception:
            pass
    lib = _load_cuda_driver()
    if lib is None:
        return None
    try:
        init = lib.cuInit
        init.argtypes = [ctypes.c_uint]
        init.restype = ctypes.c_int
        if init(0) != 0:
            return None
        get_device = lib.cuDeviceGet
        get_device.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        get_device.restype = ctypes.c_int
        handle = ctypes.c_int(0)
        if get_device(ctypes.byref(handle), int(device_index)) != 0:
            return None
        free = ctypes.c_size_t(0)
        total = ctypes.c_size_t(0)
        try:
            mem_get_info = lib.cuMemGetInfo_v2
        except AttributeError:
            mem_get_info = getattr(lib, "cuMemGetInfo", None)
        if mem_get_info is None:
            return None
        mem_get_info.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        mem_get_info.restype = ctypes.c_int
        if mem_get_info(ctypes.byref(free), ctypes.byref(total)) != 0:
            return None
        total_b = int(total.value)
        free_b = int(free.value)
        return MemoryInfo(total_b, free_b, total_b - free_b, kind="cuda")
    except Exception:
        return None


# ----------------------------------------------------------------------- pools
class BufferPool:
    """A size-bucketed pool of reusable buffers.

    ``allocator(nbytes)`` returns an opaque handle; ``free(handle)`` releases
    it.  ``acquire``/``release`` recycle handles of at least the requested
    size.  The pool never changes buffer *contents*, so callers must fully
    initialise any buffer they acquire.
    """

    def __init__(self, allocator, deallocator, *, name: str = "pool"):
        self._allocator = allocator
        self._deallocator = deallocator
        self._name = name
        self._free: dict[int, list] = {}
        self._lock = threading.Lock()
        self._live: dict = {}
        self._hits = 0
        self._misses = 0
        self._bytes_live = 0
        self._peak_bytes = 0

    @staticmethod
    def _key(handle):
        # NumPy arrays are unhashable; device pointers are plain ints.  Use the
        # value for hashable handles and the identity for the rest, keeping the
        # object alive in the dict value either way.
        try:
            hash(handle)
        except TypeError:
            return ("id", id(handle))
        return ("val", handle)

    def acquire(self, nbytes: int):
        if nbytes < 0:
            raise ValueError("nbytes must be non-negative")
        with self._lock:
            bucket = self._free.get(nbytes)
            if bucket:
                handle = bucket.pop()
                self._live[self._key(handle)] = handle
                self._hits += 1
                return handle
            self._misses += 1
        handle = self._allocator(nbytes)
        with self._lock:
            self._live[self._key(handle)] = handle
            self._bytes_live += nbytes
            self._peak_bytes = max(self._peak_bytes, self._bytes_live)
        return handle

    def release(self, handle, nbytes: int) -> None:
        key = self._key(handle)
        with self._lock:
            if key not in self._live:
                return
            del self._live[key]
            self._free.setdefault(nbytes, []).append(handle)

    def clear(self) -> None:
        with self._lock:
            buckets = self._free
            self._free = {}
            live = list(self._live.values())
            self._live = {}
            self._bytes_live = 0
        for bucket in buckets.values():
            for handle in bucket:
                self._deallocator(handle)
        for handle in live:
            self._deallocator(handle)

    def stats(self) -> dict:
        with self._lock:
            free_handles = sum(len(b) for b in self._free.values())
            return {
                "name": self._name,
                "hits": self._hits,
                "misses": self._misses,
                "free_handles": free_handles,
                "live_handles": len(self._live),
                "bytes_live": self._bytes_live,
                "peak_bytes": self._peak_bytes,
            }


class _NumpyAllocator:
    """Allocator for a :class:`BufferPool` backed by NumPy arrays."""

    def __init__(self, dtype):
        self.dtype = np.dtype(dtype)
        self._buffers: dict[int, np.ndarray] = {}

    def __call__(self, nbytes: int):
        count = max(1, (nbytes + self.dtype.itemsize - 1) // self.dtype.itemsize)
        arr = np.empty(count, dtype=self.dtype)
        self._buffers[arr.ctypes.data] = arr
        return arr

    def free(self, handle) -> None:
        try:
            self._buffers.pop(handle.ctypes.data, None)
        except AttributeError:
            pass


# ------------------------------------------------------------------- manager
@dataclass
class _Reservation:
    bytes: int
    tag: str


class MemoryManager:
    """Process-wide memory accounting, pressure detection and buffer pools."""

    def __init__(self):
        self._lock = threading.RLock()
        self._cpu_reserved = 0
        self._gpu_reserved = 0
        self._reservations: list[_Reservation] = []
        self._cpu_pools: dict[np.dtype, BufferPool] = {}
        self._gpu_pool: BufferPool | None = None
        self._gpu_pool_error: str | None = None
        self._gpu_fraction = 0.85
        self._oom_events: list[dict] = []

    # ------------------------------------------------------------- CPU pools
    def cpu_pool(self, dtype) -> BufferPool:
        dtype = np.dtype(dtype)
        with self._lock:
            pool = self._cpu_pools.get(dtype)
            if pool is None:
                allocator = _NumpyAllocator(dtype)
                pool = BufferPool(allocator, allocator.free, name=f"cpu-{dtype}")
                self._cpu_pools[dtype] = pool
            return pool

    # ------------------------------------------------------------- GPU pool
    def set_gpu_fraction(self, fraction: float) -> None:
        with self._lock:
            self._gpu_fraction = float(fraction)

    def gpu_pool(self) -> BufferPool | None:
        """Return the device buffer pool, or ``None`` when CUDA is unavailable."""
        with self._lock:
            if self._gpu_pool is not None:
                return self._gpu_pool
            if self._gpu_pool_error is not None:
                return None
            try:
                from .cuda_backend import cuda_extension

                ext = cuda_extension()
            except Exception as exc:  # pragma: no cover - depends on build
                self._gpu_pool_error = f"{type(exc).__name__}: {exc}"
                return None
            if ext is None:
                self._gpu_pool_error = "CUDA extension unavailable"
                return None
            self._gpu_pool = BufferPool(ext.malloc_bytes, ext.free_bytes, name="cuda")
            return self._gpu_pool

    # --------------------------------------------------------- reservations
    def reserve(self, nbytes: int, *, device: str = "cpu", tag: str = "") -> None:
        """Record an intended allocation, raising on impossible requests."""
        nbytes = int(nbytes)
        if nbytes < 0:
            raise ValueError("nbytes must be non-negative")
        with self._lock:
            if device == "cpu":
                info = host_memory_info()
                if info.free_bytes is not None and nbytes > info.free_bytes:
                    self._record_oom("cpu", nbytes, info.free_bytes, tag)
                    raise OutOfMemoryError(
                        f"host RAM request of {nbytes} bytes exceeds available "
                        f"{info.free_bytes} bytes (tag={tag!r})"
                    )
                self._cpu_reserved += nbytes
            else:
                info = cuda_memory_info()
                if info is not None and info.free_bytes is not None:
                    budget = int(info.free_bytes)
                    if nbytes > budget:
                        self._record_oom("cuda", nbytes, budget, tag)
                        raise OutOfMemoryError(
                            f"CUDA memory request of {nbytes} bytes exceeds available "
                            f"{info.free_bytes} bytes (tag={tag!r})"
                        )
                self._gpu_reserved += nbytes
            self._reservations.append(_Reservation(nbytes, tag))

    def release(self, nbytes: int, *, device: str = "cpu") -> None:
        with self._lock:
            if device == "cpu":
                self._cpu_reserved = max(0, self._cpu_reserved - int(nbytes))
            else:
                self._gpu_reserved = max(0, self._gpu_reserved - int(nbytes))

    def _record_oom(self, device, requested, available, tag) -> None:
        self._oom_events.append(
            {"device": device, "requested": requested, "available": available, "tag": tag}
        )
        if len(self._oom_events) > 64:
            del self._oom_events[:-64]

    # ------------------------------------------------------------- pressure
    def pressure(self, *, device: str = "cpu", threshold: float = 0.9) -> bool:
        """Return ``True`` when a memory space is nearly exhausted."""
        if device == "cpu":
            info = host_memory_info()
        else:
            info = cuda_memory_info()
        if info is None or info.total_bytes in (None, 0) or info.free_bytes is None:
            return False
        used_fraction = 1.0 - (info.free_bytes / info.total_bytes)
        return used_fraction >= threshold

    def snapshot(self) -> dict:
        host = host_memory_info()
        gpu = cuda_memory_info()
        with self._lock:
            pools = {str(k): v.stats() for k, v in self._cpu_pools.items()}
            gpu_pool = self._gpu_pool.stats() if self._gpu_pool is not None else None
            reserved = {"cpu": self._cpu_reserved, "cuda": self._gpu_reserved}
            oom = list(self._oom_events)
        return {
            "host": host.to_dict(),
            "cuda": gpu.to_dict() if gpu is not None else None,
            "reserved": reserved,
            "cpu_pools": pools,
            "gpu_pool": gpu_pool,
            "oom_events": oom,
        }

    def clear_pools(self) -> None:
        with self._lock:
            pools = list(self._cpu_pools.values())
            gpu = self._gpu_pool
        for pool in pools:
            pool.clear()
        if gpu is not None:
            gpu.clear()


_MANAGER: MemoryManager | None = None
_MANAGER_LOCK = threading.Lock()


def memory_manager() -> MemoryManager:
    """Return the process-wide :class:`MemoryManager` singleton."""
    global _MANAGER
    if _MANAGER is None:
        with _MANAGER_LOCK:
            if _MANAGER is None:
                _MANAGER = MemoryManager()
    return _MANAGER

"""Device capability detection, backend resolution and execution contexts."""

from __future__ import annotations

import contextlib
import contextvars
import ctypes
import os
import platform
import threading

from .base import DeviceUnavailableError, ExecutionBackend
from .config import ExecutionConfig, default_cpu_threads, normalize_device
from .cuda_backend import CudaBackend, cuda_available, cuda_status
from .hybrid_backend import HybridBackend
from .native_backend import NativeCPUBackend, native_available, native_status
from .numpy_backend import NumPyBackend

_CAP_LOCK = threading.Lock()
_CAPABILITIES: dict | None = None
_DEFAULT_BACKEND: ExecutionBackend | None = None
_CURRENT_BACKEND: contextvars.ContextVar = contextvars.ContextVar(
    "neuralpy_current_backend", default=None
)


def _detect_cpu() -> dict:
    count = os.cpu_count() or 1
    return {
        "logical_cores": int(count),
        "architecture": platform.machine(),
        "processor": platform.processor() or None,
        "default_threads": default_cpu_threads(),
    }


def _detect_cuda_devices() -> list[dict]:
    """Best-effort CUDA driver query (does not imply NeuralPy GPU execution)."""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except Exception:
        return []
    try:
        init = cuda.cuInit
        init.argtypes = [ctypes.c_uint]
        init.restype = ctypes.c_int
        if init(0) != 0:
            return []
        get_count = cuda.cuDeviceGetCount
        get_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
        get_count.restype = ctypes.c_int
        count = ctypes.c_int(0)
        if get_count(ctypes.byref(count)) != 0:
            return []
        devices = []
        get_device = cuda.cuDeviceGet
        get_device.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        get_device.restype = ctypes.c_int
        get_name = cuda.cuDeviceGetName
        get_name.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        get_name.restype = ctypes.c_int
        try:
            total_mem = cuda.cuDeviceTotalMem_v2
        except AttributeError:
            total_mem = None
        if total_mem is not None:
            total_mem.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int]
            total_mem.restype = ctypes.c_int
        for idx in range(int(count.value)):
            handle = ctypes.c_int(0)
            if get_device(ctypes.byref(handle), idx) != 0:
                continue
            name_buf = ctypes.create_string_buffer(256)
            name = ""
            if get_name(name_buf, 256, handle) == 0:
                name = name_buf.value.decode("utf-8", errors="replace")
            memory = None
            if total_mem is not None:
                mem = ctypes.c_size_t(0)
                if total_mem(ctypes.byref(mem), handle) == 0:
                    memory = int(mem.value)
            devices.append({"index": idx, "name": name, "memory_bytes": memory})
        return devices
    except Exception:
        return []


def _native_public_status() -> dict:
    status = native_status()
    return {
        "available": bool(status["available"]),
        "path": status["path"],
        "error": status["error"],
    }


def device_capabilities(refresh: bool = False) -> dict:
    """Return a JSON-serializable summary of available devices/backends.

    Capability detection never claims GPU execution support: CUDA devices may
    be detected through the driver, but ``cuda.available`` remains ``False``
    until the CUDA stage is implemented.
    """
    global _CAPABILITIES
    if _CAPABILITIES is not None and not refresh:
        return _CAPABILITIES
    with _CAP_LOCK:
        if _CAPABILITIES is not None and not refresh:
            return _CAPABILITIES
        native = _native_public_status()
        gpu_devices = _detect_cuda_devices()
        cpu = _detect_cpu()
        cpu["native_backend"] = native["available"]
        if not native["available"]:
            cpu["native_reason"] = native["error"]
        cuda_ok = cuda_available()
        cuda_info_obj = cuda_status()
        cuda_info = {
            "available": cuda_ok,
            "implemented": True,
            "driver_devices": gpu_devices,
            "device_count": cuda_info_obj.get("device_count", len(gpu_devices)),
            "reason": (
                "compiled CUDA extension is available"
                if cuda_ok
                else (cuda_info_obj.get("error") or "CUDA extension not built")
            ),
        }
        if cuda_ok:
            cuda_info.update(
                {
                    k: v
                    for k, v in cuda_info_obj.get("info", {}).items()
                    if k in ("device_name", "compute_capability", "total_memory", "cuda_runtime_version")
                }
            )
        hybrid_ok = cuda_ok and (native["available"] or True)
        caps = {
            "cpu": cpu,
            "native": native,
            "devices": {
                "numpy": {
                    "available": True,
                    "kind": "reference",
                    "reason": "always available pure-NumPy reference backend",
                },
                "cpu": {
                    "available": bool(native["available"]),
                    "kind": "native",
                    "native_extension": bool(native["available"]),
                    "reason": (
                        "compiled C++ CPU extension is available"
                        if native["available"]
                        else (native["error"] or "native extension not built")
                    ),
                },
                "cuda": cuda_info,
                "hybrid": {
                    "available": hybrid_ok,
                    "implemented": True,
                    "reason": (
                        "hybrid CPU/GPU scheduling is available (CUDA extension built)"
                        if hybrid_ok
                        else "hybrid execution requires the CUDA extension"
                    ),
                },
            },
        }
        _CAPABILITIES = caps
        return caps


def list_devices() -> list[str]:
    """Return the canonical device names understood by NeuralPy."""
    return ["numpy", "cpu", "cuda", "hybrid", "auto"]


def available_devices() -> list[str]:
    """Return canonical devices that currently have an executable backend."""
    caps = device_capabilities()["devices"]
    return [name for name in ("numpy", "cpu", "cuda", "hybrid") if caps[name]["available"]]


def _coerce_config(config, device) -> ExecutionConfig:
    if config is None:
        return ExecutionConfig(device=normalize_device(device) if device is not None else "auto")
    if isinstance(config, str):
        if device is not None:
            raise TypeError("Pass the device either as config or device, not both")
        return ExecutionConfig(device=config)
    if isinstance(config, ExecutionConfig):
        if device is not None:
            return config.with_device(device)
        return config
    if isinstance(config, dict):
        data = dict(config)
        if device is not None:
            data["device"] = device
        return ExecutionConfig(**data)
    raise TypeError(
        f"config must be an ExecutionConfig, dict, device string or None, got {type(config).__name__}"
    )


def get_backend(config=None, *, device=None, strict: bool = False) -> ExecutionBackend:
    """Resolve an execution configuration/device to a concrete backend.

    * ``"numpy"`` always returns the NumPy reference backend.
    * ``"cpu"`` returns the native C++ backend when built, otherwise falls back
      to NumPy with an explicit ``fallback_reason`` (or raises when
      ``strict=True``).
    * ``"auto"`` deterministically prefers the native CPU backend when it is
      available and otherwise the NumPy reference backend.
    * ``"cuda"`` and ``"hybrid"`` raise :class:`DeviceUnavailableError` until
      those stages are implemented.
    """
    if config is None and device is None:
        return get_default_backend()
    cfg = _coerce_config(config, device)
    requested = cfg.device
    if requested == "numpy":
        return NumPyBackend(
            cfg.with_device("numpy"),
            selection_reason="device='numpy' requested the reference backend",
        )
    if requested == "cpu":
        if native_available():
            return NativeCPUBackend(
                cfg.with_device("cpu"),
                selection_reason="device='cpu' requested; compiled native CPU extension available",
            )
        reason = (
            "device='cpu' requested, but the native CPU extension is not built or "
            f"failed to load ({native_status().get('error')})"
        )
        if strict:
            raise DeviceUnavailableError(reason)
        return NumPyBackend(cfg, fallback_reason=reason, selection_reason=reason)
    if requested == "auto":
        from .auto import AutoBackend

        return AutoBackend(
            cfg,
            selection_reason=(
                "device='auto' resolves per workload: native CPU for small/float64 "
                "models, CUDA for large float32 models that fit in VRAM, hybrid when "
                "only part of the model fits"
            ),
        )
    if requested == "cuda":
        if cuda_available():
            return CudaBackend(
                cfg.with_device("cuda"),
                selection_reason="device='cuda' requested; compiled CUDA extension available",
            )
        reason = (
            "device='cuda' requested, but the CUDA extension is not built or failed "
            f"to load ({cuda_status().get('error')})"
        )
        if strict:
            raise DeviceUnavailableError(reason)
        return NumPyBackend(cfg, fallback_reason=reason, selection_reason=reason)
    if requested == "hybrid":
        if cuda_available():
            return HybridBackend(
                cfg.with_device("hybrid"),
                selection_reason="device='hybrid' requested; CUDA extension available for placement",
            )
        reason = (
            "device='hybrid' requested, but the CUDA extension is not built or failed "
            f"to load ({cuda_status().get('error')})"
        )
        if strict:
            raise DeviceUnavailableError(reason)
        return NumPyBackend(cfg, fallback_reason=reason, selection_reason=reason)
    # ExecutionConfig validation should make this unreachable.
    raise DeviceUnavailableError(f"Unsupported device {requested!r}")


# Common alias used throughout documentation.
resolve_backend = get_backend


def _rebuild_backend(config: dict, name: str, fallback_reason=None, selection_reason=None):
    """Reconstruct a backend after unpickling/deepcopying (used by __reduce__)."""
    cfg = ExecutionConfig(**config)
    if name == "numpy":
        return NumPyBackend(cfg, fallback_reason=fallback_reason, selection_reason=selection_reason)
    if name == "native-cpu":
        if native_available():
            return NativeCPUBackend(cfg, selection_reason=selection_reason)
        return NumPyBackend(
            cfg,
            fallback_reason=fallback_reason or native_status().get("error"),
            selection_reason=selection_reason,
        )
    if name == "cuda":
        if cuda_available():
            return CudaBackend(cfg, selection_reason=selection_reason)
        return NumPyBackend(
            cfg,
            fallback_reason=fallback_reason or cuda_status().get("error"),
            selection_reason=selection_reason,
        )
    if name == "hybrid":
        if cuda_available():
            return HybridBackend(cfg, selection_reason=selection_reason)
        return NumPyBackend(
            cfg,
            fallback_reason=fallback_reason or cuda_status().get("error"),
            selection_reason=selection_reason,
        )
    if name == "auto":
        from .auto import AutoBackend

        return AutoBackend(cfg, selection_reason=selection_reason)
    return get_backend(cfg)


def get_default_backend() -> ExecutionBackend:
    """Return the process default backend (NumPy reference)."""
    global _DEFAULT_BACKEND
    if _DEFAULT_BACKEND is None:
        _DEFAULT_BACKEND = NumPyBackend(
            ExecutionConfig(device="numpy"),
            selection_reason="default backend (NumPy reference); opt in to native with device='cpu' or 'auto'",
        )
    return _DEFAULT_BACKEND


def current_backend() -> ExecutionBackend:
    """Return the active context backend, or the NumPy reference default."""
    backend = _CURRENT_BACKEND.get()
    return get_default_backend() if backend is None else backend


@contextlib.contextmanager
def use_backend(spec=None, *, config=None, strict: bool = False):
    """Temporarily activate a backend for standalone modules/losses/optimizers.

    ``spec`` may be an :class:`ExecutionBackend` instance, a device string, an
    :class:`ExecutionConfig`, or a dict accepted by :func:`get_backend`.
    Explicitly configured models (``model.set_device(...)`` / ``device=...``)
    override this context.
    """
    if isinstance(spec, ExecutionBackend):
        if config is not None:
            raise TypeError("Pass either a backend instance or config, not both")
        backend = spec
    elif config is not None and spec is None:
        backend = get_backend(config, strict=strict)
    else:
        backend = get_backend(spec, strict=strict)
    token = _CURRENT_BACKEND.set(backend)
    try:
        yield backend
    finally:
        _CURRENT_BACKEND.reset(token)


backend_context = use_backend


__all__ = [
    "available_devices",
    "backend_context",
    "current_backend",
    "device_capabilities",
    "get_backend",
    "get_default_backend",
    "list_devices",
    "resolve_backend",
    "use_backend",
]

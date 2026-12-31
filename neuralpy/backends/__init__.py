"""Pluggable execution backends, device detection and execution configuration."""

from .auto import AutoBackend, select_backend
from .base import (
    ExecutionBackend,
    BackendError,
    BackendUnavailableError,
    DeviceUnavailableError,
    NativeExtensionError,
    UnsupportedOperationError,
)
from .config import VALID_DEVICES, ExecutionConfig, default_cpu_threads, normalize_device
from .cuda_backend import (
    CudaBackend,
    CudaSequentialExecutor,
    clear_cuda_cache,
    cuda_available,
    cuda_extension,
    cuda_status,
)
from .device import (
    available_devices,
    backend_context,
    current_backend,
    device_capabilities,
    get_backend,
    get_default_backend,
    list_devices,
    resolve_backend,
    use_backend,
)
from .hybrid_backend import HybridBackend, HybridSequentialExecutor, estimate_layer_bytes, plan_placement
from .memory import (
    BufferPool,
    MemoryInfo,
    MemoryManager,
    OutOfMemoryError,
    cuda_memory_info,
    host_memory_info,
    memory_manager,
)
from .native_backend import (
    NativeCPUBackend,
    clear_native_cache,
    native_available,
    native_status,
)
from .numpy_backend import NumPyBackend

__all__ = [
    "ExecutionBackend",
    "ExecutionConfig",
    "NumPyBackend",
    "NativeCPUBackend",
    "CudaBackend",
    "HybridBackend",
    "AutoBackend",
    "CudaSequentialExecutor",
    "HybridSequentialExecutor",
    "BackendError",
    "BackendUnavailableError",
    "DeviceUnavailableError",
    "NativeExtensionError",
    "UnsupportedOperationError",
    "OutOfMemoryError",
    "MemoryInfo",
    "MemoryManager",
    "BufferPool",
    "VALID_DEVICES",
    "available_devices",
    "backend_context",
    "clear_cuda_cache",
    "clear_native_cache",
    "cuda_available",
    "cuda_extension",
    "cuda_memory_info",
    "cuda_status",
    "current_backend",
    "default_cpu_threads",
    "device_capabilities",
    "estimate_layer_bytes",
    "get_backend",
    "get_default_backend",
    "host_memory_info",
    "list_devices",
    "memory_manager",
    "native_available",
    "native_status",
    "normalize_device",
    "plan_placement",
    "resolve_backend",
    "select_backend",
    "use_backend",
]

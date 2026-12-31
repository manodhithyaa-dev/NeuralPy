# Execution Backends (NeuralPy 2.x)

NeuralPy 2.x separates the *model definition* (pure Python + NumPy, the public
API) from the *execution engine* (an optional native C++ CPU engine and an
optional CUDA GPU engine). A small, explicit backend layer decides where each
operation runs. The NumPy reference implementation is always available and is
the source of truth for numerical behaviour.

```
                 ┌──────────────────────────────────────────────┐
   public API →  │  layers / losses / optimizers / models (NumPy)│
                 └───────────────────┬──────────────────────────┘
                                     │  execution_backend
                 ┌───────────────────▼──────────────────────────┐
                 │              ExecutionBackend                 │
                 │  numpy │ cpu │ cuda │ hybrid │ auto          │
                 └───────┬────────┬───────┬────────┬─────────────┘
                         │        │       │        │
                 NumPy   │  _neuralpy_cpu.so │  _neuralpy_cuda.so
                 reference│  (C++17, OpenMP,  │  (CUDA C++ + cuBLAS)
                          │   OpenBLAS)       │
                          └───────────────────┴──────────────────────
```

## Choosing a device

```python
import numpy as np
from neuralpy import Sequential, Dense, ReLU

model = Sequential(
    [Dense(64, 32, seed=0), ReLU(), Dense(32, 10, seed=1)],
    loss="mse", optimizer="adam",
    device="auto",          # "numpy" | "cpu" | "cuda" | "hybrid" | "auto"
)
```

| device     | meaning                                                            |
|------------|--------------------------------------------------------------------|
| `numpy`    | Pure-NumPy reference (default, always available).                  |
| `cpu`      | Compiled C++17 CPU engine (float32/float64). Falls back to NumPy if not built. |
| `cuda`     | Genuine GPU execution (CUDA kernels + cuBLAS), float32.            |
| `hybrid`   | Layer-level CPU/GPU placement driven by a VRAM budget.             |
| `auto`     | Capability-aware selection (see below).                            |

You can also switch at runtime:

```python
model.to("cuda")          # binds the CUDA backend and casts float64 → float32
model.set_device("cpu", cpu_threads=4)
model.astype(np.float32)  # cast parameters/gradients/buffers to float32
```

Inspect what actually happened:

```python
from neuralpy.backends import device_capabilities, available_devices
print(available_devices())          # e.g. ['numpy', 'cpu', 'cuda', 'hybrid']
print(device_capabilities()["devices"]["cuda"])
print(model.execution_summary())     # backend, resolved device, selection reason
```

## NumPy reference backend

`NumPyBackend` (`device="numpy"`) is the authoritative implementation. Every
other backend is validated against it. It is always available and never
requires a compiler or GPU.

## Native C++ CPU engine

Built from `native/cpp` with CMake + pybind11 (`python scripts/build_native.py`).
It provides templated **float32 and float64** kernels for dense forward/backward
(cuBLAS-style `sgemm`/`dgemm` through OpenBLAS when discoverable, otherwise a
built-in OpenMP GEMM), activations, losses and the SGD/Adam/AdamW/RMSProp
optimizer steps. OpenMP parallelises the elementwise and reduction kernels;
the OpenMP and BLAS thread pools are kept in sync (`cpu_threads`).

```python
from neuralpy import Sequential, Dense, ReLU
model = Sequential([Dense(512, 256, seed=0), ReLU(), Dense(256, 10, seed=1)],
                   loss="mse", optimizer="adam", device="cpu")
model.astype(np.float32)          # native kernels run in float32 end to end
```

The extension is optional: if it is absent, `device="cpu"` transparently falls
back to NumPy with a recorded `fallback_reason`, and `device="cpu", strict=True`
raises `DeviceUnavailableError`.

## CUDA GPU backend

Built from `native/cuda` with CMake + nvcc (`python scripts/build_cuda.py`).
It performs genuine GPU computation: cuBLAS `Sgemm` for dense layers and custom
CUDA kernels for activations, losses and optimizers. Two execution paths exist:

* **Op-level** methods mirror the native CPU protocol and stage host arrays onto
  the device per call. They integrate transparently with every layer/loss/
  optimizer and are the basis for parity tests.
* **A device-resident sequential executor** keeps parameters, activations and
  optimizer state on the GPU across a whole forward/backward pass. Only the
  batch, the logits/gradient and the weight gradients cross the bus. This is
  what `Sequential` uses automatically for supported `Dense` + activation
  stacks, and it is what makes GPU training faster than the CPU on large
  workloads.

CUDA compute is **float32 only**. Requesting float64 on a CUDA/hybrid model
emits a `RuntimeWarning` and runs on the CPU/NumPy path (the base install never
silently claims GPU execution).

### Building the CUDA extension

```bash
# System toolkit
python scripts/build_cuda.py --cuda-root /usr/local/cuda

# or a pip-installed toolkit (nvidia-cuda-nvcc + nvidia-cuda-runtime + nvidia-cublas)
python scripts/build_cuda.py --cuda-root /path/to/toolkit --arch 89
```

The script discovers the toolkit via `--cuda-root`, `CUDA_HOME`/`CUDA_PATH`, or
`nvcc` on `PATH`, links `libcudart`/`libcublas` with an rpath, and copies
`_neuralpy_cuda*.so` into `neuralpy/backends/`. Set `NEURALPY_CUDA_LIBDIR` if
the runtime libraries live elsewhere.

## Hybrid CPU/GPU execution

`device="hybrid"` runs a model across the CPU and GPU at once. A placement
policy estimates each layer's parameters, gradients, optimizer state and
activations, compares the total against a VRAM budget, and:

1. places compute-heavy `Dense` layers on the GPU while the budget allows,
2. extends GPU placement to neighbouring activations to avoid boundary
   transfers,
3. runs everything else on the CPU.

Activations are transferred only at CPU↔GPU boundaries. If the GPU cannot hold
the whole model, the part that fits still runs on the GPU:

```python
model = Sequential([...], loss="mse", optimizer="adam", device="hybrid")
model.astype(np.float32)
model.predict(x)
print(model.execution_backend.capabilities()["placement"])
# {'reason': 'placed 4/5 layers on the GPU (2 dense layers, ... bytes estimated) ...',
#  'gpu_layers': 4, 'budget_bytes': ...}
```

Hybrid execution does **not** remove the total memory limit: host RAM must still
hold the CPU-placed parameters and activations.

## Automatic backend selection

`device="auto"` (`AutoBackend`) inspects real capabilities and the workload and
picks a backend, with a human-readable explanation:

* available CPU threads and whether the native extension is built,
* CUDA availability, free VRAM and the configured `gpu_memory_fraction`,
* the model's parameter count and per-sample FLOPs,
* the batch size and dtype,
* estimated device memory (parameters + gradients + optimizer state + activations).

It **never** selects CUDA just because a GPU exists: small models stay on the
CPU (transfer cost dominates), float64 models stay on the CPU (CUDA is
float32-only), and models that do not fit in VRAM use hybrid placement or the
CPU.

```python
from neuralpy.backends import select_backend
backend, explanation = select_backend(model, batch_size=128)
print(explanation["selected"], "→", explanation["reason"])
```

## Memory management

`neuralpy.backends.memory` provides:

* `host_memory_info()` / `cuda_memory_info()` – RAM and VRAM snapshots,
* `BufferPool` – size-bucketed, thread-safe reuse of temporary buffers. The
  CUDA/hybrid executors use a device pool for their activation and gradient
  buffers; a CPU pool is available for callers that need reusable temporaries.
* `MemoryManager` (`memory_manager()`) – process-wide reservations, pressure
  detection and a clear `OutOfMemoryError` instead of a deep allocation crash.

```python
from neuralpy.backends import memory_manager, host_memory_info, cuda_memory_info
snap = memory_manager().snapshot()
print(snap["host"], snap["cuda"], snap["reserved"])
```

The CUDA executor keeps its optimizer state (Adam moments, RMSProp averages,
SGD momentum) device-resident, so repeated training steps do not re-upload it.

## Installation

| install                          | command                                             |
|----------------------------------|-----------------------------------------------------|
| Base (NumPy only)                | `pip install neuralpy-framework`                    |
| Native CPU                       | `pip install ".[native]"` + `python scripts/build_native.py` |
| CUDA GPU                         | `pip install ".[cuda]"` + `python scripts/build_cuda.py`     |

The base install never requires a C++ compiler or CUDA toolkit.

## Troubleshooting

| symptom | fix |
|---------|-----|
| `native_available()` is `False` | Install `pybind11` + Python dev headers and run `scripts/build_native.py`. |
| `cuda_available()` is `False` | Build `scripts/build_cuda.py`; check `CUDA_HOME`/`--cuda-root`. |
| `ImportError: libcudart.so.13` | Set `NEURALPY_CUDA_LIBDIR` to the toolkit `lib` directory. |
| `device="cuda"` falls back | The model is float64; call `model.astype(np.float32)`. |
| CUDA slower than CPU | The workload is small; use `device="auto"` or the CPU backend. |

## Performance

See [benchmarks.md](benchmarks.md) for reproducible end-to-end numbers. In
short: the native CPU engine is consistently faster than NumPy; the CUDA/hybrid
backends win on large batches and models and lose on small ones; `auto` picks
the right one. No universal speedup is claimed.

## Limitations

* CUDA/hybrid are float32-only; no fp16/bf16.
* The device-resident executor supports `Dense` + `ReLU`/`LeakyReLU`/`Sigmoid`/
  `Tanh`/`GELU`/`Softmax`; other layers fall back to per-op dispatch. It is used
  by `Sequential` and by the `MLP`-family architectures (`MLP`, `DeepMLP`,
  `WideMLP`, `FullyConnectedClassifier`, `FullyConnectedRegressor`) for 2-D
  inputs; higher-rank inputs and unsupported stacks use per-layer dispatch.
* Hybrid placement is a heuristic, not an optimal scheduler.
* Memory pools reduce allocation churn but do not increase total capacity.

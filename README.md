# NeuralPy

**A lightweight, modular neural-network framework built on NumPy alone.**

NeuralPy implements layers, losses, optimizers, training utilities, and common
architectures with explicit `forward`/`backward` methods—no PyTorch,
TensorFlow, JAX, or autograd engine. It is designed for learning, small
experiments, deterministic CPU workflows, and readable extension.

**Version:** `2.0.0rc1` · **Distribution:** `neuralpy-framework` · **Import:**
`neuralpy` · **Python:** `>=3.9` (tested 3.9–3.14) · **NumPy:** `>=1.24`
(tested 1.24.0–2.6.0) · **License:** MIT

> **Release status:** `2.0.0rc1` is tagged `v2.0.0rc1` and published to
> **TestPyPI** as the first NeuralPy 2.x release candidate. Production PyPI
> publication is intentionally disabled. See [Installation](docs/INSTALLATION.md),
> [Execution Backends](docs/backends.md) and [Changelog](CHANGELOG.md).

---

## Why NeuralPy?

- **NumPy only by default.** One runtime dependency; pure-Python
  `py3-none-any` wheel. An optional, opt-in C++17 CPU backend can be built
  locally for accelerated kernels (`device="cpu"` / `"auto"`).
- **Transparent training.** Every module writes its own backward pass, and
  `grad_check_layer` / `grad_check_model` verify gradients numerically.
- **Complete workflows.** `Sequential`, `NeuralNetwork`, MLPs, CNNs,
  autoencoders, VAEs, MoE models, and a `Trainer` with callbacks, scheduling,
  early stopping, metrics, and checkpoint/resume.
- **Safe `.npz` archives.** Models save JSON metadata plus named arrays without
  pickle, and pruning masks/optimizer state round-trip.
- **Benchmarked performance.** Chunked optimizer updates, fused loss paths,
  wide-output Dense fast paths, and streaming evaluation reduce CPU time and
  memory in measured workloads.
- **Honest scope.** Limitations are documented up front rather than hidden.

---

## Installation

Requires Python `>=3.9` and `numpy>=1.24`.

### From TestPyPI (current 2.0.0rc1 release candidate)

```bash
python -m pip install \
  --index-url https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple/ \
  neuralpy-framework==2.0.0rc1
```

Production PyPI publication is disabled; use TestPyPI or a local
checkout. See [Installation](docs/INSTALLATION.md) for virtual environments,
verification, and troubleshooting.

### From a checkout (development)

```bash
python -m pip install -e ".[dev]"      # editable install + pytest
# or plain:
pip install -e .
pip install .
```

### Build and install locally

```bash
python -m pip install ".[build]"
python -m build
python -m twine check dist/*
# dist/neuralpy_framework-2.0.0rc1-py3-none-any.whl and .tar.gz
pip install dist/neuralpy_framework-2.0.0rc1-py3-none-any.whl
```

### Optional native C++ CPU engine

The base package remains NumPy-only. To opt in to accelerated CPU kernels from
a checkout (requires CMake, a C++17 compiler, Python development headers and
the `native` extra):

```bash
python -m pip install ".[native]"
python scripts/build_native.py
python -c "from neuralpy.backends import native_available, device_capabilities; print(native_available(), device_capabilities()['devices']['cpu'])"
```

The native engine supports **float32 and float64** dense/activation/loss/
optimizer kernels and uses cuBLAS-style OpenBLAS `sgemm`/`dgemm` when a BLAS
library is discoverable.

### Optional CUDA GPU engine

Genuine GPU execution (CUDA C++ kernels + cuBLAS) is opt-in and requires a CUDA
toolkit (system install or pip `nvidia-cuda-*` wheels) plus `pybind11`:

```bash
python -m pip install ".[cuda]"
python scripts/build_cuda.py --cuda-root /usr/local/cuda   # or CUDA_HOME
python -c "from neuralpy.backends import cuda_available, device_capabilities; print(cuda_available(), device_capabilities()['devices']['cuda'])"
```

Models accept `device="numpy"` (default reference), `"cpu"` (native C++),
`"cuda"` (GPU, float32), `"hybrid"` (layer-level CPU/GPU placement) and
`"auto"` (capability-aware selection). Removing the built extensions returns to
a clean NumPy fallback. See [Backends](docs/backends.md),
[Installation](docs/INSTALLATION.md), [Architecture](docs/architecture.md) and
[Benchmarks](docs/benchmarks.md).

The distribution name is `neuralpy-framework` (the PyPI name `neuralpy` is
occupied by an unrelated project); the import name remains `neuralpy`:

```python
import neuralpy as nf
from neuralpy import MLP
from neuralpy.layers import Dense, ReLU
print(nf.__version__)   # 2.0.0rc1
```

---

## Quick start

```python
import numpy as np
from neuralpy import MLP

rng = np.random.default_rng(0)
X = rng.normal(size=(256, 4))
y = (X[:, 0] + X[:, 1] > 0).astype(int)

model = MLP(
    input_dim=4,
    output_dim=2,
    hidden_dims=(32, 16),
    activation="relu",
    loss="cross_entropy",
    optimizer="adam",
    lr=0.01,
    metrics=["accuracy"],
    seed=0,
)
model.fit(X[:200], y[:200], epochs=10, batch_size=32, verbose=0, seed=0)
logits = model.predict(X[200:])                 # raw logits, shape (56, 2)
metrics = model.evaluate(X[200:], y[200:], return_metrics=True)
print(logits.shape, metrics["accuracy"])

model.save("model.npz")                         # JSON metadata + arrays, no pickle
restored = __import__("neuralpy").load_model("model.npz")
```

Key conventions:

- `predict` returns **raw outputs/logits**; `CrossEntropy` and
  `BinaryCrossEntropy` expect logits and apply stable softmax/sigmoid
  internally. Apply `Softmax()(logits, training=False)` for probabilities.
- `fit` takes **NumPy arrays**, not `DataLoader`s. For custom batching, iterate
  a loader and call `model.train_step(xb, yb)`.
- Models are seeded and deterministic in single-process sequential runs.
- `Sequential([...])` is uncompiled until `compile(...)` or `loss=` is passed.

Continue with [Getting Started](GETTING_STARTED.md),
[Core Concepts](docs/CORE_CONCEPTS.md), and
[Tutorials](docs/TUTORIALS.md).

---

## Feature overview

| Area | Highlights | Learn more |
| --- | --- | --- |
| Core | `Parameter`, `Module`, `Layer`, `ModuleList`, `Model`, `Sequential`, `NeuralNetwork`; `state_dict`, train/eval modes, gradient checking | [Core Concepts](docs/CORE_CONCEPTS.md), [Architecture](ARCHITECTURE.md) |
| Layers | Dense, activations, Dropout, BatchNorm, LayerNorm, Conv2D, pooling, Flatten, Embedding, MultiHeadAttention, TransformerBlock, residual blocks | [Layers](docs/LAYERS.md), [CNN Guide](docs/CNN_GUIDE.md), [Attention](docs/ATTENTION_AND_TRANSFORMERS.md) |
| Losses & optimizers | MSE, MAE, Huber, CrossEntropy, BinaryCrossEntropy, regularizers; SGD, RMSProp, Adam, AdamW; gradient clipping | [Losses](docs/LOSS_FUNCTIONS.md), [Optimizers](docs/OPTIMIZERS.md) |
| Training | `Trainer`, `History`, callbacks, CSV logging, early stopping, LR schedulers, gradient accumulation, checkpoint/resume, metrics | [Training Guide](docs/TRAINING_GUIDE.md), [Checkpoints](docs/CHECKPOINTS_AND_SERIALIZATION.md) |
| Architectures | MLP family, CNN/ResNet family, Autoencoder, DenoisingAutoencoder, VariationalAutoencoder, seven MoE models | [Neural Networks](docs/NEURAL_NETWORKS.md), [VAE](docs/VAE_GUIDE.md), [MoE](docs/MOE_GUIDE.md) |
| Data | Datasets, `DataLoader`, CSV loading, scalers, encoders, stratified splits, class weights, image augmentations | [Data Pipeline](docs/DATA_PIPELINE.md) |
| Parallelism | Sequential/thread/process backends, `DataParallelRunner`, `InferenceParallel`, `ExpertParallelExecutor` | [Parallel Processing](docs/PARALLEL_PROCESSING.md) |
| Compression & profiling | Mask-based pruning, simulated quantization, benchmarks, `Profiler`, memory accounting, `MemoryTracker` | [Advanced Features](docs/ADVANCED_FEATURES.md), [Profiling](docs/PROFILING_AND_BENCHMARKING.md) |
| Serialization | `.npz` archives with JSON metadata, masks, optimizer state, config round-trip, training checkpoints | [Serialization](docs/CHECKPOINTS_AND_SERIALIZATION.md) |
| Utilities | Validation helpers, per-module RNGs, logging, architecture/optimizer/loss registries | [API Reference](docs/api_reference.md) |

---

## Documentation map

| If you want to… | Start here |
| --- | --- |
| Install and verify NeuralPy | [Installation](docs/INSTALLATION.md) |
| Understand what NeuralPy is and is not | [Introduction](docs/INTRODUCTION.md), [Known limitations](docs/KNOWN_LIMITATIONS.md) |
| Train your first model | [Getting Started](GETTING_STARTED.md) |
| Learn the core object model and conventions | [Core Concepts](docs/CORE_CONCEPTS.md) |
| Follow complete worked tutorials | [Tutorials](docs/TUTORIALS.md) (regression, classification, CNNs, autoencoders, VAEs, MoE) |
| Control training, callbacks, and checkpoints | [Training Guide](docs/TRAINING_GUIDE.md) |
| Explore parallelism, MoE, pruning, quantization, profiling | [Advanced Features](docs/ADVANCED_FEATURES.md) |
| Run and compare the repository examples | [Examples Guide](docs/EXAMPLES_GUIDE.md), [`examples/`](examples/) |
| Understand internals and package layout | [Architecture](ARCHITECTURE.md), [Detailed Architecture](docs/architecture.md), [Execution Backends](docs/backends.md), [Project Structure](docs/PROJECT_STRUCTURE.md) |
| Look up classes, functions, and defaults | [API Reference](API_REFERENCE.md), [Detailed API Reference](docs/api_reference.md), [Usage Guide](USAGE_GUIDE.md) |
| Solve an error or question | [Troubleshooting](docs/TROUBLESHOOTING.md), [FAQ](docs/FAQ.md), [Debugging Guide](docs/DEBUGGING_GUIDE.md) |
| Check supported environments and security | [Compatibility](docs/COMPATIBILITY.md), [Packaging](docs/PACKAGING_AND_DISTRIBUTION.md), [Security](SECURITY.md) |
| Contribute or set up development | [Contributing](CONTRIBUTING.md), [Development Setup](DEVELOPMENT_SETUP.md), [Testing](docs/TESTING_GUIDE.md) |
| Track releases and roadmap | [Changelog](CHANGELOG.md), [Development Status](DEVELOPMENT_STATUS.md), [Roadmap](ROADMAP.md), [Release Guide](docs/RELEASE_GUIDE.md) |

Guides are grouped at [docs/guides.md](docs/guides.md). For a complete
single-document reference, see [USAGE_GUIDE.md](USAGE_GUIDE.md).

---

## Examples

Eight runnable scripts live in [`examples/`](examples/):

```bash
python examples/regression_mlp.py
python examples/classification_mlp.py
python examples/cnn_demo.py
python examples/autoencoder_vae.py
python examples/moe_demo.py
python examples/parallel_training.py
python examples/pruning_quantization_profiling.py
python examples/iris_legacy.py
```

Each expects the package installed or run from the repository root (they add
the checkout to `sys.path`). See the [Examples Guide](docs/EXAMPLES_GUIDE.md)
for expected output and what each script demonstrates.

### Legacy compatibility

The original single-file implementation and Iris artifacts live in
[`legacy/`](legacy/). `NeuralNetwork` mirrors the legacy API, and
`examples/iris_legacy.py` loads `legacy/iris_model.npz` with
`model.load(...)` (or `load_model_weights`) and reproduces legacy logits
exactly. Legacy archives lack metadata, so `load_model("legacy/iris_model.npz")`
intentionally raises; see the [Migration Guide](docs/MIGRATION_GUIDE.md).
Legacy files are not included in the wheel or sdist.

---

## Known limitations

NeuralPy is deliberately small and explicit:

- **No automatic differentiation.** Backward passes are written by hand per
  module; there is no autograd engine.
- **Precision is opt-in.** Parameters default to `float64`; `model.astype(np.float32)`
  switches a whole model (parameters, gradients, buffers) to float32. The CUDA
  and hybrid backends are **float32-only** (consumer GPUs have poor float64
  throughput); float64 tensors on a GPU backend fall back to the CPU/NumPy path
  with a warning. There is no mixed precision (fp16/bf16) path. The optional
  native CPU and CUDA backends are opt-in; the base install is NumPy-only.
- **GPU speedups are workload-dependent.** The CUDA backend wins on large
  batches/models and loses on small ones because of host/device transfer cost;
  `device="auto"` avoids the GPU for small or float64 models. See
  [Benchmarks](docs/benchmarks.md) for real numbers — no universal speedup is
  claimed.
- **Hybrid does not remove the RAM limit.** Layer-level placement keeps the
  part of a model that fits in VRAM on the GPU, but host RAM must still hold the
  CPU-placed parameters and activations.
- **Quantization is fake.** `quantize_model` writes dequantized float values
  back in place; arrays stay float and kernels are unchanged. Byte estimates
  are analytical only.
- **Pruning is mask-based.** Weights are zeroed and masks persist, but dense
  arrays keep their shapes; there is no memory saving or speedup.
- **MoE saves compute, not parameter memory.** Sparse dispatch skips inactive
  experts, but all expert parameters remain allocated; there is no token
  dropping or capacity factor.
- **No pickle, ONNX, or TorchScript export.** Serialization uses `.npz`
  archives containing JSON metadata and arrays.
- **Parallel caveats.** Process pools use spawn and add serialization
  overhead; BatchNorm/dropout/MoE auxiliary statistics are not synchronized
  from data-parallel replicas.

Read [Known limitations](docs/KNOWN_LIMITATIONS.md) for the full
design-grounded list and [Compatibility](docs/COMPATIBILITY.md) for verified
environments.

---

## Testing, benchmarks, and development

```bash
python -m compileall -q neuralpy
python -m pytest -q                    # 875 tests in the reference environment
for example in examples/*.py; do python "$example"; done
python benchmarks/run_all.py
.venv/bin/python benchmarks/bench_optimization.py --label current
```

CI runs compile checks, the test suite, all examples, a compatibility smoke
check, and clean wheel/sdist smoke installs across a Python 3.9–3.14 / NumPy
1.24.0–latest compatible matrix; the `v2.0.0rc1` release workflow publishes to
TestPyPI with production publication explicitly disabled. See the
[Testing Guide](docs/TESTING_GUIDE.md), [Benchmarks](docs/benchmarks.md), and
[Development Setup](DEVELOPMENT_SETUP.md).

Contributions are welcome: read [CONTRIBUTING.md](CONTRIBUTING.md),
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and
[docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md). Please report bugs with a
minimal reproduction and environment details.

---

## License

MIT — see [`LICENSE`](LICENSE). Copyright (c) 2026 NeuralPy Contributors.

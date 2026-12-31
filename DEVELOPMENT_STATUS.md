# NeuralPy Development Status

**Status:** Phase 14 complete; `v2.0.0rc2` release candidate prepared locally and **not yet published** (pending authorization); `v2.0.0rc1` was published to TestPyPI; production PyPI publication intentionally disabled.
**Version:** 2.0.0rc2 (prepared locally; `v2.0.0rc1` published on TestPyPI; production PyPI disabled)
**Last verified:** 2026-12-31
**Environment used:** Python 3.14.4 (`.venv`), NumPy 2.5.5, pytest 9.2.0,
Linux x86_64 (16 logical CPUs, OpenBLAS), setuptools 84.2.1, build 1.6.1;
local Docker matrix Python 3.9.25–3.14.11 with NumPy 1.24.0–2.6.0.

> **Stages 1–2 implementation update (2026-12-31):** added the pluggable
> execution-backend abstraction (`neuralpy/backends/`) and an optional CMake +
> pybind11 C++17 native CPU engine (`native/cpp/`, `scripts/build_native.py`).
> Existing APIs and default NumPy semantics are unchanged; the wheel stays pure
> Python/NumPy. Local verification: **939 passed, 3 warnings** (the warnings are
> expected NumPy reference-path NaN/inf parity warnings), native/NumPy kernel
> parity within ~1e-15, and clean NumPy-only wheel/sdist smoke tests. New
> benchmarks and honest limitations are recorded in
> [docs/benchmarks.md](docs/benchmarks.md),
> [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) and the section below.
> **Stages 3–8 (float32 native kernels, memory management, CUDA, hybrid
> scheduling, automatic selection, integration, tests, benchmarks, docs) were
> completed and released as `2.0.0rc2` — see the "Stage 3–8 implementation"
> section below.**

> **v1.0.2 release update (2026-12-31):** performance-focused patch release on
> top of `v1.0.1`. Added chunked/in-place optimizer updates, fused/chunked loss
> and activation paths, Dense fast paths, deterministic MoE dispatch and
> streaming classification evaluation; preserved public API and serialization
> contracts. Local verification: **875 passed** (45 new optimization regression
> tests), all 8 examples, clean wheel/sdist smoke tests, and baseline-vs-final
> numerical equivalence checks. Benchmarks show **1.76×–2.57×** workload step
> speedups, **40%–52%** lower first-step peak memory, and **66%–92%** lower
> steady peak memory. Release artifacts are published to TestPyPI as
> `neuralpy-framework==1.0.2`; production PyPI publication was skipped by the
> `ENABLE_PRODUCTION_PYPI` repository-variable guard. The Release workflow
> passed the build/validation and TestPyPI jobs. A subsequent CI run exposed
> NumPy 1.24-specific GELU chunked-path dtype promotion and BLAS-layout
> rounding assertions in the new tests; those were fixed on `main` (commit
> `209ea11`) and all 9 Python/NumPy matrix jobs plus the package job passed,
> while the immutable TestPyPI `1.0.2` artifact predates that follow-up fix.
> A fresh virtual environment installed and functionally verified the TestPyPI
> artifacts (`pip check` clean). See [CHANGELOG.md](CHANGELOG.md),
> [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md),
> [docs/RELEASE_GUIDE.md](docs/RELEASE_GUIDE.md) and
> [docs/benchmarks.md](docs/benchmarks.md). Sections below are historical
> release/pre-release records unless noted.

> **v1.0.1 release update (2026-12-29):** the `v1.0.1` tag was pushed at
> commit `64a0c5c`. The remote CI compatibility workflow passed all 9
> Python 3.9–3.14 / NumPy 1.24.0–2.6.0 matrix jobs and the package job. The
> tag-triggered Release workflow passed the build job and published
> `neuralpy-framework==1.0.1` to TestPyPI; the production `pypi` approval job
> remains waiting and production PyPI remains untouched. A fresh-venv TestPyPI
> install and functional smoke validation (wheel and sdist, 249 exports,
> training, serialization, checkpoints, MoE, numerical edge cases) passed with
> `pip check` clean. See [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md),
> [docs/PACKAGING_AND_DISTRIBUTION.md](docs/PACKAGING_AND_DISTRIBUTION.md),
> [docs/RELEASE_GUIDE.md](docs/RELEASE_GUIDE.md) and [CHANGELOG.md](CHANGELOG.md).
> Sections below are the historical development and pre-release log unless
> noted.

> **v1.0.0 release-preparation update (2026-12-29, historical):** the distribution name is
> `neuralpy-framework` (import package remains `neuralpy`), the full **792-test**
> suite and all 8 examples pass on **Python 3.9–3.14**, the sdist is minimal
> (no tests/docs/examples/benchmarks/audit/legacy), and the wheel/sdist pass
> `twine check` and clean-venv installs. Trusted Publishing is configured in
> `.github/workflows/release.yml`. On 2026-12-29 the `v1.0.0` tag published
> `neuralpy-framework` 1.0.0 to TestPyPI and a clean pip install was verified;
> production PyPI remains untouched and the production job is waiting for
> manual approval. See
> [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md),
> [docs/PACKAGING_AND_DISTRIBUTION.md](docs/PACKAGING_AND_DISTRIBUTION.md),
> [docs/RELEASE_GUIDE.md](docs/RELEASE_GUIDE.md) and
> [audit/PYPI_RELEASE_READINESS_REPORT.md](audit/PYPI_RELEASE_READINESS_REPORT.md).
> Sections below are the historical Phase 13 development log unless noted.

> **Final remediation update (2026-12-29, historical, before the `v1.0.1` tag):** closed the
> remaining F-01 edge cases (`softmax`/`log_softmax` NaN/`+inf` propagation and
> overflow-warning suppression for extreme finite rows), added F-04 deterministic
> callback/early-stopping restoration precedence (including buffer-only state
> changes), and re-verified the retained F-05–F-08 contracts. Added
> `tests/test_final_remediation.py` (38 tests); the full suite is **830 passed**
> locally and all 8 examples pass. The same 830-test suite, 8 examples and
> compatibility smoke passed locally in all 9 Python 3.9–3.14 / NumPy 1.24.0–2.6.0
> matrix combinations; CI now configures the same matrix. Current metadata
> (`pyproject.toml` and `neuralpy.__version__`) is `1.0.1` with release notes in
> [CHANGELOG.md](CHANGELOG.md); the historical `v1.0.0` tag, TestPyPI 1.0.0
> release facts, audit reports and benchmark results were preserved unchanged.
> Local `1.0.1` wheel/sdist build, `twine check`, and clean-venv wheel/sdist
> install smoke tests passed and are recorded in the workspace final-review
> reports; at that point nothing had yet been published or tagged (the
> subsequent `v1.0.1` release updates are recorded above). Sections below remain
> the historical Phase 13 development log unless noted.

## Stage 1–2 implementation (2026-12-31)

Scope implemented: backend abstraction/device management only (Stage 1) and
optional native C++ CPU engine only (Stage 2). CUDA, memory-aware hybrid
scheduling and host/device offloading are intentionally deferred to later
stages. The project version stays `1.0.2` until the later release bump.

### Architecture added

- `neuralpy/backends/config.py`: immutable `ExecutionConfig` validation and
  `default_cpu_threads` (detected physical cores, capped by affinity/logical
  CPUs).
- `neuralpy/backends/base.py`: `ExecutionBackend` protocol, error hierarchy,
  operation-dispatch contract and deepcopy/pickle-safe rebuild support.
- `neuralpy/backends/numpy_backend.py`: authoritative NumPy reference backend.
- `neuralpy/backends/native_backend.py`: lazy optional `_neuralpy_cpu` loader,
  runtime CBLAS discovery from system/NumPy/SciPy/process libraries, input
  validation, per-operation fallback and optimizer state handling.
- `neuralpy/backends/device.py`: capability detection, deterministic device
  resolution, NumPy fallback reasons, CUDA driver enumeration with honest
  `available=false`, `ContextVar` backend contexts.
- `neuralpy/backends/__init__.py` + top-level re-exports: 24 backend names,
  bringing `neuralpy.__all__` to 273.
- Native engine: `native/cpp/` CMake/pybind11 C++17 sources (`kernels.cpp`,
  `bindings.cpp`, `blas.cpp`, headers) with float64 Dense forward/backward,
  ReLU/LeakyReLU/Sigmoid/Tanh/GELU/softmax forward/backward, MSE/MAE/Huber/
  cross-entropy/BCE losses, and SGD/Adam/AdamW/RMSProp optimizer steps.
- Optional build helper: `scripts/build_native.py` (Python header detection,
  `--python-include`, `--clean`, `--no-copy`, CMake/pybind11 discovery).
- Integration: `core/layer.py`, `core/model.py`, `core/serialization.py`,
  `layers/dense.py`, `layers/activations.py`, `losses/base.py`,
  `losses/regression.py`, `losses/classification.py`, `optimizers/base.py`,
  `optimizers/adamw.py`; only explicitly configured models persist
  `execution_config` metadata so default checkpoints remain portable.
- Tests: `tests/test_backends.py` (64 tests) covering configuration/device
  validation, capability honesty, optional-extension fallback, contexts,
  unpickling/deepcopy, model propagation, checkpoint metadata/corruption
  handling, data-parallel integration, NumPy reference ops, native parity for
  all kernels/dtypes/edge cases, optimizer variants, thread safety and
  explicit OpenMP/BLAS thread coordination.
- Documentation: updated `docs/architecture.md`, `docs/api_reference.md`,
  `docs/guides.md`, `docs/benchmarks.md`, `docs/INSTALLATION.md`,
  `docs/KNOWN_LIMITATIONS.md`, `docs/THREAD_SAFETY.md` and this file.
- Tooling/artifacts: `.gitignore`, `MANIFEST.in`, `pyproject.toml` (`native`
  extra `pybind11>=2.11`), `benchmarks/bench_backends.py` and
  `benchmarks/results/native_backend.json`; protected
  `benchmarks/results/optimization_baseline.json` was not modified.

### Verified acceptance results

- **Tests:** `.venv/bin/python -m pytest -q` → **939 passed, 3 warnings** in
  7.56 s (Python 3.14.4, NumPy 2.5.5). The 3 warnings are NumPy reference
  uint/NaN edge-path RuntimeWarnings in parity tests, not failures.
- **Native parity:** Dense forward/backward outputs, all activations, softmax,
  all supported losses and optimizer variants match NumPy within numerical
  precision (weights always identical; GELU/loss differences <= ~2.5e-15).
- **Benchmarks:** `benchmarks/bench_backends.py` adds 14 kernel rows plus
  end-to-end training. On this machine (8 physical cores, OpenMP + OpenBLAS
  both 8 threads): GELU fwd 21.47×, GELU bwd 15.38×, sigmoid 10.14×, BCE
  12.57×, softmax 4.40×, MSE 4.56×, cross-entropy 3.44×, Adam 2.75×, smaller
  Dense/ReLU gains ~1.03–1.93×; small-model end-to-end training was **0.81×**
  (slower than NumPy) due to per-layer dispatch overhead. Raw samples are kept
  in `benchmarks/results/native_backend.json`. No universal speedup is claimed.
- **Packaging/fallback:** `python -m build` produced
  `neuralpy_framework-1.0.2-py3-none-any.whl` and `.tar.gz`, both passed
  `twine check`; wheel contains `neuralpy/backends/*.py` but no `.so`/native
  sources, while sdist includes optional native sources and build script.
  Clean target-directory install reported `native_available() == False`,
  `device='cpu'` returned `NumPyBackend` with explicit fallback reason,
  `strict=True` and `device='cuda'` raised `DeviceUnavailableError`, and a
  train/predict smoke test ran on the fallback.
- **Native build/install:** `scripts/build_native.py` built and installed the
  extension into `neuralpy/backends/`; capabilities reported `openmp=True`,
  `active_threads=8`, `blas_threads=8`, `blas_symbol=scipy_cblas_dgemm64_`,
  `dense_backend=cblas`, compiler `g++ 15.2.0`. Removing the extension returns
  to the clean NumPy fallback.

### Known limitations accepted for Stages 1–2

- Native kernels accept contiguous float64 arrays (and int64 labels for
  cross-entropy); other dtypes/layouts/operations fall back per operation.
- OpenMP and OpenBLAS thread counts are process-global; multiple native
  backend instances with different `cpu_threads` share the last setting.
- Small models can be slower on the native path; performance is workload- and
  machine-dependent.
- CUDA device detection is informational only; CUDA/hybrid execution and
  GPU/offload config fields are unimplemented placeholders.
- System Python development headers were absent on this machine; the local
  native build used headers extracted under `/tmp/opencode/pydev/root` via
  `--python-include`. Normal users need `python3-dev` (or equivalent).
- No GitHub push, PyPI/TestPyPI publication, or version bump was performed.

## Stage 3–8 implementation (2026-12-31)

The native execution architecture was completed: float32/float64 native CPU
kernels, a memory-management subsystem, a genuine CUDA backend, hybrid
layer-level CPU/GPU execution, capability-aware automatic selection, full
integration, tests, benchmarks and documentation.

### 2.0.0rc2 correctness fixes (2026-12-31)

- **CUDA optimizer no longer reads uninitialised VRAM.** The device executor
  refreshes its device weight buffers before the optimizer step whenever they
  are not known to be current, so a model whose `forward` did not go through
  the executor (previously `MLP`) can no longer be corrupted. Verified: `MLP`
  on CUDA matches the NumPy reference to ~1e-7 over multiple steps.
- **`MLP`-family architectures use the device-resident executor.**
  `Architecture._model_executor()` mirrors `Sequential`, and `MLP.forward` /
  `backward` use it for 2-D inputs and supported layer stacks. Measured on
  `3072->1024->512->256->128`, batch 128: CUDA 7.9 ms/step vs native CPU
  22.1 ms/step vs NumPy 37.8 ms/step.
- **Optimizer state survives CUDA checkpoints.** `optimizer.state` is synced
  lazily on `state_dict()` and restored on `load_state_dict()`.
- `device=`/`execution_config=` added to `MLP`, `DeepMLP`, `WideMLP`,
  `FullyConnectedClassifier`, `FullyConnectedRegressor`, `ResidualMLP`.
- New `tests/test_mlp_backends.py` (32 tests) and
  `benchmarks/bench_handwriting_backends.py`; full suite now **1029 passed**.

### Architecture added

- `native/cpp` upgraded to templated float32/float64 kernels
  (`include/neuralpy/cpu/kernels.hpp`, `src/cpu/kernels.cpp`,
  `src/cpu/blas.hpp`, `src/cpu/blas.cpp`, `src/cpu/bindings.cpp`) with
  `sgemm`/`dgemm` dispatch and dtype-checked bindings.
- `native/cuda` (new): `include/neuralpy/cuda/engine.hpp`,
  `src/cuda/engine.cu` (cuBLAS GEMM + CUDA kernels for activations, losses and
  optimizers), `src/cuda/bindings.cpp`, `CMakeLists.txt`.
- `scripts/build_cuda.py` (new): CUDA toolkit discovery, CMake/nvcc build,
  rpath linking, extension install.
- `neuralpy/backends/memory.py` (new): `host_memory_info`, `cuda_memory_info`,
  `BufferPool`, `MemoryManager`, `OutOfMemoryError`, `memory_manager`.
- `neuralpy/backends/cuda_backend.py` (new): `CudaBackend` (op-level) and
  `CudaSequentialExecutor` (device-resident forward/backward/optimizer).
- `neuralpy/backends/hybrid_backend.py` (new): `HybridBackend`,
  `HybridSequentialExecutor`, `plan_placement`, `estimate_layer_bytes`.
- `neuralpy/backends/auto.py` (new): `select_backend`, `AutoBackend`.
- `neuralpy/backends/device.py`: real CUDA/hybrid capability detection and
  `get_backend`/`_rebuild_backend` wiring.
- `neuralpy/backends/base.py`: `model_executor`, `optimizer_step_for_model`.
- `neuralpy/core/parameter.py`: `Parameter.astype`.
- `neuralpy/core/layer.py`: `Module.astype`/`to_dtype`, `_maybe_cast_for_backend`,
  `__getstate__`/`__setstate__` (drop transient executor cache).
- `neuralpy/core/model.py`: `Sequential.forward/backward` delegate to a
  device-resident executor when the backend provides one.
- `neuralpy/optimizers/base.py`: optimizer step routed through
  `optimizer_step_for_model`.
- `docs/backends.md` (new) plus updates to README, INSTALLATION,
  KNOWN_LIMITATIONS, benchmarks and this file.

### Verified acceptance results

- **Native CPU float32/float64:** `tests/test_backends.py` `TestNativeFloat32`
  validates dense forward/backward, activations, losses and full-model float32
  training against the NumPy reference.
- **CUDA parity:** `tests/test_cuda_backend.py` validates dense/activation/loss/
  optimizer parity, the device-resident executor, batch-size changes and the
  unsupported-layer fallback on the RTX 4050.
- **Hybrid parity:** `tests/test_hybrid_backend.py` validates placement,
  forward/backward parity, genuine GPU placement and convergence.
- **Auto selection:** `tests/test_hybrid_backend.py::TestAutoSelection` validates
  CPU for small/float64 models and CUDA for the large float32 model.
- **Memory:** `tests/test_memory.py` validates pools, reservations, pressure,
  OOM handling and thread safety.
- **Full suite:** `995 passed` (was 939 before this work).
- **Base install:** with both extensions removed, `available_devices()` returns
  `['numpy']`, `device="cpu"`/`"auto"` fall back with reasons, and
  `device="cuda"`/`"hybrid"` raise `DeviceUnavailableError` with `strict=True`.
- **sdist:** includes `native/cpp`, `native/cuda`, `scripts/build_native.py` and
  `scripts/build_cuda.py`; the wheel stays `py3-none-any`.
- **Benchmarks:** `benchmarks/bench_execution_backends.py` records honest
  end-to-end numbers for all five backends (see `docs/benchmarks.md` §10).

### Known limitations accepted for Stages 3–8

- CUDA/hybrid are float32-only; float64 tensors warn and run on the CPU/NumPy
  path. No fp16/bf16.
- The device-resident executor supports `Dense` + `ReLU`/`LeakyReLU`/`Sigmoid`/
  `Tanh`/`GELU`/`Softmax`; other layers use per-op dispatch.
- Hybrid placement is a heuristic; it does not remove the total RAM limit.
- `allow_offloading`/`allow_prefetch`/`async_transfers` are validated and
  serialized but transfers remain synchronous.
- The local CUDA build used a pip-installed CUDA 13.5 toolkit under
  `/tmp/opencode/cuda_sdk13`; normal users need a system toolkit or the
  `nvidia-cuda-*` wheels.
- No GitHub push, PyPI/TestPyPI publication, or version bump was performed.

## Completed work

### Phase 1 — Core engine (`neuralpy/core/`)

- `Parameter` with data, accumulated gradients, `requires_grad`, `decay` flag,
  optional boolean pruning mask, `zero_grad`, `apply_mask`, `copy`.
- `Module`/`Layer`/`ModuleList`: automatic parameter and buffer registration,
  recursive traversal (`named_parameters`, `named_buffers`, `named_modules`),
  `state_dict`/`load_state_dict` (strict, in-place, mask-applying), train/eval
  modes, per-module RNGs, `count_params`, `auxiliary_loss`.
- `Model`: compile, loss/compute_gradients, regularization, `train_step`,
  `predict`, `evaluate`, `fit`, `summary`, save/load/export, `prune`,
  `get_config`/`from_config`, `total_auxiliary_loss`.
- `Sequential` (uncompiled by default) and legacy-compatible `NeuralNetwork`
  (now defaults to Adam when a loss is supplied without an optimizer, matching
  the original API).
- Initialization module (`he`/`xavier`/`lecun`/`orthogonal`/... + aliases and
  `compute_fans`), stable operations (`sigmoid`, `softmax`, `log_softmax`,
  `one_hot`, `im2col`/`col2im`, `conv2d_forward/backward`), numerical gradient
  checks (`numerical_gradient`, `grad_check_layer`, `grad_check_model`),
  `.npz` serialization without pickle plus legacy key mapping.

### Phase 2 — Layers (`neuralpy/layers/`)

`Dense`, `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `Softmax`, `GELU`, `Identity`,
`Dropout`, `BatchNorm`, `LayerNorm`, `Flatten`, `Conv2D` (groups, stride,
padding, dilation, channels-last), `MaxPool2D`, `AvgPool2D`,
`GlobalAveragePooling2D`, `Embedding`, `MultiHeadAttention`,
`TransformerBlock`, `Residual`, `ResidualMLPBlock`, activation/norm helpers.

### Phase 3 — Losses and optimizers

- Losses: `MSE`, `MAE`, `Huber`, `CrossEntropy` (label smoothing, class
  weights, ignore index, soft targets), `BinaryCrossEntropy`, L1/L2/weight
  decay regularizers, loss registry.
- Optimizers: `SGD` (momentum, Nesterov, dampening), `RMSProp` (centered,
  momentum), `Adam`, `AdamW` (decoupled decay), gradient norm/value clipping,
  optimizer registry with aliases.

### Phase 4 — Architectures (`neuralpy/architectures/`)

- MLP family: `MLP`, `DeepMLP`, `WideMLP`, `ResidualMLP`,
  `FullyConnectedClassifier`, `FullyConnectedRegressor`.
- CNN family: `BasicCNN`, `DeepCNN`, `ResNetCNN`, `CNNClassifier`,
  `ResidualConvBlock`.
- Autoencoders: `Autoencoder`, `DenoisingAutoencoder`,
  `VariationalAutoencoder` (reparameterisation, KL term with `beta`, sampling).
- MoE architectures: `DenseMoE`, `SparseMoE`, `Top1MoE`, `Top2MoE`,
  `ResidualMoE`, `HierarchicalMoE`, `CNNMoE`.
- Architecture registry (`register/get/list/create_architecture`) with aliases
  and config round-tripping.

### Phase 5 — Mixture-of-Experts engine (`neuralpy/moe/`)

Router, Expert, custom expert factories, top-k/top-1/top-2/soft routing, sparse
and dense dispatch (forward/backward), Switch-style load-balancing auxiliary
loss, routing metrics (expert load, utilisation, load imbalance, NMI,
specialisation, routing statistics, visualisation data), `MoELayer` with
cached backward, routing stats accessors and validation.

### Phase 6 — Parallel backends (`neuralpy/parallel/`)

Sequential, thread and spawn-context multiprocessing backends with order
preservation; `make_backend`/`default_num_workers`; `DataParallelRunner`
(sharding, gradient accumulation, train_step, fit, validation, model
validation, closed-pool errors); `InferenceParallel` (weight sync before each
call, batch sharding, order preservation); `ExpertParallelExecutor` for sparse
top-k MoE; module-level spawn-safe worker functions.

### Phase 7 — Training system (`neuralpy/training/`)

`Trainer`, `History` (list-compatible plus `.history`/`.best`/`.best_epoch`),
callbacks (`ModelCheckpoint`, `CSVLogger`, `LambdaCallback`,
`BatchProgressCallback`), schedulers (`StepLR`, `ExponentialLR`,
`CosineAnnealingLR`, `ReduceLROnPlateau`, `WarmupLR`), `EarlyStopping`,
checkpoint manager/save/load/resume, gradient accumulation and clipping,
metrics (`Accuracy`, `BinaryAccuracy`, `MeanSquaredError`,
`MeanAbsoluteError`, `R2Score`, confusion matrix, precision/recall/F1).

### Phase 8 — Regularization, pruning, quantization, profiling

- L1/L2 model regularization (`Model.compile(l1=..., l2=...)`).
- Magnitude pruning (unstructured and structured along a chosen axis), mask
  intersection/replacement, statistics, persistence through save/load and
  optimizer steps (`utils/pruning.py`).
- Fake quantization for tensors/models with symmetric/asymmetric and
  per-tensor/per-channel modes, dequantization, model reports and size
  estimates (`utils/quantization.py`).
- Timing benchmarks, memory accounting, layer profiler
  (`profiling/benchmarks.py`, `memory.py`, `profiler.py`).

### Phase 9 — Data loading (`neuralpy/data/`)

`Dataset`/`ArrayDataset` (with stratified split)/`Subset`/`CSVDataset`/
`load_csv`, `DataLoader`, `StandardScaler`, `MinMaxScaler`, `LabelEncoder`,
`OneHotEncoder`, `Normalizer`, `compute_class_weights`, `train_test_split`,
augmentations (`random_horizontal_flip`, `random_translate`, `gaussian_noise`,
`mixup`, `augment_batch`).

### Phase 10 — Validation/utilities (`neuralpy/utils/`)

Input validators, seeded RNG helpers, logging helpers, pruning and quantization
utilities (also re-exported at top level).

### Phase 11 — Documentation, examples, packaging

- `README.md`, `LICENSE` (MIT), `docs/architecture.md`,
  `docs/api_reference.md`, `docs/guides.md`, `docs/benchmarks.md`, this file.
- 8 runnable examples in `examples/` (all executed successfully):
  `iris_legacy.py`, `regression_mlp.py`, `classification_mlp.py`,
  `cnn_demo.py`, `autoencoder_vae.py`, `moe_demo.py`,
  `parallel_training.py`, `pruning_quantization_profiling.py`.
- `pyproject.toml` (setuptools, distribution name `neuralpy-framework`, import
  package `neuralpy`, version `1.0.0`, NumPy as only runtime dependency,
  `py.typed` package data, pytest config).
- Original `neural_network.py`, `main.py`, `iris_model.npz`,
  `iris_preprocessing.npz` preserved untouched in `legacy/` (see the legacy
  organization note below).

### Phase 12 — Tests (`tests/`)

**Result: 487 passed, 0 failed in ~5 s** (`.venv/bin/python -m pytest tests -q`; 4.65 s before cleanup, 5.59 s after cleanup, 5.22 s after legacy relocation, 4.60 s from the unpacked sdist).

| File | Tests | Coverage focus |
| --- | ---: | --- |
| `tests/test_core.py` | 65 | Module/Parameter/Model/Sequential/NeuralNetwork, init, operations, gradient checks, serialization, legacy loading. |
| `tests/test_layers.py` | 72 | All layers, forward/backward, grad checks, modes, validation, configs. |
| `tests/test_losses_optimizers.py` | 30 | Loss values/gradients, numerical checks, optimizers, clipping, registries. |
| `tests/test_training.py` | 40 | Trainer, callbacks, schedulers, early stopping, checkpoints/resume, metrics, gradient accumulation/clipping. |
| `tests/test_architectures.py` | 96 | MLP/CNN/ResNet/AE/DAE/VAE/MoE architectures, registry, config round-trip, training smoke tests. |
| `tests/test_moe.py` | 42 | Routing, dispatch, balancing, metrics, MoELayer, expert parallel, validation. |
| `tests/test_data.py` | 22 | Datasets, splits, loaders, CSV loading, preprocessing, augmentations, class weights. |
| `tests/test_parallel.py` | 37 | Backends, data-parallel parity (seq/thread/process), inference parallel, expert parallel, error paths. |
| `tests/test_utils.py` | 43 | Validation, RNG/logging, initialization, operations, gradient checks, pruning, quantization. |
| `tests/test_profiling.py` | 17 | Timing, benchmark state restoration, memory accounting, memory tracker, profiler. |
| `tests/test_packaging.py` | 23 | Public API/export consistency, metadata, docs/examples/benchmarks validity, legacy artefacts. |

Bugs found and fixed during testing (all in new code, not the legacy files):

- `moe/expert.py`: invalid `hidden_dims` now raises `TypeError` consistently.
- `moe/routing.py`: `gate_grad_to_raw_grad` validates 2-D matching shapes.
- `moe/metrics.py`: `expert_load` counts unassigned experts when probabilities
  are supplied.
- `parallel/data_parallel.py`: sequential backend `_accumulate` previously
  overwrote pre-existing master gradients; it now snapshots/restores them so
  micro-batch accumulation matches single-process training. Non-string
  backends now raise `TypeError`.
- `training/trainer.py`: validation-data unpacking, scheduler `base_lr`
  restoration, CSV header handling on append.
- `architectures/base.py`: string optimizers now receive the architecture `lr`;
  `validate_input_shape` raises `TypeError` for invalid types.
- `data/preprocessing.py`: stratified quota allocation uses exact integer
  arithmetic (largest remainder) to avoid float tie misallocation.
- `utils/validation.py`: `check_probability` rejects strings/bools; `check_array`
  dtype handling and error conversion fixed.
- `utils/quantization.py`: `quantize_tensor` rejects empty arrays clearly.
- `profiling/benchmarks.py`: self-supervised `y=None` no longer crashes on
  `np.asarray(None)` producing object dtype.
- `profiling/memory.py`: `estimate_training_memory` raises `TypeError` for bool
  or non-integer `optimizer_slots`, `ValueError` for negative values.
- `core/operations.py`: removed a dead duplicate `raise` statement.
- `core/model.py`: `NeuralNetwork(layers, loss=...)` defaults to `Adam` when no
  optimizer is supplied (restores original legacy behaviour).
- `neuralpy/__init__.py`: top-level exports expanded from 208 to 249 so that
  every public sub-package export is also importable from `neuralpy`.

### Phase 13 — Benchmarks (`benchmarks/`)

Scripts: `common.py`, `bench_parallel.py`, `bench_moe.py`, `run_all.py`,
`bench_pytorch_baseline.py` (optional external baseline; skipped because
PyTorch is not installed — no PyTorch numbers are claimed). Raw JSON:
`benchmarks/results/all_benchmarks.json` (run took 10.8 s; rerun after cleanup with identical convergence metrics and parity checks).

Key measured results (same environment as above; full tables and caveats in
[docs/benchmarks.md](docs/benchmarks.md)):

**Data-parallel MLP training** (32->256->128->2, 41,602 params, 4,096 samples,
batch 64, 4 epochs, shuffle disabled):

| Backend (workers) | Epoch time (s) | Samples/s | Max \|dW\| vs sequential |
| --- | ---: | ---: | ---: |
| sequential (1) | 0.072 | 56,863 | 0 |
| thread (2) | 0.057 | 72,038 | 6.9e-16 |
| thread (4) | 0.085 | 48,114 | 2.7e-16 |
| process (2) | 0.114 | 35,834 | 6.9e-16 |
| process (4) | 0.249 | 16,442 | 2.7e-16 |

All configurations reached identical test MSE (0.08998). Process pools pay
~0.2-0.3 s startup and serialization overhead.

**Parallel inference** (64->512->256->10, 167,178 params, 2,048 samples, batch
128): sequential 5.98 ms (343k samples/s), thread 2/4 workers 8.84/15.98 ms,
process 2/4 workers 406/569 ms; all outputs identical (`max|dPred| = 0`).
Process and thread parallelism did not speed up inference for this model;
single-process batching is the main lever (batch 1: 67.7 ms vs batch 128:
7.63 ms).

**MoE dispatch** (8 experts, 64->128->128->64, 265,224 params stored in all
configurations, 256 tokens):

| Config | Forward (ms) | Forward+backward (ms) | Tokens/s | Aux loss |
| --- | ---: | ---: | ---: | ---: |
| sparse top-1 | 0.66 | 1.92 | 133,232 | 0.0103 |
| sparse top-2 | 1.19 | 3.26 | 78,482 | 0.0102 |
| dense top-1 | 2.24 | 10.68 | 23,964 | 0.0103 |
| dense top-2 | 2.14 | 9.81 | 26,098 | 0.0102 |
| soft (all experts) | 3.89 | 8.59 | 29,796 | 0.0000 |

Sparse vs dense speedups (forward+backward): **5.56x** (top-1), **3.01x**
(top-2), **4.47x** (sparse top-1 vs soft). Sparse/dense outputs match exactly
(max diff 0). Parameter memory is unchanged by sparsity (2,121,792 bytes).

**Expert-parallel MoE** (top-2, 8 experts, 256 tokens, 4 workers):
plain 3.49 ms, sequential executor 4.07 ms, thread executor 2.87 ms (1.22x
faster), process executor 15.02 ms; outputs and gradients identical to plain
(max diff 0).

**MoE convergence** (8->24->4, 3,367 params, synthetic 4-class clusters, 20
epochs, batch 32): all three variants reached test accuracy 1.0000; test loss
sparse top-1 0.0120, sparse top-2 0.0093, dense soft 0.0003; test expert counts
[36, 65, 27], [122, 79, 55], [128, 128, 128] respectively.

## Packaging verification (release preparation, 2026-12-29)

```bash
.venv/bin/python -m build
# -> dist/neuralpy_framework-1.0.0-py3-none-any.whl (84 files)
# -> dist/neuralpy_framework-1.0.0.tar.gz (104 entries)
.venv/bin/python -m twine check dist/*
# PASSED for both artifacts
```

- Distribution name `neuralpy-framework`; import package `neuralpy`; version
  `1.0.0`; runtime dependency `numpy>=1.24`; `neuralpy/py.typed` and MIT
  `LICENSE` included; no `tests/`, `docs/`, `examples/`, `benchmarks/`,
  `audit/`, `legacy/`, `.github/` or `.venv/` in either artifact.
- The wheel and minimal sdist both install normally in clean Python 3.14.4
  virtual environments, resolve NumPy from PyPI, and pass a representative
  train/predict/save/load/checkpoint/legacy-format smoke script with 249
  public exports.
- Full suite and examples pass on Python 3.9–3.14 (792 tests each) via the
  container matrix; CI uses `ubuntu-22.04` for Python 3.9 and `ubuntu-latest`
  for 3.10–3.14.
- The `.venv` keeps NeuralPy installed editable. Generated `build/`, `dist/`
  and `neuralpy_framework.egg-info/` are ignored by `.gitignore` and are not
  committed.

## Repository cleanup audit (2026-12-28)

A local Git history was initialised for reversibility (the repository arrived
without `.git`):

- baseline commit: `chore: baseline snapshot before repository cleanup audit`
  (120 tracked files; `.venv/` and caches excluded);
- cleanup commit: repository cleanup and production-readiness changes.

Deleted (all recoverable from the baseline commit or regenerated on demand):

- `requirements.txt` — stale legacy duplicate of `pyproject.toml` dependency
  metadata (`datasets` was only needed by the untouched `legacy/main.py`);
  nothing in the package, tests, examples or docs imports/reads it.
- `dist/neuralpy-1.0.0-*.{whl,tar.gz}` — old pre-cleanup build outputs;
  rebuilt and verified after cleanup, then removed from the working tree.
- Generated `build/`, `neuralpy.egg-info/`, `.pytest_cache/` and every
  `__pycache__/` directory (including the root
  `__pycache__/neural_network.cpython-314.pyc`).

Retained (dependencies audited before deciding):

- `legacy/neural_network.py`, `legacy/main.py`, `legacy/iris_model.npz`,
  `legacy/iris_preprocessing.npz` — required by `tests/test_packaging.py`,
  `tests/test_core.py`, `tests/test_parallel.py`, `examples/iris_legacy.py`
  and the documented backward-compatibility contract (legacy checkpoint
  loading with exact logit parity). They were originally at the repository
  root and were moved unchanged into `legacy/` by a follow-up refactor. As of
  the 1.0.0 release preparation they are excluded from both the wheel and the
  minimal sdist; use a repository checkout for the legacy scripts and tests
  that reference them.
- `benchmarks/results/all_benchmarks.json` — raw measurements referenced by
  tests and documentation; regenerated after cleanup.
- `docs/*.md`, `README.md`, `DEVELOPMENT_STATUS.md` — distinct, non-duplicate
  references (architecture, API, guides, benchmarks, status).
- `tests/`, `examples/`, `benchmarks/` — each exercised by verification.

Added/modified: `.gitignore`, `MANIFEST.in`, `README.md`,
`DEVELOPMENT_STATUS.md`, `docs/benchmarks.md` and a stale output-filename
reference in `benchmarks/bench_parallel.py`'s docstring.

### Legacy organization (follow-up)

The four legacy files were relocated unchanged from the repository root into
`legacy/`: `legacy/neural_network.py`, `legacy/main.py`,
`legacy/iris_model.npz` and `legacy/iris_preprocessing.npz`. `legacy/` holds
the original implementation and compatibility fixtures; it is not part of the
installed wheel or the current minimal sdist (historical Phase 13 builds
included it in the sdist so legacy tests ran from the extracted tree).
References were updated in
`examples/iris_legacy.py`, `tests/test_packaging.py`, `tests/test_core.py`,
`tests/test_parallel.py`, `MANIFEST.in`, `README.md`, `docs/architecture.md`,
`docs/guides.md`, two docstring/comment references in `neuralpy/core/`, and
this file. Legacy file contents and checkpoint-loading behaviour are unchanged. After
relocation: all 487 tests and all 8 examples passed; wheel/sdist builds,
clean-venv installation, and legacy compatibility tests from the unpacked
sdist all passed.

## Known limitations and unsupported functionality

These are deliberate, documented boundaries — not hidden failures:

1. **No automatic differentiation engine.** Backward passes are hand-written
   per module and verified via numerical gradient checks. Custom modules must
   implement `backward` and cache their forward state themselves.
2. **No mixed-precision training.** fp16/bf16 autocast, loss scaling and
   low-precision kernels are not implemented.
3. **Quantization is fake (simulated) and evaluation-oriented.**
   `quantize_model`/`fake_quantize_parameter` write dequantized floats back in
   place; weights remain float64, kernels are unchanged and there is no speedup
   or memory reduction. `quantize_tensor` produces real integer codes for
   offline analysis, and size/compression figures from `estimate_quantized_size`
   are analytical estimates, not on-disk archive measurements.
4. **Pruning is mask-based.** Masked weights are zeroed and kept zero, but dense
   kernels/matrices keep their original shapes, so there is no sparse storage,
   memory saving or speedup. `clear_parameter_mask` does not restore zeroed
   values.
5. **MoE does not reduce parameter storage.** Sparse dispatch skips computation
   for inactive experts per token (measured speedups above), but all expert
   parameters stay allocated in memory and in checkpoints.
6. **`DataParallelRunner` limitations.** It shards batches across replicas and
   averages gradients; exact parity with single-process training is expected
   for deterministic per-sample losses (tests cover MSE and cross-entropy MLPs
   with L1/L2 across sequential/thread/process). BatchNorm running-stat
   updates, dropout randomness, VAE sampling RNG and MoE auxiliary losses on
   workers are not aggregated back to the master, so models relying on those
   may differ from single-process runs. Thread replicas require
   `copy.deepcopy`-able models; process mode requires picklable models
   (spawn). Process pools add startup and per-batch serialization cost and only
   help for sufficiently heavy work.
7. **`ExpertParallelExecutor` limitations.** Works with sparse top-k MoE.
   Process mode allows one backward per forward cache and does not copy expert
   buffer updates (e.g. BatchNorm running stats) back from workers.
8. **`Model.fit` history does not include training-set accuracy/metrics per
   epoch.** It records `loss`, `data_loss`, `reg_loss`, `lr`, `time` and
   validation metrics; use `evaluate`/`predict` for dataset-level metrics.
9. **Legacy files and `legacy/main.py`.** The original implementation and
   compatibility fixtures live untouched in `legacy/` and are not part of the
   installed wheel or minimal sdist. Legacy scripts such as
   `legacy/main.py` therefore require a repository checkout.
   `neuralpy.load_model` rejects metadata-less legacy
   archives; construct the matching `NeuralNetwork` and call `.load()` (or
   `load_model_weights`). The untouched `legacy/main.py` still requires the
   HuggingFace `datasets` package and network access for the Iris dataset, and
   writes its checkpoints to the current working directory;
   `legacy/iris_preprocessing.npz` only stores `mean`, `std`, `class_names`.
10. **No GPU execution, no real sparse kernels, no ONNX/TorchScript export.**
    `model.export` means saving a metadata + weights archive without optimizer
    state. Everything runs on CPU with NumPy/BLAS; the optional native C++ CPU
    engine supports a subset of float64 contiguous operations. CUDA driver
    devices may be reported by `device_capabilities()` but `cuda`/`hybrid`
    execution is not implemented.
11. **Python support.** The full 792-test suite and all examples pass on
    Python 3.9–3.14 (NumPy 2.0.2–2.6.0); the `numpy>=1.24` lower bound was not
    independently tested below 2.0.2.
12. **Per-layer profiling** requires a top-level `layers` `ModuleList`
    (Sequential, MLP, CNN classifiers). Other models return an error entry in
    `Profiler.report(..., include_layers=True)`.
13. **Benchmark scope.** No PyTorch baseline numbers were produced (PyTorch not
    installed). Timings are single-machine results without BLAS thread pinning
    and should not be read as universal performance guarantees.

## Known bugs

- None open within the tested scope; the full test suite passes (792 tests).
- Previously identified bugs in the new implementation were fixed as listed
  above. The files in `legacy/` (`neural_network.py` and `main.py`) were
  intentionally not modified, so their original limitations (global RNG,
  overwritten gradients, decoupled decay in `Adam`, missing validation, etc.)
  remain in those files;
  see [docs/architecture.md](docs/architecture.md#legacy-compatibility-and-fixes)
  for the full list and how NeuralPy addresses them.

## Remaining work / possible future improvements

- Larger end-to-end validation on real datasets (e.g. MNIST-like data or the
  Iris dataset via `legacy/main.py` when network access is available),
  including accuracy/loss curves beyond smoke tests.
- Optional autodiff or a higher-level autograd engine (currently explicit
  backwards only).
- Real integer quantization storage and kernels, plus sparse/pruned kernels, to
  realise the memory/speed benefits that are currently only estimated.
- Reduced-precision (fp16/bf16) compute paths and optional BLAS thread control
  for parallel benchmarks.
- Synchronised BatchNorm statistics / stochastic-layer RNG across
  data-parallel replicas, and buffer synchronisation for process-based expert
  parallelism.
- Additional architectures/layers (e.g. transposed convolution, sequence
  generation utilities); Python 3.9–3.14 CI is now implemented and locally
  verified.
- Larger benchmark matrix (bigger MoE models, longer training runs) and an
  actual PyTorch baseline run in an environment where PyTorch is installed.

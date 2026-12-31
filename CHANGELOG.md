# Changelog

All notable changes to NeuralPy are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
The current version is declared in [`pyproject.toml`](pyproject.toml) and exposed
as `neuralpy.__version__`.

## [Unreleased]

### Fixed

- The `GELU` chunked forward path now derives its accumulator dtypes from the
  installed NumPy promotion rules, matching the direct path on NumPy 1.24 as
  well as NumPy 2.x while preserving values and dtype behavior.
- Dense fast-path regression tests now use dtype-appropriate tolerances where
  `np.dot` and `@` can select different BLAS layouts for non-contiguous views.

## [2.0.0rc2] — 2026-12-31

Correctness release candidate on top of `2.0.0rc1`. It fixes a CUDA weight
corruption bug and makes `MLP`-family architectures use the same device-resident
executor as `Sequential`. Published to **TestPyPI** as
`neuralpy-framework==2.0.0rc2`; production PyPI publication is intentionally
disabled. The `[2.0.0rc1]`, `[1.0.2]`, `[1.0.1]` and `[1.0.0]` entries below
are retained as historical records.

### Fixed

- **CUDA optimizer read uninitialised VRAM.** `CudaBackend.optimizer_step_for_model`
  built a device executor from `model.layers` and ran the optimizer on its
  device weight buffers, but those buffers are only populated by the executor's
  `forward`. For a model whose `forward` did not use the executor (notably
  `MLP`), the optimizer read uninitialised device memory and wrote it back,
  corrupting `layers.0.W` and `layers.2.W` (observed max deviation ~6.0 from the
  NumPy reference after a single step). The executor now refreshes the device
  weights before the optimizer step whenever they are not known to be current,
  and the optimizer state is seeded from a restored checkpoint.
- **Optimizer state was not captured for CUDA checkpoints.** The device
  executor now keeps `optimizer.state` in sync lazily (on `state_dict()`) and
  restores it on `load_state_dict()`, so Adam moments and step counters survive
  checkpoint save/resume.

### Added

- `MLP`, `DeepMLP`, `WideMLP`, `FullyConnectedClassifier`,
  `FullyConnectedRegressor` and `ResidualMLP` now accept a keyword-only
  `device=None` / `execution_config=None` (backward compatible) and cast to
  float32 when a GPU backend is bound.
- `Architecture._model_executor()` mirrors `Sequential._model_executor()`, and
  `MLP.forward`/`backward` use the device-resident executor for 2-D inputs and
  supported layer stacks (Dense + ReLU/LeakyReLU/Sigmoid/Tanh/GELU/Softmax),
  falling back to per-layer dispatch otherwise. This makes `MLP` on CUDA
  ~3.5x faster than the native CPU backend on the
  `3072->1024->512->256->128` workload.
- `Module._invalidate_executor()` and `ExecutionBackend.invalidate_model_executor()`
  drop stale device executors after `astype` / `load_state_dict`.
- `tests/test_mlp_backends.py` (32 tests) and
  `benchmarks/bench_handwriting_backends.py`.

## [2.0.0rc1] — 2026-12-31

First NeuralPy 2.x release candidate. It adds a pluggable execution-backend
architecture with optional native CPU and CUDA engines while preserving every
existing public API, default NumPy behaviour and the `.npz` serialization /
checkpoint format. Published to **TestPyPI** as
`neuralpy-framework==2.0.0rc1`; production PyPI publication is intentionally
disabled. The `[1.0.2]`, `[1.0.1]` and `[1.0.0]` entries below are retained as
historical records.

### Added

- **Execution backends** (`neuralpy/backends/`): an `ExecutionBackend` protocol
  with `numpy` (reference), `cpu` (native C++), `cuda` (GPU), `hybrid`
  (layer-level CPU/GPU placement) and `auto` (capability-aware selection)
  devices, plus `ExecutionConfig`, device detection/resolution helpers and
  `use_backend`/`current_backend` contexts.
- **Native C++ CPU engine** (`native/cpp/`, `scripts/build_native.py`):
  templated **float32 and float64** dense/activation/loss/optimizer kernels with
  OpenBLAS `sgemm`/`dgemm` dispatch and OpenMP parallelism.
- **CUDA GPU engine** (`native/cuda/`, `scripts/build_cuda.py`): genuine GPU
  execution via cuBLAS and CUDA kernels, with a device-resident sequential
  executor that keeps parameters, activations and optimizer state on the GPU.
- **Hybrid execution** (`neuralpy/backends/hybrid_backend.py`): VRAM-budgeted
  layer-level placement with boundary-only host/device transfers.
- **Automatic selection** (`neuralpy/backends/auto.py`): chooses among NumPy,
  native CPU, CUDA and hybrid from real capabilities and the workload, with a
  human-readable explanation.
- **Memory management** (`neuralpy/backends/memory.py`): host/device memory
  introspection, reusable buffer pools, pressure detection and a clear
  `OutOfMemoryError`.
- `Module.astype`/`to_dtype` and `Parameter.astype` for end-to-end float32.
- New tests (`test_backends.py`, `test_cuda_backend.py`, `test_hybrid_backend.py`,
  `test_memory.py`), benchmarks (`bench_execution_backends.py`) and docs
  (`docs/backends.md`).

### Changed

- `device="cuda"`/`"hybrid"`/`"auto"` now resolve to real backends (previously
  `cuda`/`hybrid` raised `DeviceUnavailableError`).
- `device_capabilities()` reports real CUDA/hybrid availability.
- Optimizer steps route through `optimizer_step_for_model` so device-resident
  executors can keep optimizer state on the GPU.

### Notes

- The base install remains NumPy-only (`py3-none-any`); the native CPU and CUDA
  engines are opt-in and never required by `pip install`.
- CUDA/hybrid are float32-only; float64 tensors on a GPU backend fall back to
  the CPU/NumPy path with a warning.

## [1.0.2] — 2026-12-31

Performance-focused patch release on top of `1.0.1`. It preserves every public
API signature, default, return type, numerical contract and serialization /
checkpoint format. The release is published to **TestPyPI** as
`neuralpy-framework==1.0.2`; production PyPI publication is intentionally
disabled for this release via the `ENABLE_PRODUCTION_PYPI` workflow guard.
The `[1.0.1]` and `[1.0.0]` entries below are retained as historical records.

### Changed

- **Benchmark-driven hot-path optimizations.** Optimized CPU paths across
  Dense layers, activations, losses, optimizers, MoE routing/dispatch,
  parallel state synchronization and the trainer while keeping the NumPy CPU
  backend as the sole runtime dependency.
  - Dense forward/backward now use `np.dot` with safe in-place bias addition
    and a direct zero-gradient matmul-out path when dtypes match.
  - `Sigmoid`, `softmax`/`log_softmax`, `Tanh`, and `GELU` use stable
    in-place/elementwise formulations; `Tanh`/`GELU` backward paths are
    cache-blocked without changing results.
  - `MSE`, `MAE`, `Huber`, `BinaryCrossEntropy` and `CrossEntropy` use
    in-place and chunked/fused paths, including an integer-label fused
    cross-entropy path with non-finite fallback.
  - `SGD`, `RMSProp`, `Adam`, `AdamW` and base weight decay use cache-sized
    chunked updates, reducing transient allocations from 8–32 MB to ~1 MB on
    a `1024×1024` float64 parameter in the benchmark.
- **Streaming classification evaluation.** `evaluate_predictions` streams
  `Accuracy`/`BinaryAccuracy` batch statistics instead of concatenating all
  model outputs, avoiding multi-gigabyte prediction materialization for wide
  classification outputs. Custom/regression metrics retain the full-prediction
  fallback and all existing metric semantics and validation are preserved.
- **MoE and parallel cleanup.** Deterministic grouping avoids repeated full
  scans for integer expert assignments, router forward uses dot products, and
  parallel state synchronization avoids unnecessary copies.

### Added

- [`benchmarks/bench_optimization.py`](benchmarks/bench_optimization.py) and
  JSON artifacts under `benchmarks/results/` (`optimization_baseline.json`
  retained unchanged, plus staged and final measurements) for the required
  `3072 -> (1024, 512, 256, 128) -> 117797` workload, optimizer/dense
  microbenchmarks, memory, MoE, training and parallel timing.
- [`tests/test_optimization_regressions.py`](tests/test_optimization_regressions.py)
  with 45 tests comparing fast/chunked paths against reference formulations and
  covering streaming evaluation, loss/activation/Dense equivalence, optimizer
  trajectories (including AMSGrad first-step state), and MoE grouping ordering.
- Expanded performance documentation in [`docs/benchmarks.md`](docs/benchmarks.md)
  and release/version metadata for `1.0.2`.

### Performance summary (documented benchmark environment)

- Required workload step time improved **1.76×–2.57×** across batch sizes
  16/32/64/128; throughput increased from `51.6/96.6/146.4/215.4` to
  `115.5/228.8/258.3/554.3` samples/s.
- Workload loss time improved **4.3×–5.0×**; optimizer step improved
  **2.45×–2.5×**; first-step peak memory dropped **40%–52%** and steady peak
  memory **66%–92%**.
- Optimizer microbenchmarks improved **1.25×–2.19×**; wide-output Dense
  `128→117797` improved **2.32×** forward and **2.00×** forward+backward.
- Numerical equivalence checks and the full test suite (**875 passed**)
  confirmed preserved behavior and serialization compatibility.

### Documentation and release

- Updated current-version references, TestPyPI install commands, compatibility,
  testing, packaging, release and benchmark documentation for `1.0.2`.
- Added an explicit opt-in guard (`ENABLE_PRODUCTION_PYPI == 'true'`) on the
  `publish-pypi` job so this release cannot publish to production PyPI.

## [1.0.1] — 2026-12-29

Patch release containing the final remediation pass after the historical
`v1.0.0` tag. It is tagged `v1.0.1` and published as
`neuralpy-framework==1.0.1` on TestPyPI; production PyPI publication has not
been completed. The `[1.0.0]` entry below is retained as the historical release
record; no existing 1.0.0 artifact or tag was modified.

### Fixed

- **F-01 — softmax/log-softmax non-finite and extreme-value consistency.**
  Rows containing `NaN` or `+inf` now propagate `NaN` across the whole row in
  both helpers and the `Softmax` layer, while all-`-inf` rows keep the
  zero/`-inf` convention. Extremely wide finite rows (for example `float32`
  `[[3e38, -3e38, 0]]` or the `float64` equivalent) no longer emit an overflow
  `RuntimeWarning`; shifted values saturate to `-inf` (probability `0`).
  Floating-point output dtypes are documented accurately: the
  `softmax`/`log_softmax` helpers preserve floating input dtype, while
  parameterised layers promote to `float64`.
- **F-02 — `BinaryAccuracy` threshold validation.** `threshold` must be a
  finite real number in `[0, 1]`; booleans/strings and out-of-range or
  non-finite values raise `TypeError`/`ValueError` consistently.
- **F-03 — `ModuleList` index validation.** Non-integer indices raise
  `TypeError` and out-of-range positive/negative integers raise `IndexError`
  instead of leaking key/type errors from the internal mapping.
- **F-04 — deterministic end-of-training restoration precedence.** `on_train_end`
  callbacks run in registration order. If any callback changes model weights
  or buffers during `on_train_end` (including custom restoration or mutation),
  the state left by callbacks wins and the Trainer skips its own
  `restore_best_weights` restore. The last callback that writes weights wins;
  an `EarlyStopping` owner with captured best weights still takes precedence,
  preserving its `min_delta`-aware best. The contract is unchanged for no
  validation/no best state, explicit callback opt-out, and exceptions.

### Changed

- **F-05–F-08 contract documentation and lock-in tests.** Clarified and
  re-verified the existing contracts for scheduler `load_state_dict` (deferred
  `optimizer.lr` push until the next `step()`), empty-batch handling across
  layers/losses/training, live `state_dict()` views (copy for snapshots), and
  `from_config()` structural round-tripping with fresh parameter
  initialization.

### Added

- [`tests/test_final_remediation.py`](tests/test_final_remediation.py) with
  matrices for F-01 numerical/dtype/NaN-Inf behavior, F-04 callback and
  early-stopping restoration precedence, and F-05–F-08 retained contracts.
- Clarified restoration precedence, numerical-stability and dtype behavior in
  `README.md`, `USAGE_GUIDE.md`, `docs/TRAINING_GUIDE.md`,
  `docs/NUMERICAL_STABILITY.md`, `docs/ACTIVATIONS.md` and
  `docs/KNOWN_LIMITATIONS.md`.
- Extended CI with an explicit Python 3.9–3.14 / minimum-and-latest NumPy
  compatibility matrix, representative training/inference, serialization,
  checkpoint, numerical edge-case and public-API smoke checks, and functional
  clean-wheel/clean-sdist smoke checks.

## [1.0.0] — unreleased

The first release of NeuralPy, a lightweight, modular neural-network framework
built on NumPy alone. NumPy is the only runtime dependency; there is no
automatic-differentiation engine, no mixed precision, quantization is simulated,
and pruning is mask-based. See the [README](README.md) for the feature overview,
[Known limitations](README.md#known-limitations) for the deliberate boundaries,
and the [FAQ](docs/FAQ.md) for common questions.

This entry records the defects found by the read-only audit in
[`audit/BUG_AUDIT_REPORT.md`](audit/BUG_AUDIT_REPORT.md) and fixed during the
remediation session, together with the regression tests that lock the fixes in.

### Changed

- **PyPI release preparation for `neuralpy-framework` (import `neuralpy`).**
  - The distribution name is `neuralpy-framework` because `neuralpy` is already
    occupied on PyPI by an unrelated project; the Python import package remains
    `neuralpy`.
  - CI runs the test suite and examples on Python 3.9–3.14, pinning Python 3.9
    to `ubuntu-22.04` and keeping 3.10–3.14 on `ubuntu-latest`.
  - Packaging metadata adds `twine` to the `build` extra and `tomli` for
    Python < 3.11 in the `dev` extra; the sdist is minimal (package sources,
    README, LICENSE, pyproject, `py.typed`) and excludes development-only files.
  - Added `.github/workflows/release.yml` using PyPI Trusted Publishing (OIDC),
    a separate build job, TestPyPI and production publisher jobs, protected
    `pypi` environment approval, tag/semver validation, artifact transfer, and
    PEP 740 attestations. No API tokens are used.

- **Project renamed from NumPyForge to NeuralPy.**
  - Import package renamed from `numpyforge` to `neuralpy`; the PyPI
    distribution name is `neuralpy-framework` (the plain `neuralpy` name is
    occupied). All public imports, examples, docs and tooling now use
    `neuralpy`.
  - Public API surface (249 exports), signatures, numerical behaviour and
    features are preserved.
  - New model archives store metadata `"format": "neuralpy"`; older archives
    using `"format": "numpyforge"` still load.
  - New training checkpoints store `"format": "neuralpy.checkpoint"`;
    `load_training_checkpoint` still accepts `"numpyforge.checkpoint"`.
  - Logging root name and thread-name prefix renamed from `numpyforge` to
    `neuralpy`.
  - Copyright holder updated to NeuralPy Contributors in `LICENSE` (MIT terms
    unchanged).

### Fixed

- **BUG-001 — `Expert`/`MoELayer` dropout is now seeded.** `Expert` accepts an
  optional `rng=` and passes its seeded generator to the `Dropout` layer, so two
  experts built with the same `seed` and `dropout > 0` produce identical output
  in training mode and no longer consume the process-global RNG.
- **BUG-002 — `Expert` gives each hidden layer its own activation.** A `Layer`
  activation instance is deep-copied per hidden layer, so stateful activations
  (`ReLU`, `LeakyReLU`, `Sigmoid`, …) no longer alias one object and corrupt the
  backward pass. String activation specs are unchanged.
- **BUG-003 — `ResidualMLPBlock` serialises `norm=None` correctly.**
  `get_config()` now emits `None` (instead of the type name `"NoneType"`), so
  `save_model`/`load_model` and `from_config` round-trip an un-normalised block.
- **BUG-004 — `History` lists are NaN-padded and aligned.** Every per-epoch list
  now has the same length as `history.epoch`; epochs skipped by
  `validation_freq > 1` are padded with `NaN`. `EarlyStopping`,
  `ModelCheckpoint` and `BestModelCheckpoint` skip non-validation (non-finite)
  epochs and no longer crash before the first validation result.
- **BUG-005 — `softmax`/`log_softmax` handle all-`-inf` rows.** A fully masked
  row now yields all-zero probabilities (and `-inf` log-probabilities) instead of
  `NaN`, and emits no `RuntimeWarning`.
- **BUG-006 — `Model.evaluate` loss includes regularization.** The returned
  `loss` is now `data_loss + aux_loss + reg_loss`, matching the documented
  behaviour and the training objective; evaluation stays side-effect free
  (`add_grads=False`).
- **BUG-007 — `grad_check_*` detect non-smooth points.** Finite-difference
  checks now report a `non_smooth` count for perturbations that cross a ReLU
  kink and exclude them from `failures`, so a correct ReLU network passes while
  a genuinely wrong gradient still fails.
- **BUG-008 — `Model.summary` no longer double-counts shared parameters.** Row
  counts are de-duplicated against previously seen parameters, so the rows sum
  to the reported `Total params` for models with shared modules.
- **BUG-009 — `estimate_training_memory` respects `Optimizer.state_slots`.** The
  `optimizer_slots` argument defaults to `None` and is resolved from
  `model.optimizer.state_slots` (plain `SGD` reports `0` optimizer bytes, Adam
  reports `2`, AdamW/AMSGrad `3`, RMSProp `1`–`3`), falling back to `2` when
  unknown.

### Added

- Regression coverage for every fix above in
  [`tests/test_remediation_regressions.py`](tests/test_remediation_regressions.py)
  and integration coverage in
  [`tests/test_integration_remediation.py`](tests/test_integration_remediation.py).

### Documentation

- Added release and project documentation: this changelog, a
  [roadmap](ROADMAP.md), a [code of conduct](CODE_OF_CONDUCT.md), a
  [release guide](docs/RELEASE_GUIDE.md),
  [packaging and distribution notes](docs/PACKAGING_AND_DISTRIBUTION.md), a
  [migration guide](docs/MIGRATION_GUIDE.md) and an [FAQ](docs/FAQ.md).

### Notes

- The original single-file implementation under [`legacy/`](legacy/) was **not**
  modified; it is kept for reference and compatibility testing. See the
  [migration guide](docs/MIGRATION_GUIDE.md) for moving off it.
- The [LICENSE](LICENSE) is MIT and is unchanged; copyright is held by the
  NeuralPy Contributors as stated in that file.

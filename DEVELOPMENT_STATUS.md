# NumPyForge Development Status

**Status:** Phase 13 complete — all planned features implemented, tested,
benchmarked, documented and packaged.
**Version:** 1.0.0
**Last verified:** 2026-12-28
**Environment used:** Python 3.14.4 (`.venv`), NumPy 2.5.5, pytest 9.2.0,
Linux x86_64 (16 logical CPUs, OpenBLAS), setuptools 84.2.1, build 1.6.1.
(The package declares Python >= 3.9 compatibility and syntax-checks under 3.9,
but only Python 3.14.4 was executed in this environment.)

## Completed work

### Phase 1 — Core engine (`numpyforge/core/`)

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

### Phase 2 — Layers (`numpyforge/layers/`)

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

### Phase 4 — Architectures (`numpyforge/architectures/`)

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

### Phase 5 — Mixture-of-Experts engine (`numpyforge/moe/`)

Router, Expert, custom expert factories, top-k/top-1/top-2/soft routing, sparse
and dense dispatch (forward/backward), Switch-style load-balancing auxiliary
loss, routing metrics (expert load, utilisation, load imbalance, NMI,
specialisation, routing statistics, visualisation data), `MoELayer` with
cached backward, routing stats accessors and validation.

### Phase 6 — Parallel backends (`numpyforge/parallel/`)

Sequential, thread and spawn-context multiprocessing backends with order
preservation; `make_backend`/`default_num_workers`; `DataParallelRunner`
(sharding, gradient accumulation, train_step, fit, validation, model
validation, closed-pool errors); `InferenceParallel` (weight sync before each
call, batch sharding, order preservation); `ExpertParallelExecutor` for sparse
top-k MoE; module-level spawn-safe worker functions.

### Phase 7 — Training system (`numpyforge/training/`)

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

### Phase 9 — Data loading (`numpyforge/data/`)

`Dataset`/`ArrayDataset` (with stratified split)/`Subset`/`CSVDataset`/
`load_csv`, `DataLoader`, `StandardScaler`, `MinMaxScaler`, `LabelEncoder`,
`OneHotEncoder`, `Normalizer`, `compute_class_weights`, `train_test_split`,
augmentations (`random_horizontal_flip`, `random_translate`, `gaussian_noise`,
`mixup`, `augment_batch`).

### Phase 10 — Validation/utilities (`numpyforge/utils/`)

Input validators, seeded RNG helpers, logging helpers, pruning and quantization
utilities (also re-exported at top level).

### Phase 11 — Documentation, examples, packaging

- `README.md`, `LICENSE` (MIT), `docs/architecture.md`,
  `docs/api_reference.md`, `docs/guides.md`, `docs/benchmarks.md`, this file.
- 8 runnable examples in `examples/` (all executed successfully):
  `iris_legacy.py`, `regression_mlp.py`, `classification_mlp.py`,
  `cnn_demo.py`, `autoencoder_vae.py`, `moe_demo.py`,
  `parallel_training.py`, `pruning_quantization_profiling.py`.
- `pyproject.toml` (setuptools, name `numpyforge`, version `1.0.0`, NumPy as
  only runtime dependency, `py.typed` package data, pytest config).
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
- `numpyforge/__init__.py`: top-level exports expanded from 208 to 249 so that
  every public sub-package export is also importable from `numpyforge`.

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

## Packaging verification

Commands run successfully in `.venv`:

```bash
.venv/bin/python -m build
# -> dist/numpyforge-1.0.0-py3-none-any.whl (~188 KB, 84 files)
# -> dist/numpyforge-1.0.0.tar.gz (~354 KB, 145 entries)
```

- Wheel contains 84 files including `numpyforge/py.typed`, the MIT license in
  dist-info and the updated README metadata; no `tests/` in the wheel.
- `MANIFEST.in` makes the sdist self-contained for contributors: in addition
  to the package it ships `tests/`, `docs/`, `examples/`, `benchmarks/`,
  legacy compatibility files (`legacy/neural_network.py`, `legacy/main.py`,
  `legacy/iris_model.npz`, `legacy/iris_preprocessing.npz`), `README.md`,
  `LICENSE` and `DEVELOPMENT_STATUS.md`.
- Wheel installed into a brand-new clean virtual environment
  (`/tmp/opencode/legacy-audit/venv-wheel`, NumPy and pytest pulled from PyPI)
  and tested from outside the repository: `numpyforge` resolved to the venv
  `site-packages`, version `1.0.0`; required import paths, MLP and SparseMoE
  training, and evaluation all worked. The wheel contains no `legacy/`,
  `tests/`, or `docs/` directories.
- The unpacked sdist was tested in that clean environment: all **487 tests
  passed** from the extracted `numpyforge-1.0.0/` tree with the local package
  imported. The legacy compatibility tests (`TestLegacyArtefacts`,
  `test_legacy_iris_checkpoint_loads`, `test_legacy_batchnorm_buffer_mapping`
  and `test_inference_parallel_on_pretrained_legacy_iris_model`) passed there
  as well, and `examples/iris_legacy.py` reported
  `Max |numpyforge - legacy| logits: 0.000e+00`.
- The `.venv` keeps **NumPyForge installed in editable mode** (resolves to the
  repository source from `/tmp`). Generated `build/`, `dist/` and
  `numpyforge.egg-info/` are not kept in the working tree; they are ignored by
  `.gitignore` and recreated by `python -m build`.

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
- `dist/numpyforge-1.0.0-*.{whl,tar.gz}` — old pre-cleanup build outputs;
  rebuilt and verified after cleanup, then removed from the working tree.
- Generated `build/`, `numpyforge.egg-info/`, `.pytest_cache/` and every
  `__pycache__/` directory (including the root
  `__pycache__/neural_network.cpython-314.pyc`).

Retained (dependencies audited before deciding):

- `legacy/neural_network.py`, `legacy/main.py`, `legacy/iris_model.npz`,
  `legacy/iris_preprocessing.npz` — required by `tests/test_packaging.py`,
  `tests/test_core.py`, `tests/test_parallel.py`, `examples/iris_legacy.py`
  and the documented backward-compatibility contract (legacy checkpoint
  loading with exact logit parity); also included in the sdist so those tests
  pass there. They were originally at the repository root and were moved
  unchanged into `legacy/` by a follow-up refactor.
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
installed wheel, while `MANIFEST.in` includes it in the sdist so legacy tests
run from the extracted source distribution. References were updated in
`examples/iris_legacy.py`, `tests/test_packaging.py`, `tests/test_core.py`,
`tests/test_parallel.py`, `MANIFEST.in`, `README.md`, `docs/architecture.md`,
`docs/guides.md`, two docstring/comment references in `numpyforge/core/`, and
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
   installed wheel (they are included in the sdist for tests). Legacy scripts
   such as `legacy/main.py` therefore require a repository checkout or
   extracted sdist. `numpyforge.load_model` rejects metadata-less legacy
   archives; construct the matching `NeuralNetwork` and call `.load()` (or
   `load_model_weights`). The untouched `legacy/main.py` still requires the
   HuggingFace `datasets` package and network access for the Iris dataset, and
   writes its checkpoints to the current working directory;
   `legacy/iris_preprocessing.npz` only stores `mean`, `std`, `class_names`.
10. **No GPU support, no real sparse kernels, no ONNX/TorchScript export.**
    `model.export` means saving a metadata + weights archive without optimizer
    state. Everything runs on CPU with NumPy/BLAS.
11. **Python support.** Classifiers declare 3.9–3.14 and the source parses with
    Python 3.9 grammar, but only Python 3.14.4 was executed here.
12. **Per-layer profiling** requires a top-level `layers` `ModuleList`
    (Sequential, MLP, CNN classifiers). Other models return an error entry in
    `Profiler.report(..., include_layers=True)`.
13. **Benchmark scope.** No PyTorch baseline numbers were produced (PyTorch not
    installed). Timings are single-machine results without BLAS thread pinning
    and should not be read as universal performance guarantees.

## Known bugs

- None open within the tested scope; the full test suite passes (487 tests).
- Previously identified bugs in the new implementation were fixed as listed
  above. The files in `legacy/` (`neural_network.py` and `main.py`) were
  intentionally not modified, so their original limitations (global RNG,
  overwritten gradients, decoupled decay in `Adam`, missing validation, etc.)
  remain in those files;
  see [docs/architecture.md](docs/architecture.md#legacy-compatibility-and-fixes)
  for the full list and how NumPyForge addresses them.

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
  generation utilities) and wider Python-version CI (only 3.14 executed here).
- Larger benchmark matrix (bigger MoE models, longer training runs) and an
  actual PyTorch baseline run in an environment where PyTorch is installed.

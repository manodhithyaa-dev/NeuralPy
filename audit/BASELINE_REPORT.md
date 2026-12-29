# NumPyForge Audit — Baseline Report

Date: 2026-12-29
Repository HEAD: `0b6085f` (`Document comprehensive NumPyForge usage guide`)
Auditor environment: Linux x86_64, `.venv` Python 3.14.4, NumPy 2.5.5,
pytest 9.2.0. No system Python is installed; all commands use `.venv/bin/python`.

## 1. Scope and method

This is an independent software-quality audit of the entire repository:
core engine, layers, architectures, MoE, losses/optimizers/training, data,
parallel execution, pruning/quantization/profiling, serialization,
packaging, legacy compatibility and adversarial edge cases.

Source under `numpyforge/` is treated as authoritative over documentation.
Every defect is reproduced with an independent failing test before the
underlying implementation is changed. Existing tests are not weakened or
deleted.

## 2. Repository inventory (baseline)

| Area | Files | Notes |
| --- | ---: | --- |
| `numpyforge/` Python files | 78 | 13,512 lines including `py.typed`-related init files |
| `tests/` Python files | 12 | 7,848+ lines (including `conftest.py`) |
| Examples | 8 | `examples/*.py` |
| Benchmarks | `benchmarks/` | scripts + recorded JSON results |
| Legacy compatibility | `legacy/` | `neural_network.py`, `main.py`, fixtures (`iris_model.npz`, `iris_preprocessing.npz`) |

Top-level public exports (`numpyforge.__all__`): 249 names covering all
subsystems. Public API inventory is expanded in `AUDIT` reports as
verification proceeds.

### Package metadata (`pyproject.toml`)

- Distribution: `numpyforge` version `1.0.0`, license MIT, `requires-python = ">=3.9"`.
- Runtime dependency: `numpy>=1.24` only.
- Optional extras: `dev` (`pytest>=7.0`), `build` (`build>=1.0`, `wheel`,
  `setuptools>=77.0`).
- Build backend: `setuptools>=77.0`, packages matched `numpyforge*`.
- Test configuration: `testpaths = ["tests"]`, `addopts = "-ra"`,
  `filterwarnings = ["error::DeprecationWarning"]`.
- Only Python 3.14.4 and NumPy 2.5.5 are executed in this environment; the
  `>=3.9` claim is only syntax-checkable here and is reported as unverified
  for runtime behavior on older interpreters.

### Static-analysis tool availability

`ruff`, `mypy`, `pyright`, `bandit`, `pip-audit` are not installed and no
network package installation is used. Static checks therefore use
`compileall`, AST/import inspection, and targeted manual review, combined
with independent tests.

## 3. Baseline verification results

Commands run before any audit modification:

- `.venv/bin/python -m compileall -q numpyforge` — passed.
- `.venv/bin/python -m pytest -q` — **487 passed in 4.55s**.
- All 8 example scripts — pass (verified with documented reference values
  in prior baseline).
- Benchmark scripts/results present under `benchmarks/`.

## 4. Source-derived API inventory (by subsystem)

- **Core** (`numpyforge/core/`): `Parameter`; `Module`/`Layer`/`ModuleList`
  (registration, named traversal, buffers, train/eval, RNG seeding,
  `state_dict`/`load_state_dict`, config, summary, legacy `params`/`grads`);
  `Model` (`compile`, `predict`, `evaluate`, `fit`, `summary`,
  `regularization_loss`, `loss_and_gradients`, `train_step`, save/load/export,
  `prune`, `get_config`/`from_config`); `Sequential`, `NeuralNetwork`;
  `operations`: `sigmoid`, `softmax`, `log_softmax`, `one_hot`, `im2col`,
  `col2im`, `conv2d_forward/backward`, `conv_output_size`; `initialization`
  (aliases, `compute_fans`, `resolve_init_name`, xavier/he/lecun/orthogonal/
  zeros/ones/constant/normal/uniform); `gradients` (`numerical_gradient`,
  `grad_check_layer`, `grad_check_model`, `format_grad_check`);
  `serialization` (`save_model`, `load_model`, `load_model_weights`,
  `layer_to_config`, `layer_from_config`, `layers_from_config`).
- **Layers**: activations (`ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `Softmax`,
  `GELU`, `Identity`, `get_activation`), `Dropout`, `Dense`, `BatchNorm`,
  `LayerNorm`, `Flatten`, `Conv2D`, `MaxPool2D`, `AvgPool2D`,
  `GlobalAveragePooling2D`, `Embedding`, `MultiHeadAttention`,
  `TransformerBlock`, `Residual`, `ResidualMLPBlock`, `resolve_norm`.
- **Losses**: `MSE`, `MAE`, `Huber`, `CrossEntropy`, `BinaryCrossEntropy`,
  `L1Regularizer`, `L2Regularizer`, `WeightDecay`, registry
  (`register_loss`, `list_losses`, `get_loss`, `resolve_loss`).
- **Optimizers**: `SGD`, `RMSProp`, `Adam`, `AdamW`, registry, gradient
  clip helpers `compute_grad_norm`, `clip_grad_norm_`, `clip_grad_value_`.
- **Architectures**: MLP family, CNN family, autoencoder/VAE family, MoE
  family, registry (`register_architecture`, `get_architecture`,
  `list_architectures`, `create_architecture`).
- **MoE engine**: `Router`, `Expert`, `build_expert_factory`, `MoELayer`,
  sparse/dense dispatch, balancing/assignment/routing utilities, routing
  metrics/statistics.
- **Parallel**: backends (`SequentialBackend`, `ThreadBackend`,
  `MultiprocessingBackend`, `make_backend`, `default_num_workers`),
  `DataParallelRunner`, `InferenceParallel`, `ExpertParallelExecutor`,
  `shard_indices`, spawn-safe worker functions.
- **Training**: `Trainer`, `History`, callbacks (`Callback`, `LambdaCallback`,
  `ModelCheckpoint`, `CSVLogger`, `BatchProgressCallback`,
  `CheckpointManager`, `BestModelCheckpoint`), checkpoint helpers, early
  stopping, schedulers (`LRScheduler`, `StepLR`, `ExponentialLR`,
  `CosineAnnealingLR`, `ReduceLROnPlateau`, `WarmupLR`), metrics and
  evaluation helpers.
- **Data**: `Dataset`, `ArrayDataset`, `Subset`, `CSVDataset`, `load_csv`,
  `DataLoader`, scalers/encoders (`StandardScaler`, `MinMaxScaler`,
  `LabelEncoder`, `OneHotEncoder`, `Normalizer`), `compute_class_weights`,
  `train_test_split`, augmentations (`random_horizontal_flip`,
  `random_translate`, `gaussian_noise`, `mixup`, `augment_batch`).
- **Profiling**: `Profiler`, `LayerProfile`, `format_layer_profiles`,
  benchmarks/timing helpers, `MemoryTracker`, memory estimators.
- **Utils**: random seeding/RNG, logging, validation helpers, pruning,
  quantization.

## 5. Known documented limitations (to verify, not assume)

- No autograd and no mixed precision.
- Quantization is weight-only fake quantization (storage/kernels remain
  float); pruning stores dense arrays with boolean masks.
- MoE sparse execution saves compute but not storage.
- No GPU, ONNX or pickle-based model formats.
- `DataParallelRunner` caveats for BatchNorm/dropout/VAE/MoE auxiliary terms
  and process backends; `ExpertParallelExecutor` sparse-top-k/process
  constraints.
- Legacy `.npz` checkpoints (`legacy/iris_model.npz`) lack metadata, so
  `load_model` requires metadata and legacy loading is via
  `NeuralNetwork(...).load(...)` / `load_model_weights`.

## 6. Candidate defects identified by source inspection (to reproduce first)

1. `CrossEntropy.__call__`: soft 2-D ndarray targets misclassified as integer
   labels when `class_weights` is set; also integer-label weighted path indexes
   `class_weights[labels]` before masking `ignore_index`, so out-of-range
   ignore labels (e.g. `-100`, `num_classes`) can raise/incorrectly index.
2. `Optimizer._iter_named`: shared parameters are yielded under multiple names
   (via `named_parameters()` without `id` dedupe), causing duplicate updates
   and duplicate optimizer state keys in one `step()`; same duplicate-name
   pattern affects gradient snapshots/accumulation.
3. `Model.summary()` (and `Profiler.profile_layers` per-layer `params`):
   per-row counts only include direct `module._parameters`, reporting `0`
   for nested/child modules (MoE, transformer blocks, residual blocks, etc.).
4. `MultiHeadAttention`: fully masked query rows use `-1e30` scores whose
   softmax yields uniform weights instead of zero output/weights.
5. `load_model_weights`: loads weights/masks before validating optimizer-class
   compatibility, so a failed load partially mutates the model.
6. `AvgPool2D.backward` lacks gradient shape validation and always accumulates
   in float64; `GlobalAveragePooling2D.backward` lacks forward-shape
   initialization/shape validation.
7. `compute_grad_norm` / `clip_grad_norm_`: `norm_type` is not validated
   (0, negative, NaN produce division errors or invalid results).
8. `DataParallelRunner` and worker gradient maps duplicate shared parameters.

Additional areas queued for independent verification: trainer/checkpoint/
resume/scheduler/early-stopping/callback semantics; data leakage/splits/
augmentation/DataLoader determinism; numerical loss gradients; optimizer
state/config round-trips; MoE routing/aux gradients/parallel; serialization
corruption/atomic failure; pruning/quantization masks; legacy API; packaging
wheel/sdist; adversarial edge cases.

## 7. Audit plan / phase status

Baseline complete. Next: implement failing regression tests for candidates
1–8, fix root causes, then run subsystem-by-subsystem independent verification
and produce `BUG_TRACKER.md`, `FINAL_AUDIT_REPORT.md`,
`TEST_COVERAGE_REPORT.md`, `PERFORMANCE_COMPARISON.md`,
`API_COMPATIBILITY_REPORT.md`, and `UNRESOLVED_ISSUES.md`, tracking progress
in `PROGRESS.md`.

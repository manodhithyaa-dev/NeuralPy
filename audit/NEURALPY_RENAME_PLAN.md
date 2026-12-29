# NumPyForge → NeuralPy Rename Plan

Date: 2026-12-29
Repository: `/home/manodhithyaa/Downloads/neural_networks`
Remote: `git@github.com:manodhithyaa-dev/NeuralPy.git` (branch `main`)
Baseline commit at audit start: `1795753` (working tree contained only the
untracked `audit/GITHUB_INITIALIZATION_REPORT.md` from the previous task).

This plan was written **before** any source, test, packaging or documentation
change. The implementation is untouched at this point.

---

## 1. Pre-rename repository audit

### Current project identity

| Item | Current value |
| --- | --- |
| Project / distribution name | `NumPyForge` / `numpyforge` |
| Python import package | `numpyforge` (`numpyforge/`, 78 `.py` files) |
| Version | `1.0.0` (single source: `pyproject.toml` + `numpyforge.__version__`) |
| Build backend | `setuptools>=77.0` (`setuptools.build_meta`) |
| Package discovery | `[tool.setuptools.packages.find] include = ["numpyforge*"]` |
| Package data | `numpyforge = ["py.typed"]` |
| Runtime dependency | `numpy>=1.24` only |
| Optional extras | `dev = pytest>=7.0`; `build = build, wheel, setuptools` |
| License | MIT (`LICENSE`), `Copyright (c) 2026 NumPyForge Contributors` |
| Test runner | pytest, `testpaths = ["tests"]`, `DeprecationWarning` as error |
| CI | `.github/workflows/ci.yml`: Python 3.9–3.14 test matrix + build/install job |
| Source distribution | `MANIFEST.in` includes LICENSE, README, docs, examples, tests, benchmarks, legacy |

### Naming-variant scan

Scan excluded `.git/`, `.venv/`, caches, `__pycache__/`, `.pytest_cache/` and
`numpyforge.egg-info/`.

| Variant | Occurrences | Notes |
| --- | ---: | --- |
| `numpyforge` | 795 | package imports, paths, logger names, metadata format, docs, tests |
| `NumPyForge` | 150 | prose, doc titles, license, examples, benchmark headers |
| `NumpyForge` | 0 | none |
| `NUMPYFORGE` | 0 | none |

Total: **945 occurrences across 119 files** (119 includes the untracked
`audit/GITHUB_INITIALIZATION_REPORT.md`).

Breakdown by area:

| Area | Files | `NumPyForge` | `numpyforge` |
| --- | ---: | ---: | ---: |
| Python package (`numpyforge/`) | 24 | 9 | 32 |
| Tests (`tests/`) | 15 | 1 | 114 |
| Examples (`examples/`) | 8 | 3 | 17 |
| Benchmarks (`benchmarks/`) | 5 | 4 | 12 |
| `docs/` Markdown | 39 | 58 | 209 |
| Root Markdown docs (12) | 12 | 56 | 233 |
| `audit/` Markdown (12 tracked + 1 untracked) | 13 | 17 | 172 |
| Configuration (`pyproject.toml`, `LICENSE`, CI) | 3 | 2 | 6 |

### Repository structure

- `numpyforge/`: package with 12 subpackages: `architectures`, `core`, `data`,
  `layers`, `losses`, `moe`, `optimizers`, `parallel`, `profiling`, `training`,
  `utils` + top-level `__init__.py`, `py.typed`.
- `tests/`: 15 files, 787 tests collected at baseline.
- `examples/`: 8 executable example scripts.
- `benchmarks/`: 5 Python scripts + `results/all_benchmarks.json`.
- `legacy/`: original standalone neural-network implementation, legacy Iris
  weights/preprocessing fixtures, legacy `main.py`.
- `docs/`: 39 Markdown documents.
- Root docs: `README.md`, `USAGE_GUIDE.md`, `GETTING_STARTED.md`,
  `API_REFERENCE.md`, `ARCHITECTURE.md`, `FEATURES.md`, `CONTRIBUTING.md`,
  `DEVELOPMENT_SETUP.md`, `DEVELOPMENT_STATUS.md`, `SECURITY.md`,
  `CHANGELOG.md`, `ROADMAP.md`, `CODE_OF_CONDUCT.md`, `LICENSE`, `MANIFEST.in`,
  `pyproject.toml`, `.gitignore`, `.github/workflows/ci.yml`.
- `audit/`: historical audit, remediation and release records + `evidence/`.

### Existing public API and feature inventory (source-verified)

Top-level package exports **249 names** (`__all__`, all importable), including:

- **Core**: `Module`, `Layer`, `ModuleList`, `Model`, `Sequential`,
  `NeuralNetwork`, `Parameter`; forward/backward, `state_dict`/`load_state_dict`,
  `summary`/`count_params`, `get_config`/`from_config`; `save_model`,
  `load_model`, `load_model_weights`, `layer_to_config`/`layer_from_config`;
  gradient checking `numerical_gradient`, `grad_check_layer`,
  `grad_check_model`, `format_grad_check`; initialization functions.
- **Layers**: `Dense`, activations (`ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`,
  `Softmax`, `GELU`, `Identity`, `get_activation`), `Dropout`, `BatchNorm`,
  `LayerNorm`, `Flatten`, `Conv2D`, `MaxPool2D`, `AvgPool2D`,
  `GlobalAveragePooling2D`, `Embedding`, `MultiHeadAttention`,
  `TransformerBlock`, `Residual`, `ResidualMLPBlock`, `resolve_norm`.
- **Architectures**: `MLP`, `DeepMLP`, `WideMLP`, `ResidualMLP`,
  `FullyConnectedClassifier`, `FullyConnectedRegressor`, `BasicCNN`, `DeepCNN`,
  `ResNetCNN`, `CNNClassifier`, `ResidualConvBlock`, `Autoencoder`,
  `DenoisingAutoencoder`, `VariationalAutoencoder`, MoE architectures
  (`DenseMoE`, `SparseMoE`, `Top1MoE`, `Top2MoE`, `ResidualMoE`,
  `HierarchicalMoE`, `CNNMoE`), registry helpers.
- **Losses**: `MSE`, `MAE`, `Huber`, `CrossEntropy`, `BinaryCrossEntropy`,
  `L1Regularizer`, `L2Regularizer`, `WeightDecay`, `Loss`, `get_loss`,
  `list_losses`, `register_loss`, `resolve_loss`, `l1_penalty`, `l2_penalty`.
- **Optimizers**: `SGD`, `RMSProp`, `Adam`, `AdamW`, `Optimizer`, gradient
  clipping helpers, registry helpers, `state_slots` memory accounting.
- **Training**: `Trainer`, `History`, callbacks (`LambdaCallback`,
  `ModelCheckpoint`, `BestModelCheckpoint`, `CSVLogger`,
  `BatchProgressCallback`, `CheckpointManager`), `EarlyStopping`, schedulers
  (`StepLR`, `ExponentialLR`, `CosineAnnealingLR`, `ReduceLROnPlateau`,
  `WarmupLR`), metrics, checkpoint save/load helpers.
- **MoE**: `Router`, `Expert`, `MoELayer`, dispatch/routing functions,
  load-balancing loss/gradient, load/utilization/specialization metrics,
  deterministic seeding/dropout support.
- **Data**: `Dataset`, `ArrayDataset`, `Subset`, `CSVDataset`, `load_csv`,
  `DataLoader`, scalers/encoders, `compute_class_weights`, `train_test_split`,
  augmentation (`random_horizontal_flip`, `random_translate`, `gaussian_noise`,
  `mixup`, `augment_batch`).
- **Parallel**: `Backend`, `SequentialBackend`, `ThreadBackend`,
  `MultiprocessingBackend`, `make_backend`, `default_num_workers`,
  `DataParallelRunner`, `InferenceParallel`, `ExpertParallelExecutor`,
  `shard_indices`.
- **Profiling**: `TimingResult`, timing/benchmark helpers, memory helpers
  (`parameter_memory`, `buffer_memory`, `gradient_memory`,
  `optimizer_state_memory`, `estimate_training_memory`, `MemoryTracker`),
  `Profiler`, `LayerProfile`, `format_layer_profiles`.
- **Utils**: RNG helpers (`get_global_rng`, `get_rng`, `set_seed`), logging
  helpers, parameter masks/pruning (`compute_mask`, `set_parameter_mask`,
  `clear_parameter_mask`, `prune_parameter`, `apply_pruning`, `prune_model`,
  `pruning_statistics`), fake quantization (`quantize_tensor`, `dequantize`,
  `fake_quantize_parameter`, `quantize_model`, `estimate_quantized_size`),
  validation helpers (`check_*`).

No RNN/GRU/LSTM layers or real quantized storage exist in the source; the
rebranding does not add or claim them.

---

## 2. Rename strategy

### Namespace decision

- Rename the Python package directory **`numpyforge/` → `neuralpy/`**.
- Canonical import: **`import neuralpy`** (also `import neuralpy as nf`).
- Distribution/project name: **`neuralpy`**.
- Project display name: **`NeuralPy`**.
- Version remains **`1.0.0`** (no unbudgeted version bump; changelog records
  the pre-release rebranding).
- No `numpyforge` compatibility Python package/shim is shipped because the
  project has never been published to PyPI, so there are no external importers
  to preserve; shipping a stale top-level package would defeat the rebrand and
  violate "no obsolete package paths remain". This is an explicit pre-release
  import-path rename.

### Compatibility decisions

1. **Public API is preserved exactly**: all 249 exported names, classes,
   function signatures, defaults, return types and numerical behaviour stay
   identical; only the package/module namespace changes.
2. **Model archive compatibility**: `save_model` writes model metadata
   `"format": "neuralpy"`. Loading still accepts historical archives whose
   metadata lacked a format or used `"numpyforge"` (the loader currently does
   not reject unknown format strings; a regression test will lock in loading
   of old-format metadata). Legacy `legacy/neural_network.py` `.npz` format
   remains supported.
3. **Training checkpoint compatibility**: `CHECKPOINT_FORMAT` becomes
   `"neuralpy.checkpoint"` for new checkpoints; `load_training_checkpoint`
   additionally accepts the historical `"numpyforge.checkpoint"` identifier so
   existing checkpoints remain readable. A regression test will cover this.
4. **Logger names**: root logger becomes `"neuralpy"`; `get_logger(name)`
   accepts names beginning with `"neuralpy"` and prefixes other names with
   `"neuralpy."`. Tests asserting logger names are updated to the new brand.
5. **Thread name prefix** in `ThreadBackend` becomes `"neuralpy"`.
6. **Serialization error text / docstrings** use NeuralPy; no message semantics
   or exception types change.
7. **Legacy assets**: `legacy/neural_network.py`, `legacy/main.py`,
   `legacy/*.npz` remain standalone historical fixtures and are not rebranded
   internally (they are the original implementation; tests assert they do not
   import the modern package). Their documentation/example wrappers are
   updated.
8. **Historical audit records**: existing `audit/` reports and evidence retain
   old `NumPyForge`/`numpyforge` mentions where they describe historical state
   (including file paths at the time). They are not rewritten or used for
   active usage instructions; the final report classifies every remaining
   old-name match. New NeuralPy audit reports are authored under the new name.
9. **PyPI availability**: `https://pypi.org/pypi/neuralpy/json` currently
   returns HTTP 200 for an unrelated package (`neuralpy` 1.3.0 by Jonathan N.
   Lee). The desired distribution name is **not currently available on PyPI**.
   This task does not publish; local `pyproject.toml` uses `neuralpy` as
   requested and the conflict is reported for any future release decision.

### Files to rename / modify

| Area | Files | Changes |
| --- | --- | --- |
| Package directory | `numpyforge/**` → `neuralpy/**` (78 `.py` + `py.typed`) | rename directory; update internal docstring/annotation refs, logger, serialization/checkpoint format strings, error messages, thread prefix |
| Packaging/config | `pyproject.toml`, `MANIFEST.in` (check), `.github/workflows/ci.yml` | name `neuralpy`, package discovery `neuralpy*`, package-data key `neuralpy`, compileall target `neuralpy`, install smoke `import neuralpy`, metadata authors |
| Tests | `tests/*.py` (15 files) | imports `neuralpy`; metadata/package assertions; logger/format expectations; add pre-existing archive/checkpoint compatibility tests, API compatibility and rename regression tests; keep all 787 tests |
| Examples | `examples/*.py` (8) | imports and display labels |
| Benchmarks | `benchmarks/*.py` (5) | imports and display labels; run in a scratch copy to avoid overwriting recorded JSON |
| Active docs | Root docs (12), `docs/*.md` (39) | names, import paths, install instructions, headings/anchors, internal links, version/API docs, package paths |
| Audit | `audit/*.md` | add new NeuralPy plan/baseline/regression/rebranding reports; leave historical reports/evidence with old names and explain in final report |
| License | `LICENSE` | copyright holder → NeuralPy Contributors; MIT terms unchanged |

No blind global replace: changes will be applied per category with explicit
path lists, followed by a leftover scan and manual review of every remaining
old-name occurrence.

---

## 3. Testing and verification strategy

1. **Pre-rename baseline (before edits)**
   - Capture pytest summary + failures/skips/xfails/time; run each test file.
   - Run `compileall numpyforge`; all 8 examples; benchmark scripts in scratch
     copy; PyTorch baseline (expected graceful skip).
   - Run a deterministic numerical/API probe under `numpyforge`: training,
     forward outputs, loss, gradients, optimizer update, prediction, MoE
     routing/dropout reproducibility, data pipeline, serialization round-trip,
     checkpoint restore, and timing/memory measurements. Save JSON/NPZ to
     `/tmp/opencode/neuralpy_baseline/`.
   - Write `audit/NEURALPY_PRE_RENAME_BASELINE.md` with exact results.
2. **Post-rename validation**
   - Same pytest suite (all 787 baseline tests updated only for namespace and
     brand-specific assertions) plus new rename/compatibility tests.
   - Numerical probe adapted to `neuralpy` using identical seeds/inputs,
     compared to saved baseline with tight tolerances (exact/1e-12 where
     deterministic; timing reported separately, not forced equal).
   - Functional integration workflows listed in the task: train/evaluate/
     predict, save/load, MoE routing/training, optimizer updates, validation +
     callbacks/history, parallel execution/cleanup, preprocessing → batching →
     training.
   - Edge cases: malformed/empty inputs, shape errors, invalid hyperparameters,
     NaN/inf, zero batches, serialization errors, worker failure propagation,
     repeated training/reuse.
   - Public API compatibility snapshot: `__all__` names, signatures/defaults,
     class construction, output shapes/types.
3. **Packaging**
   - Build sdist + wheel, run `twine check` (install `twine` into the venv if
     absent), inspect wheel/sdist contents for `neuralpy/`, `py.typed`,
     `LICENSE`, metadata, clean-venv install + public API smoke test.
   - Check PyPI `neuralpy` availability read-only; never publish.
4. **Documentation**
   - Update docs, validate all relative Markdown links/code fences, run
     executable examples/docs snippets where practical.
5. **Final scan & Git**
   - Scan for every old identifier and classify historical/compat/stale.
   - `compileall`, full pytest, examples, packaging, clean-install, twine.
   - Single dedicated commit `refactor: rename NumPyForge project to NeuralPy`
     (plus, if needed to keep the tree clean, the final audit-report commit
     created after push so reports can record the rename commit hash), fetch,
     verify fast-forward, push `origin main` without force, verify hashes and
     clean status.
6. **Reports**
   - `audit/NEURALPY_RENAME_PLAN.md` (this file)
   - `audit/NEURALPY_PRE_RENAME_BASELINE.md`
   - `audit/NEURALPY_REGRESSION_TEST_REPORT.md`
   - `audit/NEURALPY_REBRANDING_REPORT.md`

## 4. Success criteria

- `import neuralpy` exposes the complete preserved API (249 names) with
  identical signatures and numerical behaviour.
- Zero test regressions; all 787 baseline tests pass after rename, plus new
  compatibility/regression tests.
- No stale `numpyforge`/`NumPyForge` references in active package, tests
  (except deliberate historical compatibility assertions), examples,
  benchmarks, packaging, CI or active docs; remaining matches only in
  historical audit records/compat fixtures and are explicitly classified.
- Wheel/sdist build and clean install succeed under distribution `neuralpy`.
- Changes committed and pushed to `origin/main` without rewriting history.

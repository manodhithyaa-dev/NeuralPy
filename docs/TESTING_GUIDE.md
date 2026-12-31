# Testing Guide

NeuralPy 2.0.0rc1 uses **pytest** only. The suite lives in `tests/` and the
reference run in this checkout is:

```bash
.venv/bin/python -m pytest -q
# 875 passed in ~6.6 s (Python 3.14.4, NumPy 2.5.5, pytest 9.2.0)
```

`pyproject.toml` sets `testpaths = ["tests"]`, `addopts = "-ra"` and
`filterwarnings = ["error::DeprecationWarning"]`. Deprecation warnings are
errors, so tests must avoid deprecated NumPy APIs. There is no configured
coverage tool, linter or type checker in this repository; GitHub Actions CI
(`.github/workflows/ci.yml`) runs compileall, a representative compatibility
smoke (imports, training/inference, serialization/checkpoint round-trip,
numerical edge cases and public API exports), the full test suite and all
examples across 9 Python 3.9–3.14 / minimum-and-latest NumPy combinations,
then builds and functionally smoke-tests the wheel and sdist in clean
environments.

## Test files

`tests/conftest.py` inserts the repository root into `sys.path` (so tests also
work without an editable install) and provides:

- fixtures: `rng` (seeded generator 1234), `regression_data` (40×5 → 40×2 linear
  target), `classification_data` (60×2, 3 classes), `image_data` (8×8×8×2
  images, 3-class labels);
- helpers: `max_array_diff(a, b)` for state-dict comparisons and
  `param_state(module)` for copying parameter arrays.

| File | Focus |
| --- | --- |
| `test_core.py` | `Parameter`, `Module`/`Layer`/`ModuleList`, `Model`, serialization (state dicts, save/load, configs), gradient checks, module/global RNG seeding, public imports. |
| `test_layers.py` | Dense, activations, Dropout, BatchNorm, LayerNorm, Flatten, Conv2D, pooling, Embedding, MultiHeadAttention, TransformerBlock, Residual/ResidualMLPBlock, config round-trips, low-level operations (`im2col`, `col2im`, `conv2d_*`, `softmax`, `log_softmax`, `one_hot`). |
| `test_losses_optimizers.py` | MSE/MAE/Huber, CrossEntropy, BinaryCrossEntropy, regularizers, loss registry and aliases, SGD/RMSProp/Adam/AdamW updates and state dicts, gradient clipping utilities. |
| `test_architectures.py` | Architecture registry/aliases, MLP family, CNN/ResNet architectures, autoencoder/DAE/VAE, MoE architectures, and short training runs. |
| `test_moe.py` | Routing helpers, `Router`, balancing and routing metrics, sparse/dense dispatch, `MoELayer` forward/backward/aux loss/stats, expert-parallel helpers. |
| `test_training.py` | `Trainer`/`History`, callbacks, early stopping, LR schedulers, checkpoint save/resume, metrics (accuracy, confusion matrix, precision/recall/F1). |
| `test_data.py` | `Dataset`/`ArrayDataset`/`Subset`/`CSVDataset`, `DataLoader`, preprocessing/scalers/encoders, `train_test_split`, augmentations. |
| `test_parallel.py` | `shard_indices`, sequential/thread/multiprocessing backends, `DataParallelRunner`, `InferenceParallel`. |
| `test_profiling.py` | `time_function`, benchmark helpers and state restoration, memory accounting (`parameter_memory`, `gradient_memory`, `optimizer_state_memory`, `estimate_training_memory`, `MemoryTracker`), `Profiler` and layer profiles. |
| `test_utils.py` | Validation helpers, random/logging, initialization, operations, gradient-check helpers (including integer inputs and failure reporting), pruning, quantization. |
| `test_packaging.py` | Public API/subpackage `__all__`, version and `py.typed`, registries, `pyproject.toml` metadata (distribution `neuralpy-framework`, import package `neuralpy`), required docs, examples/benchmark syntax, untouched legacy fixtures and Iris parity. |
| `test_rebranding.py` | NumPyForge-to-NeuralPy namespace/logger/thread-name behavior, new model/checkpoint metadata formats, historical `numpyforge` archive/checkpoint loading, and invalid-format rejection. |
| `test_audit_regressions.py` | Independent audit contract tests grouped in `TestAudit*` classes (for example optimizer/checkpoint atomicity, shared-parameter handling, pooling, MoE validation, pruning atomicity). |
| `test_remediation_regressions.py` | Focused tests for nine remediation defects (`BUG-001` … `BUG-009`), including RNG isolation, serialization, gradient-check ReLU kinks and summary counts. |
| `test_integration_remediation.py` | Cross-component and robustness tests: MoE+dropout+seed reproducibility, validation frequency+callbacks, serialization, concurrency/thread safety, process-pool behavior, numerical edge cases. |
| `test_final_remediation.py` | Final F-01/F-04/F-05–F-08 matrices: softmax/log-softmax dtype, extreme values, NaN/Inf propagation; callback/early-stopping restoration precedence; scheduler load, empty batches, live state views and config reinitialization. |
| `test_optimization_regressions.py` | Equivalence and chunk-path coverage for streaming evaluation, Tanh/GELU blocks, regression/BCE/CE fast paths, Dense direct-output handling, chunked Adam/AdamW/RMSProp/SGD updates, AMSGrad first-step state, and MoE grouping. |

The regression, integration, and optimization modules are part of the 875-test total and
should be run when touching core behavior, RNG, serialization, optimizers or
parallel paths.

## Running subsets

Run a single file, class, node or keyword selection:

```bash
.venv/bin/python -m pytest -q tests/test_core.py
.venv/bin/python -m pytest -q tests/test_layers.py -k "residual or attention"
.venv/bin/python -m pytest -q tests/test_audit_regressions.py tests/test_remediation_regressions.py tests/test_integration_remediation.py
.venv/bin/python -m pytest -q tests/test_packaging.py
.venv/bin/python -m pytest --collect-only -q
```

Useful debugging options: `-x` stops at the first failure, `--maxfail=1` stops
after one failure, `-vv` shows full node names, and `-s` disables capture when
you need to see intermediate output. To keep iteration fast, run the focused
file first and then the full suite (`.venv/bin/python -m pytest -q`) before
finishing.

## Writing tests

### General conventions

- Follow the existing style: module docstring, `from __future__ import
  annotations`, module-level imports, tests grouped in `Test*` classes or as
  top-level functions.
- Make tests deterministic: pass explicit `seed=`/`rng=`, use the `rng` fixture
  or `np.random.default_rng(...)`, and avoid timing assertions except for coarse
  bounds (profiling tests use repeated measurements, not tight wall-clock
  thresholds).
- Prefer observable contracts over private implementation details. Mirror the
  audit style: import the public API, construct a small model, and assert
  behavior (shapes, values, state, raised error type/message).
- Use `tmp_path` for files and `monkeypatch` for environment changes; do not
  write into the repository during tests. Check `pytest.raises(ValueError,
  match="...")` for validation messages.
- For gradients, use `grad_check_layer` (single layer) or `grad_check_model`
  (compiled model). `format_grad_check(report)` produces a readable failure
  message; see [DEBUGGING_GUIDE.md](DEBUGGING_GUIDE.md) for `non_smooth` and
  ReLU kinks.
- For multi-seed/reproducibility checks, compare two independently constructed
  objects with the same seed rather than relying on process-global state.
- Keep tests fast: use small batches (a handful of samples) and few epochs;
  `grad_check_model` costs one forward pass per parameter element.

### Regression tests

A regression test should fail on the buggy behavior and pass after the fix.
Choose the file by scope:

- `tests/test_remediation_regressions.py`: add a focused `TestBugNNN*` class
  (reference the defect in the class docstring/test name) for a specific defect
  that was fixed.
- `tests/test_audit_regressions.py`: add a `TestAudit*` contract suite when
  validating an invariant discovered during auditing.
- `tests/test_integration_remediation.py`: add a test only when the bug involves
  interactions across components, RNG streams, concurrency or process pools.
- General coverage for a feature belongs in the matching module test file
  (`test_core.py`, `test_layers.py`, etc.).

Example contract test (this passes on current `softmax`, which returns zeros for
all-`-inf` rows instead of `NaN`):

```python
import numpy as np
from neuralpy import softmax


def test_softmax_all_negative_infinity_row_is_zero_not_nan():
    x = np.array([[-np.inf, -np.inf], [0.0, 0.0]])
    out = softmax(x)
    assert np.all(out[0] == 0.0)
    assert np.allclose(out[1], [0.5, 0.5])
```

Example gradient regression pattern:

```python
import numpy as np
from neuralpy import Dense, format_grad_check, grad_check_layer


def test_dense_backward_matches_finite_differences():
    layer = Dense(3, 2, seed=0)
    x = np.random.default_rng(0).normal(size=(4, 3))
    report = grad_check_layer(layer, x)
    assert report["passed"], format_grad_check(report)
```

When fixing a bug, first capture the failing behavior in a test, confirm it
fails, implement the fix, and re-run both the focused test and the full suite.
If the fix changes public exports or docs, run `tests/test_packaging.py` too: it
checks that every subpackage export is present at top level and that the
required documentation files exist.

### Testing extensions

When adding a layer or optimizer, include tests for:

- forward values/shapes and backward gradients (`grad_check_layer`,
  `grad_check_model`);
- validation errors and deterministic RNG behavior;
- `get_config()` and (if registered) `layer_to_config`/`layer_from_config`
  round-trip;
- state-dict/save-load behavior if the component owns state or is registered in
  a model;
- the optimization/registration step itself (for example
  `get_optimizer("name")`, `register_optimizer`).

See [ADDING_NEW_LAYERS.md](ADDING_NEW_LAYERS.md),
[ADDING_NEW_OPTIMIZERS.md](ADDING_NEW_OPTIMIZERS.md),
[CODING_STANDARDS.md](CODING_STANDARDS.md) and
[DEVELOPMENT_SETUP.md](../DEVELOPMENT_SETUP.md).

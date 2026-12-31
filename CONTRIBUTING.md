# Contributing to NeuralPy

NeuralPy 2.0.0rc2 is a pure-NumPy neural-network framework with an explicit
`forward`/`backward` design and **no autodiff engine**. Contributions are
welcome: bug fixes, regression tests, documentation, examples, and new
layers/optimizers. Because the stack is small and readable, every change should
be easy to follow, numerically verified, and covered by tests.

## Read these first

- [DEVELOPMENT_SETUP.md](DEVELOPMENT_SETUP.md) — virtualenv, install, test and
  example commands that work in this checkout.
- [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) — where every package,
  module, test, example and benchmark lives.
- [docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md) — conventions used by the
  existing source (registration, validation, `__all__`, RNG, serialization).
- [docs/TESTING_GUIDE.md](docs/TESTING_GUIDE.md) — test layout, useful subsets,
  and how to write regression tests.
- [docs/ADDING_NEW_LAYERS.md](docs/ADDING_NEW_LAYERS.md) and
  [docs/ADDING_NEW_OPTIMIZERS.md](docs/ADDING_NEW_OPTIMIZERS.md) — extension
  checklists with worked examples.
- [docs/DEBUGGING_GUIDE.md](docs/DEBUGGING_GUIDE.md) — gradient checking,
  profiling, memory tracking, common errors and bug reproduction.
- [docs/architecture.md](docs/architecture.md) and
  [docs/api_reference.md](docs/api_reference.md) — design notes and API surface.

## Ground rules

1. **NumPy is the only runtime dependency.** `pyproject.toml` pins
   `numpy>=1.24`, and `tests/test_packaging.py` asserts the dependency list has
   exactly one entry. Do not add runtime dependencies or import PyTorch /
   TensorFlow from `neuralpy/`.
2. **Keep `forward` and `backward` hand-written and consistent.** Every
   differentiable layer implements `backward` and must pass numerical gradient
   checks. There is no computation graph to fall back on.
3. **Do not break legacy compatibility.** `legacy/neural_network.py`,
   `legacy/main.py` and the Iris fixtures are untouched references checked by
   the packaging tests. `neuralpy.NeuralNetwork` must keep loading
   `legacy/iris_model.npz` and reproducing its logits.
4. **Respect the package layout and exports.** Every public name exported by a
   subpackage must also be importable from the top-level `neuralpy` package;
   `tests/test_packaging.py` verifies uniqueness and availability.
5. **Tests are required.** A fix should include a test that fails before the fix
   and passes after it. Run the full suite before submitting.

## Development workflow

```bash
# from the repository root; the project virtualenv already exists at .venv
.venv/bin/python -m pip install -e ".[dev]"   # editable install + pytest
.venv/bin/python -m pytest -q                  # reference run: 875 passed
```

The recorded reference environment is Python 3.14.4, NumPy 2.5.5 and pytest
9.2.0. `pyproject.toml` declares Python `>=3.9`; keep new syntax
Python-3.9-compatible and start modules with `from __future__ import
annotations` as the rest of the package does. CI runs the full suite and
examples on Python 3.9–3.14; see
[docs/COMPATIBILITY.md](docs/COMPATIBILITY.md) for the current verified matrix.

## Tooling reality (be honest)

`pyproject.toml` configures **only** pytest:

- `testpaths = ["tests"]`
- `addopts = "-ra"`
- `filterwarnings = ["error::DeprecationWarning"]`

There is **no** Ruff, Flake8, mypy, Black, isort or pre-commit configuration in
this repository. Do not describe those tools as configured or required. If you
want to add one, do it in a separate, clearly explained change. Until then,
rely on the test suite, careful review, and an optional syntax check:

```bash
.venv/bin/python -m compileall -q neuralpy tests
```

## Adding or changing functionality

### New layer

Follow [docs/ADDING_NEW_LAYERS.md](docs/ADDING_NEW_LAYERS.md). In short:
subclass `Layer`/`Module`, assign `Parameter` attributes so they register
automatically, implement `forward(self, x, training=None)` and
`backward(self, grad)` with matching shapes, accumulate into `.grad`, implement
`get_config()`, export the class from `neuralpy/layers/__init__.py`, and add
its name to `_layer_class_map()` in `neuralpy/core/serialization.py` if it
should round-trip through `layer_from_config`. Verify with `grad_check_layer`
and `grad_check_model`, plus a config round-trip test.

### New optimizer

Follow [docs/ADDING_NEW_OPTIMIZERS.md](docs/ADDING_NEW_OPTIMIZERS.md). Subclass
`Optimizer`, implement `_update(self, name, param, grad, state)`, keep state
keyed by parameter name with arrays matching the parameter shape, implement
`get_config()`, optionally override `state_slots`, and register with
`register_optimizer(...)`. Test parameter updates and state serialization.

### New loss or architecture

Use the existing registries as the model:

- A loss subclasses `Loss` and returns `(scalar_loss, grad_pred)` where
  `grad_pred.shape == pred.shape`; register aliases with `register_loss`.
- An architecture subclasses `Architecture` and registers with
  `register_architecture`; it should provide `get_config()`/`from_config()` so
  `save_model`/`load_model` can rebuild it.

Inspect `neuralpy/losses/__init__.py` and
`neuralpy/architectures/__init__.py` for current aliases, and check
`tests/test_packaging.py::TestPublicApi` when exporting new names.

## Tests and regression coverage

- Run everything with `.venv/bin/python -m pytest -q`.
- Run focused files or node IDs, e.g.
  `.venv/bin/python -m pytest -q tests/test_core.py` or
  `.venv/bin/python -m pytest -q tests/test_layers.py -k residual`.
- Add general coverage to the matching `tests/test_*.py` file.
- Add bug regression tests to `tests/test_remediation_regressions.py`
  (`TestBugNNN*` classes), contract tests to `tests/test_audit_regressions.py`
  (`TestAudit*` classes), or cross-component/concurrency tests to
  `tests/test_integration_remediation.py`. See
  [docs/TESTING_GUIDE.md](docs/TESTING_GUIDE.md).
- Use explicit seeds (`seed=...` or `np.random.default_rng(...)`) and
  `tmp_path` for file I/O. `tests/conftest.py` provides `rng`,
  `regression_data`, `classification_data` and `image_data` fixtures plus
  `max_array_diff` and `param_state` helpers.
- `DeprecationWarning` is an error under the pytest configuration, so avoid
  deprecated NumPy APIs.

## Documentation expectations

- Keep documentation grounded in the actual source and commands. If a symbol,
  default or error message changes, update the affected docs.
- Prefer relative links between repository files.
- `MANIFEST.in` recursively includes `docs/*.md`, `examples/*.py`,
  `benchmarks/*.py`/`*.json` and `tests/*.py` in source distributions, in
  addition to the explicitly listed top-level files. New root-level Markdown
  files are **not** automatically included unless `MANIFEST.in` lists them; do
  not change packaging metadata as a side effect of an unrelated change.
- Run `tests/test_packaging.py` after adding exports or docs; it checks public
  API visibility, metadata consistency, example/benchmark syntax and the legacy
  fixtures.

## Review checklist

- [ ] `.venv/bin/python -m pytest -q` passes.
- [ ] New behavior has focused tests; bug fixes have a regression test.
- [ ] Gradients are verified with `grad_check_layer` / `grad_check_model` where
      applicable.
- [ ] Inputs and hyperparameters are validated with clear `TypeError` /
      `ValueError` messages, and failures do not leave models half-mutated.
- [ ] Public changes are exported consistently (`__all__` in the subpackage and
      top-level `neuralpy/__init__.py`).
- [ ] Serialization/config support is implemented and tested, or explicitly
      documented as unsupported.
- [ ] No new runtime dependencies and no edits to `legacy/` compatibility
      files.
- [ ] Related documentation and cross-links are updated.

## Reporting bugs

Provide a minimal reproducible script, the exact command used, Python and NumPy
versions (`.venv/bin/python --version` and
`.venv/bin/python -c "import numpy; print(numpy.__version__)"`), the full
traceback, and whether `grad_check_layer`/`grad_check_model` passes. For
serialization bugs, attach the `.npz` key layout (`np.load(path).files`) and the
model config. See [docs/DEBUGGING_GUIDE.md](docs/DEBUGGING_GUIDE.md) for a
reproduction template and the list of common error messages.

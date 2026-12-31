# Development Setup

How to set up, verify and work in the NeuralPy repository. Every command and
version below is grounded in `pyproject.toml`, `MANIFEST.in`, the `.venv`, and
the current test suite.

## Reference environment

| Component | Version |
| --- | --- |
| Python | 3.14.4 (`.venv/bin/python`) |
| NumPy | 2.5.5 |
| pytest | 9.2.0 |
| NeuralPy | 2.0.0rc1, installed editable from this checkout |

`pyproject.toml` declares `requires-python = ">=3.9"`, classifiers for Python
3.9–3.14, and the single runtime dependency `numpy>=1.24`. CI in
`.github/workflows/ci.yml` runs the suite, examples and compatibility smoke
checks across 9 Python/NumPy combinations: Python 3.9–3.11 with the minimum
NumPy 1.24.0 and with the latest compatible NumPy, plus Python 3.12–3.14 with
the latest compatible NumPy. Python 3.9 is pinned to `ubuntu-22.04` because
Ubuntu 26.04 no longer provides Python 3.9 through `setup-python`; Python
3.10–3.14 use `ubuntu-latest`.

## Using the existing `.venv`

From the repository root:

```bash
.venv/bin/python --version
.venv/bin/python -c "import numpy, pytest, neuralpy; print(numpy.__version__, pytest.__version__, neuralpy.__version__)"
.venv/bin/python -m pip show neuralpy-framework  # editable project location
.venv/bin/python -m pytest -q                    # 875 passed in ~6 s
```

The documented reference result is **875 passed** (about 6 seconds on the
development machine). Because the package is installed editable, source edits
take effect immediately without reinstalling.

### Reinstalling and extras

```bash
.venv/bin/python -m pip install -e ".[dev]"
```

`pyproject.toml` defines two optional extras:

- `dev`: `pytest>=7.0` and `tomli>=2.0` on Python < 3.11 — required to run the
  tests.
- `build`: `build>=1.0`, `twine>=5.0`, `wheel`, `setuptools>=77.0` — to build
  and validate wheels and source distributions.

Plain `pip install .` installs only the runtime package (NumPy). `pip install
-e .` omits pytest; use `".[dev]"` for development. There is no
`requirements.txt`; `pyproject.toml` is the source of truth.

## Creating a fresh virtualenv

```bash
cd /path/to/neural_networks
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest -q
```

`.venv/`, `__pycache__/`, `.pytest_cache/`, build outputs, checkpoints and
profiling artifacts are ignored by `.gitignore`; do not commit them.

## Test configuration

`pyproject.toml` contains the only tool configuration in the repository:

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra"
filterwarnings = ["error::DeprecationWarning"]
```

Implications: bare `pytest` collects `tests/`; `-ra` prints a summary of
non-passing tests; and any `DeprecationWarning` raised during a test becomes an
error, so use current NumPy APIs.

Build configuration: backend `setuptools.build_meta` (`setuptools>=77.0`);
`[tool.setuptools.packages.find]` includes `neuralpy*` only;
`[tool.setuptools.package-data]` ships `neuralpy/py.typed`.

### Tooling that is NOT configured

There is **no** Ruff, Flake8, mypy, Black, isort or pre-commit configuration in
`pyproject.toml` or elsewhere in this checkout. (`.gitignore` merely lists
`.ruff_cache/` and `.mypy_cache/` in case you use those tools locally.) Do not
present them as enforced or required. CI runs byte-compilation, the full test
suite, examples, package builds and `twine check`; type checking and linting
are not configured. For a quick syntax check before running tests you may use:

```bash
.venv/bin/python -m compileall -q neuralpy tests
```

Adding a linter, formatter or type checker would be a separate, explicitly
documented change.

## Running tests and examples

```bash
# Full suite
.venv/bin/python -m pytest -q

# Useful subsets (see docs/TESTING_GUIDE.md for the full test map)
.venv/bin/python -m pytest -q tests/test_core.py
.venv/bin/python -m pytest -q tests/test_layers.py -k "dense or residual"
.venv/bin/python -m pytest -q tests/test_packaging.py
.venv/bin/python -m pytest -q tests/test_audit_regressions.py tests/test_remediation_regressions.py tests/test_integration_remediation.py
```

Run examples from the repository root (each inserts the project root into
`sys.path`):

```bash
.venv/bin/python examples/classification_mlp.py
.venv/bin/python examples/regression_mlp.py
.venv/bin/python examples/cnn_demo.py
.venv/bin/python examples/moe_demo.py
.venv/bin/python examples/autoencoder_vae.py
.venv/bin/python examples/parallel_training.py
.venv/bin/python examples/pruning_quantization_profiling.py
```

`examples/iris_legacy.py` demonstrates legacy compatibility against
`legacy/neural_network.py`. The untouched `legacy/main.py` expects the
HuggingFace `datasets` package and network access; it is not an offline example.

Optional benchmarks live under `benchmarks/`:
`.venv/bin/python benchmarks/run_all.py`; recorded results are in
`benchmarks/results/all_benchmarks.json`.
`benchmarks/bench_pytorch_baseline.py` skips when PyTorch is absent (it is not a
dependency).

## Source distribution contents

`MANIFEST.in` keeps the source distribution minimal: `LICENSE`, `README.md`,
`pyproject.toml`, `neuralpy/py.typed` and the `neuralpy/` package sources.
Development-only directories (`tests/`, `docs/`, `examples/`, `benchmarks/`,
`audit/`, `legacy/`, `.github/`, `.venv/`) are intentionally pruned from the
sdist. The wheel likewise contains only the `neuralpy/` package, `py.typed`,
license and metadata. `docs/PACKAGING_AND_DISTRIBUTION.md` documents the exact
contents.

`tests/test_packaging.py` verifies the version (`2.0.0rc1`), `py.typed`, public
exports, registries, `pyproject.toml` metadata (distribution name
`neuralpy-framework`, import package `neuralpy`), required docs, example and
benchmark syntax, and the untouched legacy Iris fixtures. Run it after changing
metadata, exports or docs.

## Optional build

```bash
.venv/bin/python -m pip install ".[build]"
.venv/bin/python -m build
.venv/bin/python -m twine check dist/*
# -> dist/neuralpy_framework-2.0.0rc1-py3-none-any.whl
# -> dist/neuralpy_framework-2.0.0rc1.tar.gz
```

This is optional for normal contributions. The wheel is pure Python
(`py3-none-any`) and includes `neuralpy/py.typed` plus the license metadata.

## First contribution checklist

- [ ] `.venv/bin/python -m pytest -q` passes (875 tests at v1.0.2).
- [ ] Read [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) and
      [docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md).
- [ ] For extensions follow
      [docs/ADDING_NEW_LAYERS.md](docs/ADDING_NEW_LAYERS.md) or
      [docs/ADDING_NEW_OPTIMIZERS.md](docs/ADDING_NEW_OPTIMIZERS.md).
- [ ] Add tests per [docs/TESTING_GUIDE.md](docs/TESTING_GUIDE.md) and debug with
      [docs/DEBUGGING_GUIDE.md](docs/DEBUGGING_GUIDE.md).
- [ ] Review [CONTRIBUTING.md](CONTRIBUTING.md) before opening a change.

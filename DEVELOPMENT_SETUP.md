# Development Setup

How to set up, verify and work in the NumPyForge repository. Every command and
version below is grounded in `pyproject.toml`, `MANIFEST.in`, the prepared
`.venv`, and the current test suite.

## Reference environment

| Component | Version |
| --- | --- |
| Python | 3.14.4 (`.venv/bin/python`) |
| NumPy | 2.5.5 |
| pytest | 9.2.0 |
| NumPyForge | 1.0.0, installed editable from this checkout |

`pyproject.toml` declares `requires-python = ">=3.9"`, classifiers for Python
3.9–3.14, and the single runtime dependency `numpy>=1.24`. Only Python 3.14.4
was executed for the recorded run; there is no CI configuration in the
repository (no `.github/` workflows).

## Using the existing `.venv`

From the repository root:

```bash
.venv/bin/python --version
.venv/bin/python -c "import numpy, pytest, numpyforge; print(numpy.__version__, pytest.__version__, numpyforge.__version__)"
.venv/bin/python -m pip show numpyforge     # editable project location
.venv/bin/python -m pytest -q               # 787 passed in ~6 s
```

The documented reference result is **787 passed** (about 6 seconds on the
development machine). Because the package is installed editable, source edits
take effect immediately without reinstalling.

### Reinstalling and extras

```bash
.venv/bin/python -m pip install -e ".[dev]"
```

`pyproject.toml` defines two optional extras:

- `dev`: `pytest>=7.0` — required to run the tests.
- `build`: `build>=1.0`, `wheel`, `setuptools>=77.0` — to build wheels and
  source distributions.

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
`[tool.setuptools.packages.find]` includes `numpyforge*` only;
`[tool.setuptools.package-data]` ships `numpyforge/py.typed`.

### Tooling that is NOT configured

There is **no** Ruff, Flake8, mypy, Black, isort or pre-commit configuration in
`pyproject.toml` or elsewhere in this checkout. (`.gitignore` merely lists
`.ruff_cache/` and `.mypy_cache/` in case you use those tools locally.) Do not
present them as enforced or required. For a quick syntax check before running
tests you may use:

```bash
.venv/bin/python -m compileall -q numpyforge tests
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

`MANIFEST.in` explicitly includes `LICENSE`, `README.md`,
`DEVELOPMENT_STATUS.md`, `pyproject.toml`, the four `legacy/` files
(`neural_network.py`, `main.py`, `iris_model.npz`, `iris_preprocessing.npz`),
and recursively `docs/*.md`, `examples/*.py`, `benchmarks/*.py`/`*.json` and
`tests/*.py`. New Markdown docs and tests are therefore shipped automatically,
but `CONTRIBUTING.md`/`DEVELOPMENT_SETUP.md` are not explicitly listed, and
wheels exclude `legacy/` (it is not under `numpyforge/`).
`numpyforge/py.typed` is included via package data.

`tests/test_packaging.py` verifies the version (`1.0.0`), `py.typed`, public
exports, registries, `pyproject.toml` metadata, required docs, example/benchmark
syntax, and the untouched legacy Iris fixtures. Run it after changing metadata,
exports or docs.

## Optional build

```bash
.venv/bin/python -m pip install ".[build]"
.venv/bin/python -m build
# -> dist/numpyforge-1.0.0-py3-none-any.whl
# -> dist/numpyforge-1.0.0.tar.gz
```

This is optional for normal contributions. The wheel is pure Python
(`py3-none-any`) and includes `numpyforge/py.typed` plus the license metadata.

## First contribution checklist

- [ ] `.venv/bin/python -m pytest -q` passes (787 tests at v1.0.0).
- [ ] Read [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) and
      [docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md).
- [ ] For extensions follow
      [docs/ADDING_NEW_LAYERS.md](docs/ADDING_NEW_LAYERS.md) or
      [docs/ADDING_NEW_OPTIMIZERS.md](docs/ADDING_NEW_OPTIMIZERS.md).
- [ ] Add tests per [docs/TESTING_GUIDE.md](docs/TESTING_GUIDE.md) and debug with
      [docs/DEBUGGING_GUIDE.md](docs/DEBUGGING_GUIDE.md).
- [ ] Review [CONTRIBUTING.md](CONTRIBUTING.md) before opening a change.

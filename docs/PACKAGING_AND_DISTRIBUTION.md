# Packaging and Distribution

NumPyForge is packaged with [setuptools](https://setuptools.pypa.io/) using the
`pyproject.toml` metadata at the repository root. This document explains how to
build, install and distribute the package. For the release workflow itself, see
the [release guide](RELEASE_GUIDE.md).

## Package metadata

From [`pyproject.toml`](../pyproject.toml):

- **Name:** `numpyforge`
- **Version:** `1.0.0`
- **Runtime dependency:** `numpy>=1.24` (the only one)
- **Python:** `>=3.9`
- **License:** MIT, declared as `license = "MIT"` with
  `license-files = ["LICENSE"]`
- **Build backend:** `setuptools.build_meta`, requiring `setuptools>=77.0`

Optional extras:

| Extra | Installs | Purpose |
| --- | --- | --- |
| `dev` | `pytest>=7.0` | Run the test suite. |
| `build` | `build`, `wheel`, `setuptools>=77.0` | Build wheels and sdists. |

Package data includes the PEP 561 marker:

```toml
[tool.setuptools.package-data]
numpyforge = ["py.typed"]
```

## Installing

### Regular install from the repository

```bash
pip install .
```

### Editable install (recommended for development)

```bash
pip install -e .
# or, with the test runner:
pip install -e ".[dev]"
```

Editable installs make source changes immediately visible to Python and let the
package be imported from any working directory.

### Installing a built wheel

```bash
pip install dist/numpyforge-1.0.0-py3-none-any.whl
```

## Building the distributions

Install the build extra, then build:

```bash
pip install ".[build]"
python -m build
```

This produces two artifacts in `dist/`:

- `dist/numpyforge-1.0.0-py3-none-any.whl` — the wheel.
- `dist/numpyforge-1.0.0.tar.gz` — the source distribution (sdist).

An alternative that does not require the `build` package:

```bash
pip wheel . --no-deps -w dist
```

## What the wheel contains

The wheel is **pure Python**: its filename tag is `py3-none-any`, meaning it is
not tied to a CPython ABI or platform. It contains:

- the `numpyforge/` package (all sub-packages),
- `numpyforge/py.typed`, the PEP 561 typing marker,
- the MIT `LICENSE` in the `.dist-info` metadata directory,
- project metadata (name, version, dependencies, classifiers).

It does **not** contain `tests/`, `docs/`, `examples/`, `benchmarks/` or the
`legacy/` compatibility fixtures.

## What the sdist contains

The source distribution is made self-contained for contributors by
[`MANIFEST.in`](../MANIFEST.in):

```text
# Files shipped in the source distribution (sdist) in addition to the package.
include LICENSE
include README.md
include DEVELOPMENT_STATUS.md
include pyproject.toml
include legacy/neural_network.py
include legacy/main.py
include legacy/iris_model.npz
include legacy/iris_preprocessing.npz

recursive-include docs *.md
recursive-include examples *.py
recursive-include benchmarks *.py *.json
recursive-include tests *.py
```

In short, the sdist ships the package plus the license, README, development
status, packaging metadata, the untouched `legacy/` compatibility files, the
documentation, the runnable examples, the benchmark scripts and results, and the
test suite — so the tests (including the legacy compatibility tests) can be run
from the extracted tree.

## Verifying a build

```bash
python -m venv /tmp/nf-verify
/tmp/nf-verify/bin/pip install dist/numpyforge-1.0.0-py3-none-any.whl
/tmp/nf-verify/bin/python -c "import numpyforge as nf; print(nf.__version__)"
```

Expected output: `1.0.0`. Run the smoke test from outside the repository so the
import resolves to `site-packages` rather than the source tree.

## Distribution notes

- NumPy is the only runtime dependency; installing NumPyForge pulls in NumPy
  alone. PyTorch/TensorFlow are never required.
- The `legacy/` directory is not part of the installed wheel. It is included in
  the sdist so the legacy compatibility tests pass there; use a repository
  checkout or the extracted sdist to run `legacy/main.py`.
- Generated `build/`, `dist/`, `numpyforge.egg-info/` and cache directories are
  ignored by `.gitignore` and recreated by `python -m build`.
- The [LICENSE](../LICENSE) is MIT; do not alter it when redistributing.

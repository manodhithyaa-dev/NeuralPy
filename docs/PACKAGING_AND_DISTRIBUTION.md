# Packaging and Distribution

NeuralPy is packaged with [setuptools](https://setuptools.pypa.io/) using the
`pyproject.toml` metadata at the repository root. This document explains how to
build, install and inspect the distributions. For the Trusted Publishing
workflow and release procedure, see the [release guide](RELEASE_GUIDE.md).

## Package metadata

From [`pyproject.toml`](../pyproject.toml):

- **Distribution name:** `neuralpy-framework`
- **Import package:** `neuralpy` (the distribution and import names differ)
- **Version:** `2.0.0rc2`
- **Runtime dependency:** `numpy>=1.24` (the only one)
- **Python:** `>=3.9`
- **License:** MIT, declared as `license = "MIT"` with
  `license-files = ["LICENSE"]`
- **Build backend:** `setuptools.build_meta`, requiring `setuptools>=77.0`
- **Project URLs:** <https://github.com/manodhithyaa-dev/NeuralPy>

The distribution is named `neuralpy-framework` because the PyPI name
`neuralpy` is occupied by an unrelated project. The Python import name remains
`neuralpy`; users always write `import neuralpy`.

Optional extras:

| Extra | Installs | Purpose |
| --- | --- | --- |
| `dev` | `pytest>=7.0` (`tomli>=2.0` on Python < 3.11) | Run the test suite. |
| `build` | `build>=1.0`, `twine>=5.0`, `wheel`, `setuptools>=77.0` | Build and check wheels and sdists. |

Package data includes the PEP 561 marker:

```toml
[tool.setuptools.package-data]
neuralpy = ["py.typed"]
```

## Installing

### From TestPyPI (current 2.0.0rc2 release candidate)

NeuralPy `2.0.0rc2` is published on TestPyPI; production PyPI publication is
intentionally disabled. Install the pinned release while
resolving NumPy from production PyPI:

```bash
python -m pip install \
  --index-url https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple/ \
  neuralpy-framework==2.0.0rc2
```

Production publication is intentionally disabled for the `v2.0.0rc2` release:
the `publish-pypi` job is guarded by the repository variable
`ENABLE_PRODUCTION_PYPI` and is skipped unless explicitly enabled. Production
installation therefore remains unavailable until a future release enables that
guard and passes the protected environment; the installed import remains:

```python
import neuralpy
```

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
pip install dist/neuralpy_framework-2.0.0rc2-py3-none-any.whl
```

## Building the distributions

Install the build extra, then build:

```bash
pip install ".[build]"
python -m build
python -m twine check dist/*
```

This produces two artifacts in `dist/`:

- `dist/neuralpy_framework-2.0.0rc2-py3-none-any.whl` — the wheel.
- `dist/neuralpy_framework-2.0.0rc2.tar.gz` — the source distribution (sdist).

An alternative that does not require the `build` package:

```bash
pip wheel . --no-deps -w dist
```

## What the wheel contains

The wheel is **pure Python**: its filename tag is `py3-none-any`, meaning it is
not tied to a CPython ABI or platform. It contains:

- the `neuralpy/` package (all sub-packages),
- `neuralpy/py.typed`, the PEP 561 typing marker,
- the MIT `LICENSE` in the `.dist-info` metadata directory,
- project metadata (name `neuralpy-framework`, version, dependencies,
  classifiers and long description from `README.md`).

It does **not** contain `tests/`, `docs/`, `audit/`, `examples/`, `benchmarks/`
or the `legacy/` compatibility files.

## What the sdist contains

The source distribution is intentionally minimal and is defined by
[`MANIFEST.in`](../MANIFEST.in):

```text
# Minimal source distribution: package sources, metadata, README and LICENSE.
include LICENSE
include README.md
include pyproject.toml
include neuralpy/py.typed

# Development-only directories are kept in the repository, not the sdist.
prune .github
prune .venv
prune audit
prune benchmarks
prune docs
prune examples
prune legacy
prune tests

global-exclude __pycache__ *.py[cod] .pytest_cache/*
```

It ships the `neuralpy/` package sources, `py.typed`, `LICENSE`, `README.md`
and `pyproject.toml`, so it is sufficient to build and install the package.
Documentation, tests, examples, benchmarks, audit reports, CI workflows and the
standalone `legacy/` fixtures stay in the repository and are not bundled.

## Verifying a build

```bash
python -m venv /tmp/nf-verify
/tmp/nf-verify/bin/python -m pip install --upgrade pip
/tmp/nf-verify/bin/python -m pip install dist/neuralpy_framework-2.0.0rc2-py3-none-any.whl
cd /tmp
/tmp/nf-verify/bin/python -c "import importlib.metadata as m, neuralpy; print(m.version('neuralpy-framework'), neuralpy.__version__, neuralpy.__file__)"
```

Expected output includes `2.0.0rc2 2.0.0rc2` and a path under `site-packages`. Run
the check from outside the repository so the import resolves to the installed
package rather than the source tree. Repeat with
`dist/neuralpy_framework-2.0.0rc2.tar.gz` to verify the source distribution.

## Distribution notes

- NumPy is the only runtime dependency; installing NeuralPy pulls in NumPy
  alone. PyTorch/TensorFlow are never required.
- The `legacy/` directory is not part of the installed wheel or the sdist. Use
  a repository checkout to run `legacy/main.py` or explore the original
  implementation and Iris fixtures.
- Generated `build/`, `dist/`, `neuralpy.egg-info/` and cache directories are
  ignored by `.gitignore` and recreated by `python -m build`.
- The [LICENSE](../LICENSE) is MIT; do not alter it when redistributing.
- Publishing uses PyPI Trusted Publishing through the tag-triggered workflow in
  [`.github/workflows/release.yml`](../.github/workflows/release.yml); no API
  tokens are stored in the repository. See the [release guide](RELEASE_GUIDE.md).

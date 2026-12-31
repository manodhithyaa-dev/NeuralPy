# Compatibility

This document records the supported and verified environments, packaging
details and serialization/API compatibility of NeuralPy 2.0.0rc2. It is grounded
in `pyproject.toml`, `neuralpy/core/serialization.py`, and the release
verification records in `audit/PYPI_RELEASE_READINESS_REPORT.md`.

## Python and NumPy

* `requires-python = ">=3.9"` (`pyproject.toml`).
* Classifiers declare support for Python 3.9 through 3.14.
* Runtime dependency: `numpy>=1.24` — the only required runtime dependency.
* NeuralPy does not use NumPy's legacy global random state; it uses
  `numpy.random.Generator` and `numpy.random.SeedSequence`.

### 1.0.2 verification

The `v1.0.2` release is a performance-focused patch with no public API,
signature, numerical-contract or serialization-format changes. Local
verification on the release machine (Python 3.14.4, NumPy 2.5.5, pytest 9.2.0,
Linux x86_64) ran the full **875-test** suite, all 8 examples, the
compatibility smoke check, and the controlled optimization benchmark
(`benchmarks/bench_optimization.py`). The wheel and minimal sdist built with
`python -m build`, passed `twine check`, and installed in clean virtual
environments. GitHub Actions CI exercises the same Python 3.9–3.14 /
NumPy 1.24.0–latest matrix on the release commit, and the tag-triggered Release
workflow builds, checks and publishes the artifacts to TestPyPI. Production
PyPI publication is disabled for this release by the `ENABLE_PRODUCTION_PYPI`
repository guard.

### Historical 1.0.1 verification matrix

The `v1.0.1` matrix ran locally in Docker containers (`python:3.9-slim` through
`python:3.14-slim`, Linux x86_64) and in remote GitHub Actions CI with the
same steps: compileall, the full pytest suite, all 8 examples, and the
compatibility smoke (import/version, Dense forward/train/predict,
serialization/checkpoint round-trips, MoE, numerical edge cases and public API
exports). It installed the checkout with `pip install -e ".[dev,build]"` after
pinning NumPy as listed. The remote CI workflow passed all 9 matrix jobs and
the package job.

| Python | NumPy constraint | Resolved NumPy | Result |
| --- | --- | --- | --- |
| 3.9.25 | `numpy==1.24.0` (minimum) | 1.24.0 | 830 passed; 8/8 examples; smoke OK |
| 3.9.25 | latest compatible (`numpy`) | 2.0.2 | 830 passed; 8/8 examples; smoke OK |
| 3.10.22 | `numpy==1.24.0` (minimum) | 1.24.0 | 830 passed; 8/8 examples; smoke OK |
| 3.10.22 | latest compatible (`numpy`) | 2.2.6 | 830 passed; 8/8 examples; smoke OK |
| 3.11.18 | `numpy==1.24.0` (minimum) | 1.24.0 | 830 passed; 8/8 examples; smoke OK |
| 3.11.18 | latest compatible (`numpy`) | 2.4.6 | 830 passed; 8/8 examples; smoke OK |
| 3.12.16 | latest compatible (`numpy`) | 2.6.0 | 830 passed; 8/8 examples; smoke OK |
| 3.13.18 | latest compatible (`numpy`) | 2.6.0 | 830 passed; 8/8 examples; smoke OK |
| 3.14.11 | latest compatible (`numpy`) | 2.6.0 | 830 passed; 8/8 examples; smoke OK |

Local `.venv` (Python 3.14.4, NumPy 2.5.5, pytest 9.2.0): **830 passed**, all 8
examples passed.

**Excluded combinations and rationale:**

* `numpy==1.24.0` on Python 3.12–3.14 is excluded because NumPy 1.24.x
  supports Python 3.8–3.11 only and publishes no wheels for Python 3.12+
  (Python 3.12–3.14 therefore run the latest compatible NumPy release). This
  matches the CI matrix and avoids pretending an unsupported combination ran.
* On Python 3.9 and 3.10, "latest compatible" resolves to NumPy 2.0.2 and
  2.2.6 respectively because newer NumPy releases declare a higher
  `Requires-Python`. These are the newest versions pip can install there.
* Intermediate NumPy releases (for example 1.25–1.26, 2.1, 2.3 and 2.5) are
  not individually pinned in CI; the matrix covers the declared minimum and the
  latest compatible release for each interpreter.

### Historical v1.0.0 verification matrix

The `v1.0.0` release verification ran the full 792-test suite and all 8
examples successfully on:

| Python | NumPy | Result |
| --- | --- | --- |
| 3.9.25 | 2.0.2 | 792 passed; 8/8 examples passed |
| 3.10.22 | 2.2.6 | 792 passed; 8/8 examples passed |
| 3.11.18 | 2.4.6 | 792 passed; 8/8 examples passed |
| 3.12.16 | 2.6.0 | 792 passed; 8/8 examples passed |
| 3.13.18 | 2.6.0 | 792 passed; 8/8 examples passed |
| 3.14.11 | 2.6.0 | 792 passed; 8/8 examples passed |
| 3.14.4 (local `.venv`, v1.0.0) | 2.5.5 | 792 passed; 8/8 examples passed |

CI (`.github/workflows/ci.yml`) keeps Python 3.9 pinned to `ubuntu-22.04`
(where `setup-python` still provides 3.9) and Python 3.10–3.14 on
`ubuntu-latest`.

## Platform and packaging

* **Pure Python, no compiled extensions.** The built wheel is
  platform-independent (`py3-none-any`).
* Build backend: `setuptools>=77.0`; package discovery matches `neuralpy*`;
  `neuralpy/py.typed` is included (PEP 561 marker).
* Distribution name `neuralpy-framework`, import package `neuralpy`, version
  `1.0.2`, MIT license (historical `1.0.0` and `1.0.1` artifacts remain valid).
* Project URLs: <https://github.com/manodhithyaa-dev/NeuralPy>.
* **PyPI availability (checked 2026-12-29 via the official JSON API):**
  `neuralpy` is occupied by an unrelated package (`neuralpy` 1.3.0, author
  Jonathan N. Lee). At name-selection time the available names
  `neuralpy-framework`, `neuralpy-ml` and `neuralpy-engine` returned HTTP 404
  on PyPI and TestPyPI. The approved release distribution name is
  **`neuralpy-framework`**. Versions 1.0.0, 1.0.1 and 1.0.2 are published and
  verified on TestPyPI; production PyPI remains untouched and publication is
  disabled for 1.0.2.
* Optional extras: `dev` (`pytest>=7.0`, plus `tomli>=2.0` on Python < 3.11)
  and `build` (`build>=1.0`, `twine>=5.0`, `wheel`, `setuptools>=77.0`).
* **Import name:** `neuralpy` (renamed from the pre-release `numpyforge`
  package; no `numpyforge` compatibility package is shipped).
* Process parallelism uses the `spawn` start method, which is compatible with
  Windows and avoids fork-related NumPy/BLAS issues.

## Serialization formats

`neuralpy/core/serialization.py` defines the native format:

* A standard `.npz` archive (no pickle). Keys are `state/<name>` (parameters
  and buffers), `opt/<name>/<field>` (optional optimizer state),
  `mask/<name>` (optional pruning masks) and `__meta__` (a JSON document).
* `save_model` writes `"format": "neuralpy"` in the JSON metadata and rejects
  any extension other than `.npz`.
* Loading uses `np.load(..., allow_pickle=False)`. Archives created under the
  old `"format": "numpyforge"` metadata value remain loadable.
* Training checkpoints written by `save_training_checkpoint` use
  `"format": "neuralpy.checkpoint"`; `load_training_checkpoint` also accepts
  the historical `"numpyforge.checkpoint"` identifier.
* **Legacy compatibility:** the original `legacy/neural_network.py` key format
  (`0_W`, `0_b`, `2_gamma`, `2_mean`, ...) is mapped on load by
  `_extract_state`, so old checkpoints can be read with
  `load_model_weights`.

## API compatibility

* 249 top-level public exports; all signatures and defaults are unchanged from
  the pre-rebrand API.
* `NeuralNetwork(layers, loss=..., optimizer=...)` mirrors the legacy API and
  defaults to `Adam` when a loss is given without an optimizer.
* `Layer.params` / `Layer.grads` expose live dict views so legacy
  `self.params["W"]` code keeps working.
* `History` behaves like a list of per-epoch training losses for backwards
  compatibility, while also exposing `history.history`, `epoch`, `best` and
  `best_epoch`.

## Test configuration

* `testpaths = ["tests"]`, `addopts = "-ra"`, and
  `filterwarnings = ["error::DeprecationWarning"]` (`pyproject.toml`).
* No Ruff, Flake8, mypy, Black or pre-commit configuration exists; the
  configured static check is `python -m compileall -q neuralpy`.

## Verification status

| Item | Status |
| --- | --- |
| Python 3.14.4 / NumPy 2.5.5 local (1.0.2) | 875 passed; 8/8 examples; compatibility smoke OK |
| Python 3.9–3.14 / NumPy matrix (1.0.2) | Passed on `main` commit `209ea11`: all 9 Python/NumPy matrix jobs plus the package job (the tag artifact itself predates the follow-up NumPy 1.24 test fix documented in the changelog) |
| `.npz` save/load and legacy NumPyForge metadata | Verified |
| Legacy Iris fixture load (`load_model_weights`) | Verified |
| Wheel build (`neuralpy_framework-1.0.2-py3-none-any.whl`) | Verified locally and by the release build workflow |
| Sdist build (`neuralpy_framework-1.0.2.tar.gz`) | Verified locally and by the release build workflow |
| `twine check` on wheel and sdist | Passed |
| Clean-venv wheel install and functional smoke test | Passed locally for 1.0.2; TestPyPI 1.0.2 validated from a clean environment |
| Clean-venv sdist install and functional smoke test | Passed locally for 1.0.2; historical 1.0.1 TestPyPI validated |
| TestPyPI publication (`neuralpy-framework` 1.0.0, 1.0.1 and 1.0.2) | Verified via clean installs (`pip check` clean) and functional checks |
| Production PyPI publication | Not performed; disabled for 1.0.2 by the `ENABLE_PRODUCTION_PYPI` guard |

## See also

* [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)
* [TEST_COVERAGE.md](TEST_COVERAGE.md)
* [SECURITY.md](../SECURITY.md)
* [architecture.md](architecture.md)
* [PYPI_RELEASE_READINESS_REPORT.md](../audit/PYPI_RELEASE_READINESS_REPORT.md)

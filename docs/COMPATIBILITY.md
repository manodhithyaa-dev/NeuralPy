# Compatibility

This document records the supported and verified environments, packaging
details and serialization/API compatibility of NeuralPy 1.0.0. It is grounded
in `pyproject.toml`, `neuralpy/core/serialization.py`, and the release
verification records in `audit/PYPI_RELEASE_READINESS_REPORT.md`.

## Python and NumPy

* `requires-python = ">=3.9"` (`pyproject.toml`).
* Classifiers declare support for Python 3.9 through 3.14.
* The full 792-test suite and all 8 examples were executed successfully on:

| Python | NumPy | Result |
| --- | --- | --- |
| 3.9.25 | 2.0.2 | 792 passed; 8/8 examples passed |
| 3.10.22 | 2.2.6 | 792 passed; 8/8 examples passed |
| 3.11.18 | 2.4.6 | 792 passed; 8/8 examples passed |
| 3.12.16 | 2.6.0 | 792 passed; 8/8 examples passed |
| 3.13.18 | 2.6.0 | 792 passed; 8/8 examples passed |
| 3.14.11 | 2.6.0 | 792 passed; 8/8 examples passed |
| 3.14.4 (local `.venv`) | 2.5.5 | 792 passed; 8/8 examples passed |

The Docker matrix runs used `pip install -e ".[dev,build]"` with normal
dependency resolution. CI (`.github/workflows/ci.yml`) runs the same test
matrix and examples, with Python 3.9 pinned to `ubuntu-22.04` and Python
3.10–3.14 on `ubuntu-latest`.

* Runtime dependency: `numpy>=1.24` — the only required runtime dependency.
* NumPy versions observed in the verification matrix ranged from 2.0.2
  (oldest Python 3.9-resolvable release used) to 2.6.0. The declared lower
  bound `1.24` was not independently executed in this environment.
* NeuralPy does not use NumPy's legacy global random state; it uses
  `numpy.random.Generator` and `numpy.random.SeedSequence`.

## Platform and packaging

* **Pure Python, no compiled extensions.** The built wheel is
  platform-independent (`py3-none-any`).
* Build backend: `setuptools>=77.0`; package discovery matches `neuralpy*`;
  `neuralpy/py.typed` is included (PEP 561 marker).
* Distribution name `neuralpy-framework`, import package `neuralpy`, version
  `1.0.0`, MIT license.
* Project URLs: <https://github.com/manodhithyaa-dev/NeuralPy>.
* **PyPI availability (checked 2026-12-29 via the official JSON API):**
  `neuralpy` is occupied by an unrelated package (`neuralpy` 1.3.0, author
  Jonathan N. Lee). The available names `neuralpy-framework`, `neuralpy-ml` and
  `neuralpy-engine` all returned HTTP 404 on PyPI and TestPyPI. The approved
  release distribution name is **`neuralpy-framework`**; nothing has been
  uploaded yet.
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
| Python 3.9–3.14 runtime (matrix above) | Verified |
| NumPy 2.0.2–2.6.0 (matrix above) | Verified |
| NumPy 1.24–1.99 declared lower bound | Not independently verified |
| `.npz` save/load and legacy NumPyForge metadata | Verified |
| Legacy Iris fixture load (`load_model_weights`) | Verified |
| Wheel build (`neuralpy_framework-1.0.0-py3-none-any.whl`) | Verified |
| Sdist build (`neuralpy_framework-1.0.0.tar.gz`) | Verified |
| `twine check` on wheel and sdist | Passed |
| Clean-venv wheel install and smoke test | Passed |
| Clean-venv sdist install and smoke test | Passed |
| TestPyPI publication (`neuralpy-framework` 1.0.0) | Verified on 2026-12-29; clean pip install and functional checks passed |
| Production PyPI publication | Not performed; waiting at the protected `pypi` approval gate |

## See also

* [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)
* [TEST_COVERAGE.md](TEST_COVERAGE.md)
* [SECURITY.md](../SECURITY.md)
* [architecture.md](architecture.md)
* [PYPI_RELEASE_READINESS_REPORT.md](../audit/PYPI_RELEASE_READINESS_REPORT.md)

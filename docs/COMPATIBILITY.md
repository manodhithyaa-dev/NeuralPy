# Compatibility

This document records the supported and verified environments, packaging
details and serialization/API compatibility of NeuralPy 1.0.0. It is grounded
in `pyproject.toml`, `neuralpy/core/serialization.py` and the audit reports.

## Python

* `requires-python = ">=3.9"` (`pyproject.toml`).
* Classifiers declare support for Python 3.9 through 3.14.
* **Only Python 3.14.4 was verified at runtime** in this environment. Runtime
  behaviour on 3.9–3.13 is syntax-checkable but was not independently executed
  here (recorded as an audit gap in `audit/TEST_COVERAGE_GAPS.md`).

## NumPy

* Runtime dependency: `numpy>=1.24` — the only runtime dependency.
* Tested with NumPy 2.5.5.
* NeuralPy does not use NumPy's legacy global random state; it uses
  `numpy.random.Generator` and `numpy.random.SeedSequence`.

## Platform and packaging

* **Pure Python, no compiled extensions.** The built wheel is
  platform-independent (`py3-none-any`).
* Build backend: `setuptools>=77.0`; packages matched by `neuralpy*`;
  `py.typed` is included (PEP 561 marker).
* Distribution name `neuralpy`, version `1.0.0`, MIT license.
* Project URLs: <https://github.com/manodhithyaa-dev/NeuralPy>.
* **PyPI availability (checked 2026-12-29):** the distribution name `neuralpy`
  is already used on PyPI by an unrelated package (`neuralpy` 1.3.0). This
  project is not published to PyPI; a different index name or resolving the
  name conflict is required before publishing.
* Optional extras: `dev` (`pytest>=7.0`) and `build` (`build>=1.0`, `wheel`,
  `setuptools>=77.0`).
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

## Verification status

| Item | Status |
| --- | --- |
| Python 3.14.4 runtime | Verified |
| Python 3.9–3.13 runtime | Not verified here |
| NumPy 2.5.5 | Verified |
| NumPy 1.24–2.4 | Not verified here |
| `.npz` save/load | Verified |
| Legacy key mapping | Implemented; static inspection |
| Wheel/sdist build | Not run here |

## See also

* [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)
* [TEST_COVERAGE.md](TEST_COVERAGE.md)
* [SECURITY.md](../SECURITY.md)
* [architecture.md](architecture.md)

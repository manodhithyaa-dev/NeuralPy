# Test Coverage

This document summarises what the NeuralPy test suite covers, what was
verified independently during the audit, and where gaps remain. It is grounded
in `audit/BUG_AUDIT_REPORT.md`, `audit/TEST_COVERAGE_GAPS.md` and the evidence
files under `audit/evidence/`.

## The suite

* Tests live in `tests/` (22 files: 21 test modules plus `conftest.py`).
* Baseline before the audit's regression additions: **487 passed**; after the
  audit's regression tests were added: **720 passed**
  (`audit/BUG_AUDIT_REPORT.md`). The current working tree runs
  **792 passed** at the time of the `v1.0.0` verification matrix
  (`python -m pytest -q`, Python 3.14.4 / NumPy 2.5.5), reflecting the
  remediation regression/integration suites and five rebranding/legacy-format
  checks in `tests/test_rebranding.py`. The `1.0.1` tree ran **830 passed**
  locally (including 38 tests in `tests/test_final_remediation.py`), and the
  same 830-test suite and all 8 examples passed across the 9-combination Python
  3.9–3.14 / NumPy 1.24.0–2.6.0 matrix. The current `1.0.2` tree runs
  **875 passed** locally, adding 45 optimization regression tests in
  `tests/test_optimization_regressions.py`; the 792-test and 830-test figures
  are retained as the historical v1.0.0 and v1.0.1 results.
* The NeuralPy 2.x execution work adds `tests/test_backends.py` (native/CUDA
  parity, float32/float64, device resolution), `tests/test_cuda_backend.py`,
  `tests/test_hybrid_backend.py` (placement, parity, auto selection) and
  `tests/test_memory.py`, bringing the local total to **997 passed**
  (Python 3.14.4 / NumPy 2.5.5). The CUDA/hybrid tests skip automatically when
  the CUDA extension is not built.
* `pytest` configuration: `testpaths = ["tests"]`,
  `filterwarnings = ["error::DeprecationWarning"]` (`pyproject.toml`).

## What is covered

* Every layer, loss, optimizer, MoE routing/dispatch path, parallel backend and
  serialization round-trip (audit).
* Independent finite-difference gradient checks for every loss, layer and
  architecture — `audit/evidence/gradient_verification.txt` (49/49 pass).
* Parallel parity and lifecycle checks — `audit/evidence/parallel_verification.txt`
  (11/11 pass): thread/process gradient parity, order preservation,
  use-after-close errors, worker exception propagation.
* Serialization round-trips — `audit/evidence/serialization_verification.txt`.
* Regression tests added during remediation:
  `tests/test_audit_regressions.py`, `tests/test_remediation_regressions.py`,
  `tests/test_integration_remediation.py`,
  `tests/test_final_remediation.py` (F-01/F-04/F-05–F-08 final remediation) and
  `tests/test_optimization_regressions.py` (streaming evaluation, activation
  blocks, loss fast paths, Dense fast paths, chunked optimizer trajectories and
  MoE grouping).

## Gaps recorded by the audit

From `audit/TEST_COVERAGE_GAPS.md`:

* `Expert` with `dropout > 0`: two seeded instances producing identical output
  (BUG-001).
* `Expert` / `MoELayer` with a `Layer`-instance `activation` (BUG-002).
* `ResidualMLPBlock(norm=None)` config/serialization round-trip (BUG-003).
* `History` alignment with `validation_freq > 1` (BUG-004).
* `softmax` / `log_softmax` with all-`-inf` rows (BUG-005).
* `evaluate` with `l1`/`l2` configured (BUG-006).
* `grad_check_*` on ReLU networks near a kink (BUG-007).
* `Model.summary` with shared modules/parameters (BUG-008).
* `estimate_training_memory` with a stateless optimizer (BUG-009).
* `BatchNorm(track_running_stats=False)` chunked `predict`/`evaluate`
  (concern #1).

## Missing concurrency tests

* The same `MoELayer` used concurrently from multiple threads (it stores
  `_cache`/`last_routing` on `self`).
* `ExpertParallelExecutor` with experts that carry buffers (BatchNorm), for
  both thread and process backends.
* `DataParallelRunner` with `backend="thread"` and a `BatchNorm` model
  (running statistics are not synchronised).
* `MultiprocessingBackend` worker crash / exception propagation.
* `CheckpointManager` pruning under concurrent writers.

## Missing mathematical / edge-case coverage

* No property-based tests (e.g. Hypothesis) anywhere.
* No independent nested-loop reference for `conv2d` / `AvgPool2D` / `MaxPool2D`
  (finite differences were used instead).
* Untested edge cases recorded by the original audit: empty batches,
  single-sample `BatchNorm`, non-contiguous / Fortran-order inputs, `float32`
  promotion, extreme logits (`±1e6`), NaN propagation, integer inputs to
  `Dense`/`MLP`. Final remediation now covers empty-batch contracts, actual
  `float32` dtype behavior, extreme logits and NaN/Inf propagation in
  `tests/test_final_remediation.py`.

## Environment verification and remaining gaps

* Python 3.9–3.14 runtime behaviour was verified for 1.0.1 locally and in
  remote GitHub Actions CI: all 830 tests, all 8 examples and the compatibility
  smoke passed across the 9-combination matrix (NumPy 1.24.0–2.6.0; minimum
  NumPy exercised on Python 3.9–3.11 where NumPy 1.24.x is supported). The
  1.0.2 tree runs 875 tests locally (Python 3.14.4, NumPy 2.5.5) and uses the
  same CI matrix on release; see [COMPATIBILITY.md](COMPATIBILITY.md).
* The 1.0.1 wheel and minimal sdist passed `twine check`, clean-venv install
  smoke tests, and publication/verification on TestPyPI. The 1.0.2 artifacts
  are built and checked locally and published to TestPyPI by the release
  workflow; production PyPI publication is disabled for 1.0.2. Historical
  v1.0.0 and v1.0.1 artifacts remain unchanged.
* Intermediate NumPy releases between the pinned 1.24.0 floor and each
  interpreter's latest compatible release are not individually tested.

## See also

* [GRADIENT_VALIDATION.md](GRADIENT_VALIDATION.md)
* [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)
* [COMPATIBILITY.md](COMPATIBILITY.md)
* [architecture.md](architecture.md)

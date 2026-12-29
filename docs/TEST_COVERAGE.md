# Test Coverage

This document summarises what the NeuralPy test suite covers, what was
verified independently during the audit, and where gaps remain. It is grounded
in `audit/BUG_AUDIT_REPORT.md`, `audit/TEST_COVERAGE_GAPS.md` and the evidence
files under `audit/evidence/`.

## The suite

* Tests live in `tests/` (16 files: 15 test modules plus `conftest.py`).
* Baseline before the audit's regression additions: **487 passed**; after the
  audit's regression tests were added: **720 passed**
  (`audit/BUG_AUDIT_REPORT.md`). The current working tree runs
  **792 passed** (`python -m pytest -q`, Python 3.14.4 / NumPy 2.5.5),
  reflecting the remediation regression/integration suites and five
  rebranding/legacy-format checks in `tests/test_rebranding.py`. The same 792
  tests pass on Python 3.9–3.14 in the verification matrix.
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
  `tests/test_integration_remediation.py`.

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
* Untested edge cases: empty batches, single-sample `BatchNorm`,
  non-contiguous / Fortran-order inputs, `float32` promotion, extreme logits
  (`±1e6`), NaN propagation, integer inputs to `Dense`/`MLP`.

## Environment verification and remaining gaps

* Python 3.9–3.14 runtime behaviour is verified: all 792 tests and all 8
  examples passed across the matrix (NumPy 2.0.2–2.6.0).
* The wheel and minimal sdist were built, passed `twine check`, and installed
  successfully in clean virtual environments.
* The declared lower NumPy bound `numpy>=1.24` was not independently exercised
  (the oldest version resolved in the matrix was 2.0.2 on Python 3.9).

## See also

* [GRADIENT_VALIDATION.md](GRADIENT_VALIDATION.md)
* [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)
* [COMPATIBILITY.md](COMPATIBILITY.md)
* [architecture.md](architecture.md)

# NumPyForge — Remediation Plan

This plan drives the fix-and-validate phase that follows the read-only audit
recorded in `BUG_AUDIT_REPORT.md`, `BUG_SUMMARY.md`, `TEST_COVERAGE_GAPS.md`
and `AUDIT_EXECUTION_LOG.md`. Those reports are **historical evidence and are
left unchanged**.

## 0. Safety / preservation

- The working tree contains **47 pre-existing modified `numpyforge/*.py` files**
  and an untracked `tests/test_audit_regressions.py` (a prior session's
  validation/hardening work). These are **preserved**; this remediation builds
  on top of them and never resets or reverts them.
- The original audit reports are not rewritten.
- Every file changed during remediation is recorded in
  `REMEDIATION_EXECUTION_LOG.md`.
- Fixes are small, local and independently verifiable. No architectural rewrite.

## 1. Defect inventory and intended fixes

| ID | Sev | Module | Intended fix | Regression test |
| --- | --- | --- | --- | --- |
| BUG-001 | MED | `numpyforge/moe/expert.py` | Pass the seeded generator to `Dropout`; add an explicit `rng=` parameter to `Expert`; ensure the global RNG is not consumed. | Two seeded `Expert`/`MoELayer` instances produce identical training-mode output; global RNG state unchanged. |
| BUG-002 | MED | `numpyforge/moe/expert.py` | Give every hidden layer its own activation instance (deep-copy a `Layer` spec); keep string specs. | `Expert`/`MoELayer` with a `Layer`-instance activation passes `grad_check_layer`; no broadcast error. |
| BUG-003 | MED | `numpyforge/layers/residual.py` | Serialise `norm=None` as `None` (not `"NoneType"`); keep string/`Module` handling. | `save_model`/`load_model` and `from_config` round-trip for `norm in {None, "batchnorm", "layernorm"}`. |
| BUG-004 | MED | `numpyforge/training/trainer.py`, `callbacks.py`, `early_stopping.py` | Pad skipped validation epochs with `NaN` so all history lists align; make `EarlyStopping`/`ModelCheckpoint`/`BestModelCheckpoint` ignore non-finite (not-computed) values. | `validation_freq in {1,2,3}` gives aligned list lengths; early stopping is not advanced on non-validation epochs. |
| BUG-005 | LOW | `numpyforge/core/operations.py` | Guard `softmax`/`log_softmax` against all-`-inf` rows (return zeros / `-inf`, no warning). | `softmax([[-inf,-inf]]) == 0`, `log_softmax == -inf`, no `RuntimeWarning`. |
| BUG-006 | LOW | `numpyforge/training/metrics.py` | Include `regularization_loss()` in `evaluate_predictions`'s `loss` (matching the README); expose `reg_loss`. | `evaluate` loss == `data_loss + aux_loss + reg_loss` for a regularized model. |
| BUG-007 | LOW | `numpyforge/core/gradients.py` | Detect non-smooth (kink) perturbations and exclude them from failures; report a `non_smooth` count. | ReLU MLP `grad_check_model` passes; a deliberately wrong gradient still fails. |
| BUG-008 | INFO | `numpyforge/core/model.py` | De-duplicate parameters across summary rows so row counts sum to the total. | Summary row sum == `count_params` for a model with a shared module. |
| BUG-009 | INFO | `numpyforge/profiling/memory.py`, `numpyforge/optimizers/*` | Add `Optimizer.state_slots`; use it so a stateless optimizer reports 0 bytes. | `estimate_training_memory` reports 0 optimizer bytes for plain SGD, non-zero for Adam. |

## 2. Implementation order

1. **BUG-005** (`operations.py`) — isolated, no dependents.
2. **BUG-003** (`residual.py`) — isolated.
3. **BUG-001 + BUG-002** (`expert.py`) — same file, do together.
4. **BUG-009** (`optimizers/*` + `profiling/memory.py`).
5. **BUG-008** (`core/model.py`).
6. **BUG-006** (`training/metrics.py`).
7. **BUG-004** (`training/trainer.py`, `callbacks.py`, `early_stopping.py`).
8. **BUG-007** (`core/gradients.py`) — largest change, do last.

After each fix: reproduce the failure (where still reproducible), apply the fix,
add the regression test, run the affected module tests, then the full suite.

## 3. Tests required

- `tests/test_remediation_regressions.py` — one or more tests per defect, each
  written to **fail on the pre-fix implementation** and pass after.
- Integration tests: MoE + dropout + seed; `validation_freq` + callbacks;
  serialization of `ResidualMLPBlock`; `evaluate` + regularization;
  gradient-check on ReLU models; summary with shared modules; memory estimates.
- Parallel/thread tests: concurrent `MoELayer` forward/backward, process-pool
  error propagation and cleanup.
- Numerical edge cases: `-inf`, `+inf`, `NaN`, extreme logits.

## 4. Unverified areas to investigate (Phase 4)

1. Python 3.9–3.13 compatibility — only 3.14.4 is installed; document the
   limitation and provide a CI matrix.
2. Wheel/sdist builds — `build` 1.6.1 is available; run `python -m build`,
   install the wheel in a clean venv, import from the installed package.
3. Benchmarks — inspect and run what is runnable; do **not** fabricate PyTorch
   comparisons (PyTorch is not installed).
4. Multiprocessing crashes/deadlocks/cleanup — add tests for worker exceptions
   and pool shutdown.
5. Thread races on shared `MoELayer` state — investigate and document.

## 5. Documentation deliverables (Phase 5)

Main docs (`README.md`, `GETTING_STARTED.md`, `USAGE_GUIDE.md`, `API_REFERENCE.md`,
`ARCHITECTURE.md`, `FEATURES.md`), mathematical docs (`docs/MATHEMATICAL_FOUNDATIONS.md`,
`docs/NEURAL_NETWORKS.md`, `docs/LAYERS.md`, `docs/ACTIVATIONS.md`,
`docs/LOSS_FUNCTIONS.md`, `docs/OPTIMIZERS.md`, `docs/BACKPROPAGATION.md`,
`docs/INITIALIZATION.md`, `docs/REGULARIZATION.md`), advanced-feature docs
(`docs/MOE_GUIDE.md`, `docs/ATTENTION_AND_TRANSFORMERS.md`, `docs/CNN_GUIDE.md`,
`docs/VAE_GUIDE.md`, `docs/TRAINING_GUIDE.md`,
`docs/CHECKPOINTS_AND_SERIALIZATION.md`, `docs/DATA_PIPELINE.md`,
`docs/PARALLEL_PROCESSING.md`, `docs/PROFILING_AND_BENCHMARKING.md`), developer
docs (`CONTRIBUTING.md`, `DEVELOPMENT_SETUP.md`, `docs/PROJECT_STRUCTURE.md`,
`docs/CODING_STANDARDS.md`, `docs/TESTING_GUIDE.md`, `docs/ADDING_NEW_LAYERS.md`,
`docs/ADDING_NEW_OPTIMIZERS.md`, `docs/DEBUGGING_GUIDE.md`), reliability docs
(`docs/NUMERICAL_STABILITY.md`, `docs/GRADIENT_VALIDATION.md`,
`docs/REPRODUCIBILITY.md`, `docs/THREAD_SAFETY.md`, `docs/KNOWN_LIMITATIONS.md`,
`docs/COMPATIBILITY.md`, `docs/TEST_COVERAGE.md`, `SECURITY.md`), and release
docs (`CHANGELOG.md`, `ROADMAP.md`, `CODE_OF_CONDUCT.md`,
`docs/RELEASE_GUIDE.md`, `docs/PACKAGING_AND_DISTRIBUTION.md`,
`docs/MIGRATION_GUIDE.md`, `docs/FAQ.md`).

The existing `LICENSE` (MIT) is inspected and **preserved**; no copyright
ownership or licensing terms are invented.

## 6. Quality checks (Phase 7)

- Full pytest run.
- `python -m compileall`.
- Example execution.
- Documentation link check (script).
- Wheel/sdist build + clean-venv install + import.
- Optional GitHub Actions workflow (`.github/workflows/ci.yml`) running the
  suite and packaging checks across the declared Python versions.

## 7. Final validation and reports (Phases 8–9)

Run the full suite, regression tests, integration tests, packaging checks and
documentation checks; confirm the original audit reports are unchanged and no
pre-existing user work was lost. Produce `REMEDIATION_REPORT.md`,
`POST_REMEDIATION_TEST_REPORT.md`, `DOCUMENTATION_REPORT.md`,
`RELEASE_READINESS_REPORT.md`, `REMEDIATION_EXECUTION_LOG.md`.

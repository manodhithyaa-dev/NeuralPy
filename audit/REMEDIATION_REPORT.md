# NumPyForge — Remediation Report

Date: 2026-12-29
Scope: all nine defects confirmed by `BUG_AUDIT_REPORT.md` / `BUG_SUMMARY.md`.
Plan followed: `REMEDIATION_PLAN.md`.
Working tree: built on top of the pre-existing uncommitted changes at HEAD
`0b6085f`; no pre-existing changes were reverted.

## Outcome

**9 of 9 confirmed bugs fixed**, each with regression tests that fail on the
reverted (pre-fix) source and pass on the fixed source. No critical or high
severity issues were found by the audit, and none were introduced.

| Metric | Result |
| --- | ---: |
| Bugs fixed | 9 / 9 |
| New remediation regression tests | 47 (all pass; 20 fail on pre-fix source) |
| New integration/robustness tests | 20 (all pass) |
| Full test-suite | 787 passed, 0 failed |
| Pre-existing user-modified source files preserved | 47 / 47 |
| Existing tests changed | 2 (both encoded the old ragged-History bug; see below) |

---

## Bug-by-bug remediation

### BUG-001 (MEDIUM) — `Expert`/`MoELayer` dropout was not seeded

- **Root cause:** `Expert.__init__` built `Dropout(dropout)` without forwarding
  its generator, so dropout drew from the process-global RNG; `Expert` also had
  no `rng=` parameter.
- **Fix (`numpyforge/moe/expert.py`):** added `rng=None` to `Expert.__init__`;
  resolves `rng = get_rng(seed) if seed is not None else rng` once, and passes
  `rng=rng` to every `Dropout` and `Dense`. Seeded experts/layers are
  reproducible and no longer consume the global RNG.
- **Regression tests:** `TestBug001ExpertRngPropagation` (5 tests, including
  seeded reproducibility, no global RNG consumption, explicit `rng=`).
- **Verification:** pre-fix run failed 4 of 5 (the fifth guards seed
  distinctness); fixed code gives identical MoE/expert outputs for equal seeds.

### BUG-002 (MEDIUM) — `Expert` shared one activation instance across hidden layers

- **Root cause:** `get_activation(spec)` returns a passed `Layer` instance
  unchanged, so every hidden layer held the same stateful activation object and
  its cached forward mask was overwritten.
- **Fix (`numpyforge/moe/expert.py`):** added `_fresh_activation(spec)` which
  `copy.deepcopy`s a `Layer` instance per hidden layer; string specs still go
  through `get_activation` (which creates a new instance per call). `Expert`
  now imports `copy` and accepts a `Module` activation.
- **Regression tests:** `TestBug002ActivationAliasing` (4 tests: independent
  activation instances, correct gradients with a Layer activation, backward
  runs, string activation still works).
- **Verification:** pre-fix failed 3 of 4; fixed code passes and a
  `grad_check_layer` of `MoELayer` with a Layer activation passes.

### BUG-003 (MEDIUM) — `ResidualMLPBlock(norm=None)` failed to round-trip

- **Root cause:** `norm_type` was computed as `type(norm).__name__` even for
  `None`, serialising `"NoneType"`; `from_config` then failed to resolve it.
- **Fix (`numpyforge/layers/residual.py`):** `norm_type` is `None` when
  `norm is None`; string specs are lower-cased, Module instances map to their
  class name as before.
- **Regression tests:** `TestBug003ResidualMLPBlockSerialization` (3 tests:
  config round-trip, `from_config` for each norm mode, Sequential save/load).
- **Verification:** pre-fix failed 3 of 3; fixed code passes for `None`,
  `"batchnorm"`, `"layernorm"`.

### BUG-004 (MEDIUM) — ragged `History` lists and stale/uninitialised validation monitors

- **Root cause:** `History.record` appended only keys present in `logs`, so
  validation keys had fewer entries than `history.epoch` when
  `validation_freq > 1`; callbacks read `values[-1]` (stale value or missing
  key) and raised on the first epochs.
- **Fix:**
  - `numpyforge/training/trainer.py`: `History.record` pads missing keys with
    `NaN` and back-fills newly appearing keys with `NaN`, keeping every list
    the same length as `epoch`. Added `Trainer.validation_active` (set once
    validation data is resolved in `train`).
  - `numpyforge/training/callbacks.py`: added `_validation_pending(trainer)`
    and `metric_improved` finite handling; `ModelCheckpoint` skips epochs before
    validation has produced a finite value.
  - `numpyforge/training/early_stopping.py`: skips pending validation epochs
    and non-finite monitored values without advancing patience.
  - `numpyforge/training/checkpoint.py`: `BestModelCheckpoint` applies the same
    pending/non-finite guards.
- **Regression tests:** `TestBug004HistoryAndCallbacks` (8 parametrized tests
  covering `validation_freq` 1/2/3 alignment, `NaN` placement, early-stopping
  patience, `ModelCheckpoint` with `validation_freq`, and that a genuinely
  missing monitor without validation still raises).
- **Verification:** pre-fix failed 3 of 8; fixed code passes. Existing
  `test_validation_freq` and `test_validation_freq_records_actual_validation_epochs`
  in `tests/test_training.py` asserted the old ragged length; they were updated
  to assert aligned NaN-padded lists (documented change, not a weakening:
  they now check the corrected contract more strictly).

### BUG-005 (LOW) — `softmax`/`log_softmax` returned `NaN` for all-`-inf` rows

- **Root cause:** `x - max(x)` produced `-inf - (-inf) = NaN`; `log_softmax`
  produced `NaN` and emitted a `RuntimeWarning`.
- **Fix (`numpyforge/core/operations.py`):** both functions replace a
  non-finite row max with `0` before shifting; `softmax` uses a guarded divide
  (`denom > 0`) returning zeros, and `log_softmax` returns `-inf` for such rows
  without warnings.
- **Regression tests:** `TestBug005SoftmaxAllNegInf` (4 tests: zeros,
  `-inf`, mixed rows still normalise, `Softmax` layer).
- **Verification:** pre-fix failed 3 of 4 (mixed rows passed both ways).

### BUG-006 (LOW) — `Model.evaluate` excluded L1/L2 regularization

- **Root cause:** `evaluate_predictions` computed `data_loss + aux_loss` and
  ignored `model.regularization_loss()`.
- **Fix (`numpyforge/training/metrics.py`):** total loss now includes
  `float(model.regularization_loss(add_grads=False))`; `evaluate` no longer
  mutates gradients. `Trainer.evaluate` shares this path.
- **Regression tests:** `TestBug006EvaluateIncludesRegularization` (3 tests).
- **Verification:** pre-fix failed 1 of 3; fixed code matches
  `data_loss + aux_loss + reg_loss` and equals the documented README claim.

### BUG-007 (LOW) — finite-difference gradient check false failures at ReLU kinks

- **Root cause:** central differences across a non-smooth point (ReLU
  pre-activation crossing zero between probe points) disagree with the analytic
  gradient at that kink, producing false failures.
- **Fix (`numpyforge/core/gradients.py`):**
  - `_central_difference(func, x, eps)` returns `(grad, jump, scale)` where
    `jump = |forward_diff - backward_diff|` and `scale` is the larger probe
    magnitude.
  - `_compare` treats a point as non-smooth when
    `jump[idx] > 1e-3 * scale[idx] + 1e-12` (empirically kink jump/scale ≈ 0.06,
    smooth ≈ O(eps)); it is counted in `non_smooth` and excluded from failures.
  - `grad_check_layer` / `grad_check_model` propagate `non_smooth` in reports;
    `format_grad_check` prints it.
  - Deliberately wrong gradients still fail (threshold ~0.001 relative jump vs.
    analytic-vs-numeric error from a broken backward pass, well above the
    relative tolerance 1e-5).
- **Regression tests:** `TestBug007GradientCheckKink` (4 tests: ReLU model
  passes, smooth activations pass with `non_smooth == 0`, wrong gradients still
  reported, layer check reports `non_smooth`).
- **Verification:** pre-fix failed 1 of 4; fixed code passes ReLU model check
  with `non_smooth=2` and still rejects the deliberately broken gradient.

### BUG-008 (INFO) — `Model.summary` double-counted shared parameters

- **Root cause:** per-row counts summed each module's `named_parameters()` (which
  includes nested/shared parameters) without de-duplication.
- **Fix (`numpyforge/core/model.py`):** a `counted` set of parameter `id`s
  accounts each parameter once across summary rows, matching `count_params()`
  in the footer.
- **Regression tests:** `TestBug008SummarySharedParameters` (2 tests).
- **Verification:** pre-fix failed 1 of 2; fixed rows sum to `count_params()`.

### BUG-009 (INFO) — `estimate_training_memory` over-reported stateless optimizer memory

- **Root cause:** default `optimizer_slots=2` was applied even for plain SGD.
- **Fix:**
  - `numpyforge/optimizers/base.py`: added `Optimizer.state_slots` property
    (default 0); overrides: `SGD` 1 if momentum != 0 else 0, `Adam`/`AdamW`
    3 if amsgrad else 2, `RMSProp` `1 + centered + (momentum > 0)`.
  - `numpyforge/profiling/memory.py`: `estimate_training_memory` signature now
    `optimizer_slots: int | None = None`; when `None`, uses
    `model.optimizer.state_slots` (falling back to 2 if no optimizer), with
    explicit override and validation preserved; docstring updated.
- **Regression tests:** `TestBug009OptimizerMemory` (7 parametrized tests:
  stateless SGD 0, Adam 2, explicit override, per-optimizer `state_slots`,
  actual allocated state used after a step).
- **Verification:** pre-fix failed 1 of 7; fixed plain SGD reports 0 optimizer
  bytes, Adam reports 2 slots.

---

## Investigation of the five unverified areas

1. **Python 3.9–3.13 compatibility** — only Python 3.14.4 is installed in this
   environment. No other interpreter could be executed. This is stated
   honestly in `README.md`, `USAGE_GUIDE.md`, `docs/COMPATIBILITY.md` and
   `audit/RELEASE_READINESS_REPORT.md`; a GitHub Actions matrix for
   3.9–3.14 was added at `.github/workflows/ci.yml`.
2. **Wheel/sdist builds** — `python -m build` produced
   `numpyforge-1.0.0.tar.gz` and `numpyforge-1.0.0-py3-none-any.whl`; the wheel
   was installed in a clean venv with no editable finder, imported and smoke
   tested; contents verified (`py.typed`, `LICENSE`, 78 package `.py` files;
   sdist contains 39 docs markdown files and 15 test files).
3. **Benchmarks** — `benchmarks/run_all.py` (from a scratch copy so recorded
   results were not overwritten) ran successfully; `bench_pytorch_baseline.py`
   printed "PyTorch is not installed ... baseline skipped" and exited 0. No
   PyTorch comparison numbers were invented.
4. **Multiprocessing crashes/deadlocks/cleanup** — new integration tests in
   `tests/test_integration_remediation.py` verify worker exception propagation,
   idempotent shutdown and `DataParallelRunner` error propagation. Existing
   `test_parallel.py` lifecycle tests also pass.
5. **Thread races on shared `MoELayer`** — `MoELayer` caches forward state on
   `self` (`_cache`, routing state), so a single instance is **not** safe for
   concurrent forward/backward from multiple threads. Separate instances are
   independent and a test verifies concurrent per-instance execution matches
   sequential output. The limitation is documented in README, USAGE_GUIDE and
   `docs/THREAD_SAFETY.md`; no lock was added (runtime overhead unjustified for
   a documented usage constraint).

## Other notes and decisions

- Original audit reports (`BUG_AUDIT_REPORT.md`, `BUG_SUMMARY.md`,
  `TEST_COVERAGE_GAPS.md`, `AUDIT_EXECUTION_LOG.md`) were not modified.
- Pre-existing uncommitted modifications to 47 `numpyforge/*.py` files and the
  pre-existing `tests/test_audit_regressions.py` were preserved.
- No commits were created; all changes remain in the working tree.
- Remediation touched 15 existing source files (on top of pre-existing edits):
  `core/operations.py`, `core/model.py`, `core/gradients.py`,
  `layers/residual.py`, `moe/expert.py`, `optimizers/base.py`,
  `optimizers/sgd.py`, `optimizers/adam.py`, `optimizers/rmsprop.py`,
  `profiling/memory.py`, `training/metrics.py`, `training/trainer.py`,
  `training/early_stopping.py`, `training/callbacks.py`,
  `training/checkpoint.py`.
- Full details of commands/results: `REMEDIATION_EXECUTION_LOG.md` and
  `POST_REMEDIATION_TEST_REPORT.md`.

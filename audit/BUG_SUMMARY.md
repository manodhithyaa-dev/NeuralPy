# NumPyForge — Bug Summary

Find-and-report audit of the current working tree. No source, test or config
file was modified. Full details in `BUG_AUDIT_REPORT.md`; evidence in
`AUDIT_EXECUTION_LOG.md`.

## Totals

| Metric | Count |
| --- | ---: |
| **Confirmed bugs** | **9** |
| Critical | 0 |
| High | 0 |
| Medium | 4 |
| Low | 3 |
| Info | 2 |
| Unverified concerns (not counted as bugs) | 5 |

## Confirmed bugs

| ID | Severity | Title | File |
| --- | --- | --- | --- |
| BUG-001 | MEDIUM | `Expert`/`MoELayer` dropout layers are not seeded (reproducibility broken) | `numpyforge/moe/expert.py:66` |
| BUG-002 | MEDIUM | `Expert` shares one activation instance across all hidden layers | `numpyforge/moe/expert.py:60-67` |
| BUG-003 | MEDIUM | `ResidualMLPBlock(norm=None)` cannot be serialized/reloaded | `numpyforge/layers/residual.py:113,162` |
| BUG-004 | MEDIUM | `History` per-key lists are ragged when `validation_freq > 1` | `numpyforge/training/trainer.py:35-39,303-310` |
| BUG-005 | LOW | `softmax`/`log_softmax` return NaN for an all-`-inf` row | `numpyforge/core/operations.py:20-36` |
| BUG-006 | LOW | `Model.evaluate` loss excludes regularization (contradicts README) | `numpyforge/training/metrics.py:303-308` |
| BUG-007 | LOW | `grad_check_*` produce false failures at ReLU kinks | `numpyforge/core/gradients.py` |
| BUG-008 | INFO | `Model.summary` double-counts shared parameters in its rows | `numpyforge/core/model.py:301-308` |
| BUG-009 | INFO | `estimate_training_memory` over-reports optimizer memory for stateless optimizers | `numpyforge/profiling/memory.py:117` |

## Bugs grouped by module

| Module | Bugs |
| --- | --- |
| `numpyforge.moe` (Expert / MoELayer) | BUG-001, BUG-002 |
| `numpyforge.layers` (residual / serialization) | BUG-003 |
| `numpyforge.training` (trainer / metrics) | BUG-004, BUG-006 |
| `numpyforge.core` (operations / gradients / model) | BUG-005, BUG-007, BUG-008 |
| `numpyforge.profiling` (memory) | BUG-009 |

## Severity rationale

- **MEDIUM** — breaks an important documented guarantee or produces materially
  incorrect results under a supported configuration:
  - BUG-001 breaks the documented `seed=` reproducibility guarantee for
    `Expert`/`MoELayer` with dropout.
  - BUG-002 silently produces incorrect gradients (or a crash) for a supported
    `activation=` input.
  - BUG-003 breaks save/load for a supported configuration.
  - BUG-004 produces inconsistent history structures and degrades early-stopping
    behaviour.
- **LOW** — incorrect behaviour in edge cases or documentation mismatches:
  BUG-005, BUG-006, BUG-007.
- **INFO** — cosmetic/planning inaccuracies: BUG-008, BUG-009.

## Unverified concerns

1. `BatchNorm(track_running_stats=False)` chunked `predict`/`evaluate` differ
   from full-batch (follows from documented semantics).
2. `Expert` accepts no explicit `rng` (only `seed`, which does not control dropout).
3. `from_config` re-initialises weights from the global RNG (non-deterministic);
   `load_model` is unaffected.
4. `EarlyStopping`/`ModelCheckpoint` read stale validation values when
   `validation_freq > 1` (folded into BUG-004).
5. `estimate_training_memory` excludes activation memory by design.

## Overall assessment

NumPyForge is a well-engineered, unusually well-tested NumPy framework. The
independent verification performed for this audit (finite-difference gradient
checks for every layer and architecture, closed-form checks of every loss and
optimizer update, MoE routing/dispatch/aux-loss gradient checks, sequential vs
thread vs process parity, serialization round-trips, scheduler/checkpoint
round-trips, data-split/scaler/encoder checks, and adversarial numerical tests)
found **no** errors in the core mathematics, gradient computations, optimizer
equations, MoE routing/dispatch, or parallel parity. The nine confirmed defects
are concentrated in peripheral areas (RNG seeding of MoE experts, config
serialization of one layer, history bookkeeping, and a few edge cases). No
critical or high-severity defect was found.

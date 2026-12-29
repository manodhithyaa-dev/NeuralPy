# NumPyForge — Test Coverage Gaps

This document records what the existing test-suite does **not** cover, what was
verified independently during this audit, and where further investigation is
warranted. It reflects the on-disk working tree (720 passing tests).

## 1. Untested / under-tested functions

| Function / class | Gap |
| --- | --- |
| `Expert` with `dropout > 0` | No test constructs two seeded experts and asserts identical training-mode output (BUG-001). |
| `Expert` / `MoELayer` with a `Layer`-instance `activation` | No test passes a non-string activation (BUG-002). |
| `ResidualMLPBlock` with `norm=None` | No config/serialization round-trip test (BUG-003). |
| `History` with `validation_freq > 1` | No test asserts aligned per-key list lengths (BUG-004). |
| `softmax` / `log_softmax` with all-`-inf` rows | No edge-case test (BUG-005). |
| `evaluate` with `l1`/`l2` configured | No test asserts whether regularization is included (BUG-006). |
| `grad_check_*` on ReLU networks with a near-zero pre-activation | No test documents/guards the kink limitation (BUG-007). |
| `Model.summary` with shared modules/parameters | No test asserts row-sum == total (BUG-008). |
| `estimate_training_memory` with a stateless optimizer | No test asserts `optimizer_state_bytes == 0` (BUG-009). |
| `BatchNorm(track_running_stats=False)` chunked predict/evaluate | No test asserts chunk-size independence (concern #1). |
| `Expert` explicit `rng` | No `rng` parameter exists (concern #2). |
| `from_config` determinism | No test asserts reproducibility of `from_config` (concern #3). |

## 2. Untested edge cases

- Empty batches: `predict`/`forward`/`Dense` on `(0, n)` inputs (verified by
  this audit to return empty outputs rather than raising — behaviour is
  undocumented and untested).
- Single-sample batches through `BatchNorm` (verified finite; untested).
- Non-contiguous / Fortran-order / transposed-view inputs (verified; untested).
- `float32` inputs (verified to be promoted to `float64`; untested).
- Extreme logits (`±1e6`) through `CrossEntropy`/`BinaryCrossEntropy` (verified
  finite; untested).
- NaN input propagation (verified to propagate; untested).
- Integer inputs to `Dense`/`MLP` (verified; untested).
- `softmax`/`log_softmax` with `-inf` (BUG-005).
- `train_test_split` with integer `test_size`/`val_size` equal to boundary
  values (partially covered by the prior audit's regression tests).
- `DataLoader` with `collate_fn` and with a non-`ArrayDataset` map-style dataset
  (partially covered).
- `Subset` with a boolean mask (covered by the prior audit).

## 3. Missing mathematical verification

The following were **independently** verified during this audit (the existing
suite does not check all of them against closed-form references):

- Every optimizer (`SGD` incl. momentum/Nesterov/dampening, `Adam` incl.
  AMSGrad/betas, `AdamW` decoupled decay, `RMSProp` incl. centered/momentum)
  against a hand-written reference over 5 steps — exact match.
- Every loss (`MSE`, `MAE`, `Huber`, `CrossEntropy` incl. label smoothing /
  class weights / ignore_index / soft targets, `BinaryCrossEntropy`) against
  closed-form values — exact match.
- `gate_grad_to_raw_grad`, `load_balancing_grad` against central finite
  differences — match to ~1e-10.
- Sparse vs dense MoE dispatch forward/backward parity — exact.
- MoE aux-loss influence on the router gradient — confirmed.
- VAE ELBO decomposition (`recon + beta*KL`) and full-model gradient check —
  match.
- Weight-initialiser statistics (`he`, `xavier`, `lecun`, `orthogonal`) against
  their theoretical standard deviations/limits — match.
- Confusion matrix / precision-recall-F1 / R² / binary accuracy against
  references — exact.

Gaps that remain:

- No independent check of `conv2d` against an explicit nested-loop reference
  (relies on finite differences, which were run for stride/dilation/groups).
- No independent check of `AvgPool2D`/`MaxPool2D` against a nested-loop
  reference (finite differences were run).
- No property-based tests (e.g. Hypothesis) anywhere.
- No check of `orthogonal` for `rows == cols` beyond the two cases tested.

## 4. Missing integration tests

- MoE + dropout + `seed=` reproducibility (BUG-001).
- `Expert`/`MoELayer` + non-string activation (BUG-002).
- `Sequential`/`load_model` containing `ResidualMLPBlock(norm=None)` (BUG-003).
- `validation_freq > 1` + `EarlyStopping`/`ModelCheckpoint`/`CSVLogger`
  interaction (BUG-004).
- Regularization + `evaluate` (BUG-006).
- `BatchNorm(track_running_stats=False)` + chunked `predict`/`evaluate`
  (concern #1).
- Pruning + `DataParallelRunner` (pruning masks on replicas are not synchronised
  by `_sync_replicas`, which only copies `state_dict` — masks are not part of
  `state_dict`; not tested).
- Quantization + `DataParallelRunner` / `InferenceParallel` (fake-quantized
  weights are copied via `state_dict`, so this is likely fine, but untested).
- Checkpoint + scheduler + callbacks + RNG state in a single resume (partially
  covered by the prior audit).

## 5. Missing concurrency tests

- `ExpertParallelExecutor` with `backend="thread"` and experts that carry
  buffers (BatchNorm) — the executor docstring warns buffer updates are not
  copied back; no test asserts the resulting divergence.
- `ExpertParallelExecutor` with `backend="process"` and experts with buffers —
  same.
- `DataParallelRunner` with `backend="thread"` and a model containing
  `BatchNorm` — running statistics are not synchronised; documented but not
  asserted numerically.
- Race conditions when the same `MoELayer` is used concurrently from multiple
  threads (the layer stores `_cache`/`last_routing` on `self`) — not tested.
- `MultiprocessingBackend` worker crash / exception propagation — not tested.
- `CheckpointManager` pruning under concurrent writers — not tested.

## 6. Existing tests that are insufficient

- `tests/test_moe.py` exercises MoE gradients with string activations only, so
  BUG-002 is invisible.
- `tests/test_audit_regressions.py` does not cover `Expert` dropout seeding,
  `ResidualMLPBlock(norm=None)`, `validation_freq > 1`, or `evaluate` +
  regularization.
- `tests/test_training.py` does not assert `History` list-length alignment.
- `tests/test_layers.py` does not test `softmax`/`log_softmax` with `-inf`.
- `tests/test_core.py` gradient checks use `seed`s that avoid ReLU kinks, so
  BUG-007 is invisible.
- `tests/test_profiling.py` does not assert `estimate_training_memory` values
  for a stateless optimizer.

## 7. Areas requiring further investigation

- **`Expert`/`MoELayer` RNG design** (BUG-001): decide whether `Expert` should
  accept `rng` and whether `MoELayer` should call `self.seed(...)` on its
  experts. Currently `MoELayer(seed=...)` is only reproducible for its router
  and expert *weights*, not for expert dropout.
- **`activation` API consistency** (BUG-002): `get_activation` accepts `Layer`
  instances, `MLP` rejects them, and `Expert` accepts-but-mishandles them.
- **`norm` config representation** (BUG-003): `ResidualMLPBlock` is the only
  layer that serialises `type(norm).__name__` instead of a normalised spec.
- **`validation_freq` semantics** (BUG-004): whether skipped validation epochs
  should be padded in `History`.
- **`evaluate` objective** (BUG-006): whether regularization should be included.
- **`grad_check` robustness** (BUG-007): whether to detect ReLU kinks.
- **`BatchNorm(track_running_stats=False)`** (concern #1): whether chunked
  evaluation should be documented as batch-size dependent.
- **Pruning + parallelism**: pruning masks are not part of `state_dict`, so
  `DataParallelRunner._sync_replicas` and `InferenceParallel` do not propagate
  masks to replicas. Worth a dedicated test.
- **Python 3.9–3.13 runtime behaviour**: only Python 3.14.4 was available; the
  `requires-python = ">=3.9"` claim is syntax-checkable but not runtime-verified.
- **Wheel/sdist build**: `python -m build` was not run (the `build` extra is not
  installed and no network installs were performed); `MANIFEST.in` and
  `SOURCES.txt` were inspected statically only.

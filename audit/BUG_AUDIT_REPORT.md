# NumPyForge — Bug Audit Report

**Audit type:** find-and-report only. No source file, test, or configuration was
modified. All reproduction scripts live under `/tmp/opencode/audit/` and the
reports under `audit/`.

**Repository state audited:** working tree at `/home/manodhithyaa/Downloads/neural_networks`
(the tree contains pre-existing uncommitted changes relative to `HEAD 0b6085f`;
see `AUDIT_EXECUTION_LOG.md` §0). All findings below were reproduced against the
on-disk source as it stands.

**Environment:** Linux x86_64, `.venv` Python 3.14.4, NumPy 2.5.5, pytest 9.2.0.

**Baseline:** `.venv/bin/python -m pytest -q` → **720 passed**. All 8 example
scripts run without error. The framework is, overall, in very good shape: every
layer, loss, optimizer, MoE routing/dispatch path, parallel backend and
serialization round-trip passed independent numerical verification (see
`AUDIT_EXECUTION_LOG.md`). The defects below are the exceptions.

---

## BUG-001 — `Expert`/`MoELayer` dropout layers are not seeded (reproducibility broken)

| Field | Value |
| --- | --- |
| **Bug ID** | BUG-001 |
| **Severity** | MEDIUM |
| **Affected module** | `numpyforge.moe` (Expert / MoELayer / build_expert_factory) |
| **File** | `numpyforge/moe/expert.py` |
| **Location** | `Expert.__init__`, line 66 (`layers.append(Dropout(dropout))`) |

### Description
`Expert.__init__` creates its `Dense` layers with the private generator derived
from `seed` (line 61/69) but creates the optional `Dropout` layer **without**
passing `rng`/`seed` (line 66). `Dropout` therefore falls back to the process
global RNG (`Module.rng` → `get_global_rng()`). Every other composite module in
the framework (`MLP`, `ResidualMLPBlock`, `TransformerBlock`, `MultiHeadAttention`,
`Autoencoder`, `VAE`, `CNN`, `ResNet`) passes `rng=rng` to its `Dropout` layers;
`Expert` is the sole exception.

Because `MoELayer` and `build_expert_factory` build their experts through
`Expert`, the same defect applies to `MoELayer(..., seed=..., dropout>0)`.

### Expected behaviour
Two `Expert` (or `MoELayer`) instances constructed with the same `seed` and
`dropout>0`, evaluated in training mode on the same input, must produce identical
outputs. The README states: *"Model/layer constructors accept `seed=` … Each
module owns its own RNG stream"* and *"Exact reproducibility is guaranteed for
sequential/fixed-seed single-process runs."*

### Actual behaviour
The two instances produce different outputs, and the layer silently consumes the
global RNG stream (so unrelated code changes the dropout masks). `SparseMoE` and
the other architectures are unaffected only because `Architecture._seed_rngs`
calls `model.seed(seed)`, which overwrites every submodule `_rng` — a standalone
`MoELayer`/`Expert` has no such call.

### Reproduction steps
```python
import numpy as np
from numpyforge.moe.expert import Expert
from numpyforge.moe import MoELayer
x = np.random.default_rng(0).normal(size=(16, 4))

e1 = Expert(4, 3, hidden_dims=(5,), dropout=0.3, seed=7); e1.train()
e2 = Expert(4, 3, hidden_dims=(5,), dropout=0.3, seed=7); e2.train()
print(np.max(np.abs(e1(x, training=True) - e2(x, training=True))))

m1 = MoELayer(4, 3, num_experts=3, hidden_dims=(5,), top_k=2, dropout=0.3, seed=7); m1.train()
m2 = MoELayer(4, 3, num_experts=3, hidden_dims=(5,), top_k=2, dropout=0.3, seed=7); m2.train()
print(np.max(np.abs(m1(x, training=True) - m2(x, training=True))))
```

### Reproduction test
`/tmp/opencode/audit/t22_repro.py`, `/tmp/opencode/audit/repro_all.py` ("Expert/MoELayer dropout" section).

### Observed output
```
Expert two instances same seed, max |diff| = 2.3633889977539466
MoELayer two instances same seed, max |diff| = 1.3608680115765353
  Expert dropout 'layers.2' _rng is None: True
```
(The `Expert`'s internal `Dropout` has `_rng is None`; `SparseMoE` with the same
seed gives diff `0.0`, and `e3.seed(7)` on one instance gives diff `0.0`.)

### Root cause
`numpyforge/moe/expert.py:66` — `Dropout(dropout)` is constructed without
`rng=rng` (and `Expert` has no `rng` parameter at all), so the layer uses the
global generator instead of the seeded module stream.

### Potential impact
Non-reproducible training/inference for MoE layers and experts that use dropout
when constructed directly (as documented in README §"Using `MoELayer` directly"),
and cross-contamination of RNG state between unrelated models.

---

## BUG-002 — `Expert` shares one activation instance across all hidden layers

| Field | Value |
| --- | --- |
| **Bug ID** | BUG-002 |
| **Severity** | MEDIUM |
| **Affected module** | `numpyforge.moe` (Expert / MoELayer) |
| **File** | `numpyforge/moe/expert.py` |
| **Location** | `Expert.__init__`, lines 60–67 (`act = get_activation(activation)` inside the loop) |

### Description
`get_activation(spec)` returns `spec` unchanged when `spec` is already a `Layer`
instance (`numpyforge/layers/activations.py:159-160`). `Expert.__init__` calls
`get_activation(activation)` once per hidden layer, so when a caller passes a
`Layer` instance (e.g. `ReLU()`), **the same instance is appended to every hidden
layer**. Stateful activations cache their forward mask on `self` (`ReLU.mask`,
`LeakyReLU.slope`, `Sigmoid.out`, …), so the later layers overwrite the earlier
layers' caches and the backward pass uses the wrong mask.

### Expected behaviour
Each hidden layer should own an independent activation instance (as happens when
`activation` is a string), or a `Layer` instance should be rejected with a clear
error.

### Actual behaviour
All hidden layers alias one activation object. Gradients are silently wrong; for
`MoELayer` the mismatched cached mask can raise a broadcast error.

### Reproduction steps
```python
import numpy as np, numpyforge as nf
from numpyforge.moe.expert import Expert
from numpyforge.moe import MoELayer
x = np.random.default_rng(0).normal(size=(8, 4))

e = Expert(4, 3, hidden_dims=(5, 5), activation=nf.ReLU(), seed=0)
acts = [m for _, m in e.named_modules() if isinstance(m, nf.ReLU)]
print(len(acts), len({id(a) for a in acts}))          # -> 2 1  (aliased)
print(nf.grad_check_layer(e, x, training=False)["passed"])   # -> False

ml = MoELayer(4, 3, num_experts=2, hidden_dims=(5, 5), top_k=1,
              activation=nf.ReLU(), seed=0)
ml(x, training=False); ml.backward(np.ones((8, 3)))   # -> ValueError
```

### Reproduction test
`/tmp/opencode/audit/t25_shared_act.py`.

### Observed output
```
Expert hidden ReLU instances: 2 unique ids: 1
[FAIL] Expert(shared ReLU) grad_check max_abs=3.67e+00
[OK] Expert(str relu) grad_check max_abs=4.12e-10
...
ValueError: operands could not be broadcast together with shapes (3,5) (5,5)
```

### Root cause
`get_activation` is a factory for strings but an identity function for `Layer`
instances, and `Expert` reuses its result across layers. (`MLP` avoids this by
requiring a string via `activation_name`; `Expert` does not.)

### Potential impact
Silent, materially incorrect gradients for any `Expert`/`MoELayer` configured
with a `Layer`-instance activation; hard crash for the same configuration under
`MoELayer`.

---

## BUG-003 — `ResidualMLPBlock(norm=None)` cannot be serialized/reloaded

| Field | Value |
| --- | --- |
| **Bug ID** | BUG-003 |
| **Severity** | MEDIUM |
| **Affected module** | `numpyforge.layers.residual` (serialization round-trip) |
| **File** | `numpyforge/layers/residual.py` |
| **Location** | `ResidualMLPBlock.__init__` line 113 (`self.norm_type = …`) and `ResidualMLPBlock.get_config` line 162 |

### Description
`ResidualMLPBlock` stores `self.norm_type = norm.strip().lower() if isinstance(norm, str) else type(norm).__name__`.
For `norm=None` this yields the string `"NoneType"`, which `get_config()` emits
verbatim. `resolve_norm("NoneType", …)` (called on reconstruction) does not
recognise it and raises. Any model that contains such a block (e.g. a
`Sequential`) therefore cannot be saved and reloaded with `save_model`/`load_model`.

### Expected behaviour
`layer_to_config(block)` → `layer_from_config(config)` should rebuild an
equivalent block; `norm=None` should round-trip to `None`.

### Actual behaviour
`load_model` raises `ValueError: Unknown normalization 'NoneType'`.

### Reproduction steps
```python
import numpy as np, numpyforge as nf, tempfile, os
m = nf.Sequential([nf.ResidualMLPBlock(4, norm=None, seed=0), nf.Dense(4, 2, seed=0)])
print(m.get_config()["layers"][0]["norm"])     # -> "NoneType"
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "m.npz"); m.save(p)
    nf.load_model(p)                            # -> ValueError
```

### Reproduction test
`/tmp/opencode/audit/t03_serialization.py`, `/tmp/opencode/audit/repro_all.py` ("ResidualMLPBlock(norm=None)" section).

### Observed output
```
get_config()[layers][0]['norm'] = NoneType
load_model: ValueError: Unknown normalization 'NoneType'. Use None, 'batchnorm' or 'layernorm'.
```
(The default `norm="layernorm"` round-trips correctly; only non-string norms fail.)

### Root cause
`get_config` serialises the runtime type name instead of the normalised
config value (`norm_config_value`), unlike `MLP`/`ResidualMLP` which store the
normalised string.

### Potential impact
Save/load and `from_config` fail for a valid, supported configuration
(`norm=None`); a `Layer`/`BatchNorm` instance is also reconstructed as a fresh
default instance (losing its constructor arguments, though weights are restored
from the state dict).

---

## BUG-004 — `History` per-key lists are ragged when `validation_freq > 1`

| Field | Value |
| --- | --- |
| **Bug ID** | BUG-004 |
| **Severity** | MEDIUM |
| **Affected module** | `numpyforge.training.trainer` |
| **File** | `numpyforge/training/trainer.py` |
| **Location** | `History.record` lines 35–39; `Trainer.train` lines 303–310 |

### Description
`History.record` appends a value for each *present* key only. When
`validation_freq > 1`, validation keys (`val_loss`, `val_accuracy`, …) are
recorded only on validation epochs, so their lists are shorter than the training
lists and than `history.epoch`. The README documents `history.history` as a
"dictionary of per-epoch lists", implying aligned lengths.

### Expected behaviour
All per-epoch lists should have the same length as `history.epoch` (e.g. by
padding skipped validation epochs with `NaN`/`None`, as Keras does).

### Actual behaviour
`len(history.history["val_loss"]) < len(history.history["loss"]) == len(history.epoch)`.

### Reproduction steps
```python
import numpy as np, numpyforge as nf
X = np.random.default_rng(0).normal(size=(40, 4)); y = np.random.default_rng(1).integers(0,3,40)
m = nf.MLP(4, 3, hidden_dims=(8,), loss="cross_entropy", optimizer="adam", seed=0)
h = m.fit(X, y, epochs=6, batch_size=8, val=(X, y), validation_freq=2, verbose=0, seed=0)
print(len(h), len(h.epoch), {k: len(v) for k, v in h.history.items()})
```

### Reproduction test
`/tmp/opencode/audit/t05_losses_training.py`, `/tmp/opencode/audit/repro_all.py` ("History ragged lists" section).

### Observed output
```
len(history) = 6 len(history.epoch) = 6
history lengths: {'loss': 6, 'data_loss': 6, 'lr': 6, 'time': 6,
                  'val_loss': 3, 'val_data_loss': 3, 'val_aux_loss': 3, 'val_accuracy': 3}
```

### Root cause
`record` uses `setdefault(key, []).append(value)` only for keys present in the
current epoch's `logs`.

### Potential impact
Downstream consumers that index `history.history[key][epoch]` (plotting, custom
analysis, `CSVLogger` column alignment) silently misalign. Additionally,
`EarlyStopping` and `ModelCheckpoint` read `trainer.history[monitor][-1]` every
epoch; on non-validation epochs this is the *stale* previous validation value,
so `EarlyStopping.wait` is incremented without a real comparison (effectively
halving the configured patience when `validation_freq > 1`).

---

## BUG-005 — `softmax` / `log_softmax` return NaN for an all-`-inf` row

| Field | Value |
| --- | --- |
| **Bug ID** | BUG-005 |
| **Severity** | LOW |
| **Affected module** | `numpyforge.core.operations` |
| **File** | `numpyforge/core/operations.py` |
| **Location** | `softmax` lines 20–27, `log_softmax` lines 30–36 |

### Description
The stabilisation `shifted = x - np.max(x, axis=…)` evaluates to `-inf - (-inf) = NaN`
when every element of a row is `-inf`. The result is an all-`NaN` row plus a
`RuntimeWarning`. `MultiHeadAttention` deliberately avoids the helper for masked
rows (it computes the softmax inline with `-np.inf` and a `where=` guard), but
the standalone `Softmax` layer and the `softmax()`/`log_softmax()` helpers do not.

### Expected behaviour
An all-masked / all-`-inf` row should yield all-zero probabilities (and `-inf`
log-probabilities) rather than `NaN`, or raise a clear error.

### Actual behaviour
`softmax([[-inf, -inf]]) == [[nan, nan]]`; `log_softmax` likewise.

### Reproduction steps
```python
import numpy as np, warnings
from numpyforge.core.operations import softmax, log_softmax
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    print(softmax(np.array([[-np.inf, -np.inf]])))
print(log_softmax(np.array([[-np.inf, -np.inf]])))
```

### Reproduction test
`/tmp/opencode/audit/t18_adversarial.py`, `/tmp/opencode/audit/repro_all.py` ("softmax/log_softmax" section).

### Observed output
```
softmax([[-inf,-inf]]) = [[nan nan]] warnings: ['invalid value encountered in subtract']
log_softmax([[-inf,-inf]]) = [[nan nan]]
```

### Root cause
Naive max-subtraction without a guard for a fully `-inf` row.

### Potential impact
NaN propagation if a user applies `Softmax` to a fully-masked score matrix, or
if a model produces `-inf` logits. Low likelihood in normal use.

---

## BUG-006 — `Model.evaluate` loss excludes regularization (contradicts README)

| Field | Value |
| --- | --- |
| **Bug ID** | BUG-006 |
| **Severity** | LOW |
| **Affected module** | `numpyforge.training.metrics` / `numpyforge.core.model` |
| **File** | `numpyforge/training/metrics.py` |
| **Location** | `evaluate_predictions` lines 303–308 (`total_loss = data_loss + aux_loss`) |

### Description
The README states that `evaluate(...)`'s returned `loss` "includes auxiliary
losses (for MoE/VAE) **and regularization**". `evaluate_predictions` computes
`total_loss = data_loss + aux_loss` and never adds `model.regularization_loss()`.

### Expected behaviour
Either `loss` includes the L1/L2 penalty (as documented), or the documentation
should say it does not.

### Actual behaviour
`loss == data_loss + aux_loss`; regularization is omitted.

### Reproduction steps
```python
import numpy as np, numpyforge as nf
X = np.random.default_rng(0).normal(size=(40,4)); y = np.random.default_rng(1).integers(0,3,40)
m = nf.MLP(4,3,hidden_dims=(8,),loss="cross_entropy",optimizer="adam",l2=0.5,seed=0)
print(m.evaluate(X,y,return_metrics=True))   # loss == data_loss
print(m.regularization_loss())               # non-zero, not included
```

### Reproduction test
`/tmp/opencode/audit/t05_losses_training.py`, `/tmp/opencode/audit/repro_all.py` ("evaluate() loss" section).

### Observed output
```
evaluate: {'loss': 1.14312, 'data_loss': 1.14312, 'aux_loss': 0.0, 'accuracy': 0.3}
regularization_loss() = 3.781177
```

### Root cause
`evaluate_predictions` omits `regularization_loss`, while `train_step` /
`loss_and_gradients` include it.

### Potential impact
Reported validation/test loss is not comparable to the training objective for
regularized models; documentation/implementation mismatch.

---

## BUG-007 — `grad_check_model` / `grad_check_layer` produce false failures at ReLU kinks

| Field | Value |
| --- | --- |
| **Bug ID** | BUG-007 |
| **Severity** | LOW |
| **Affected module** | `numpyforge.core.gradients` |
| **File** | `numpyforge/core/gradients.py` |
| **Location** | `grad_check_model` (lines 189–249), `grad_check_layer` (lines 91–186) |

### Description
The finite-difference check perturbs each parameter by `±eps`. If a ReLU
pre-activation lies within `eps` of zero, the perturbation crosses the
non-differentiable kink, so the numerical gradient is not the derivative of the
function the analytic backward used. The check then reports `passed=False` for a
**correct** backward pass. Smooth activations (`tanh`, `sigmoid`, `gelu`) pass.

### Expected behaviour
The documented gradient-checking utility should not report a false failure for a
correct ReLU network (e.g. by detecting/avoiding kinks, or by documenting the
limitation and requiring `activation`-smooth models).

### Actual behaviour
A simple `MLP(4, 4, hidden_dims=(6, 2), activation="relu", loss="mse")` fails
`grad_check_model` with `max_abs ≈ 2e-2`, while the identical model with
`activation="tanh"` passes with `max_abs ≈ 3e-10`.

### Reproduction steps
```python
import numpy as np, numpyforge as nf
X = np.random.default_rng(0).normal(size=(8,4))
print(nf.grad_check_model(nf.MLP(4,4,hidden_dims=(6,2),activation="relu",loss="mse",seed=0), X, X)["passed"])
print(nf.grad_check_model(nf.MLP(4,4,hidden_dims=(6,2),activation="tanh",loss="mse",seed=0), X, X)["passed"])
```

### Reproduction test
`/tmp/opencode/audit/t15_arch_grad.py`, `/tmp/opencode/audit/repro_all.py` ("grad_check ReLU kink" section).

### Observed output
```
ReLU MLP grad_check passed = False max_abs = 0.020205294640564753
tanh MLP grad_check passed = True  max_abs = 3.26088350766085e-10
```
(The ReLU model's pre-activations include a value exactly `0.0`.)

### Root cause
Central finite differences are not valid across a non-smooth point; the utility
does not guard against parameters whose perturbation flips a ReLU mask.

### Potential impact
Users verifying custom layers/models with ReLU can receive spurious failures and
mistakenly believe their gradients are wrong. This is a limitation of the
checking utility, **not** a bug in the layer backward passes (all layer/model
gradients verified correct with smooth activations and with the framework's own
analytic gradients).

---

## BUG-008 — `Model.summary` double-counts shared parameters in its rows

| Field | Value |
| --- | --- |
| **Bug ID** | BUG-008 |
| **Severity** | INFO |
| **Affected module** | `numpyforge.core.model` |
| **File** | `numpyforge/core/model.py` |
| **Location** | `Model.summary` lines 301–308 |

### Description
Each summary row counts `sum(p.size for _, p in module.named_parameters())`.
`named_parameters` deduplicates within a module but not across rows, so a module
referenced under two names (or a parameter shared between rows) is counted twice
in the row display. The `total` accumulator that would expose this is computed
and then never used; the footer uses `count_params()` (globally deduplicated).

### Expected behaviour
Row counts should sum to the reported total, or the duplicate should be flagged.

### Actual behaviour
Rows show `20 + 0 + 20 = 40` while the footer reports `Total params: 20`.

### Reproduction steps
```python
import numpyforge as nf
d = nf.Dense(4, 4, seed=0)
nf.Sequential([d, nf.ReLU(), d]).summary(print_fn=None)
```

### Reproduction test
`/tmp/opencode/audit/repro_all.py` ("summary double-count" section).

### Observed output
```
0 (Dense)   20
1 (ReLU)     0
2 (Dense)   20
Total params: 20
```

### Root cause
Per-row counting is not deduplicated against previously-seen parameters; the
`total` variable is dead code.

### Potential impact
Cosmetic/confusing summary output for models with shared modules or parameters.

---

## BUG-009 — `estimate_training_memory` over-reports optimizer memory for stateless optimizers

| Field | Value |
| --- | --- |
| **Bug ID** | BUG-009 |
| **Severity** | INFO |
| **Affected module** | `numpyforge.profiling.memory` |
| **File** | `numpyforge/profiling/memory.py` |
| **Location** | `estimate_training_memory` line 117 (`opt_bytes = actual_opt if actual_opt else estimated_opt`) |

### Description
`optimizer_state_memory` returns `0` for an optimizer that has allocated no state
arrays (e.g. plain `SGD` without momentum). The truthiness test `if actual_opt`
then treats `0` as "unavailable" and substitutes the slot-based estimate
(default `optimizer_slots=2`), over-reporting optimizer memory.

### Expected behaviour
When the optimizer has genuinely allocated no state, report `0` bytes (or use
the caller-supplied `optimizer_slots`), not the 2-slot default.

### Actual behaviour
Plain `SGD(lr=0.1)` is reported with `optimizer_state_bytes = 1072` and
`optimizer_bytes_source = "estimated(2 slots per trainable param)"`.

### Reproduction steps
```python
import numpyforge as nf
from numpyforge.profiling import estimate_training_memory
m = nf.MLP(4, 3, hidden_dims=(8,), loss="mse", optimizer=nf.SGD(lr=0.1), seed=0)
print(estimate_training_memory(m)["optimizer_state_bytes"],
      estimate_training_memory(m)["optimizer_bytes_source"])
```

### Reproduction test
`/tmp/opencode/audit/repro_all.py` ("estimate_training_memory" section).

### Observed output
```
SGD (no momentum) optimizer_state_bytes = 1072 source = estimated(2 slots per trainable param)
```

### Root cause
`actual_opt if actual_opt else estimated_opt` conflates "0 bytes" with "unknown".

### Potential impact
Memory estimates overstate optimizer memory for stateless optimizers; the value
is explicitly labelled `estimated`, so impact is limited to planning accuracy.

---

## Unverified concerns (not confirmed defects)

These were observed but are either documented design choices or could not be
classified as defects without further specification. They are listed for
completeness and **not** counted as bugs.

1. **`BatchNorm(track_running_stats=False)` chunked vs full inconsistency.**
   In eval mode this layer always uses batch statistics, so
   `model.predict(X, batch_size=k)` / `model.evaluate(..., batch_size=k)` differ
   from the full-batch result (observed max diff `1.30` for predictions,
   `0.107` for loss). This follows from the documented "batch statistics are
   always used, even in eval mode" semantics, but the chunk-size dependence is
   surprising. (`/tmp/opencode/audit/t26_bn_chunk.py`.)

2. **`Expert` has no `rng` parameter.** Only `seed` is accepted, and (per
   BUG-001) it does not control the dropout stream. There is no way to supply an
   explicit generator to an `Expert`.

3. **`from_config` is non-deterministic.** `get_config` does not include `seed`,
   so `type(model).from_config(model.get_config())` re-initialises weights from
   the global RNG. `load_model` is unaffected because it loads the state dict
   afterwards. (`/tmp/opencode/audit/t24_from_config.py`.)

4. **`EarlyStopping`/`ModelCheckpoint` with `validation_freq > 1`** compare stale
   validation values on non-validation epochs (folded into BUG-004).

5. **`estimate_training_memory` excludes activation memory** by design
   (documented).

---

## Notes on the pre-existing working-tree changes

The working tree contains uncommitted modifications relative to `HEAD 0b6085f`
(a prior audit's hardening/validation work plus `tests/test_audit_regressions.py`).
This audit treated the on-disk tree as authoritative. None of the defects above
were introduced by those changes except insofar as BUG-003/BUG-004/BUG-008/009
exist in both revisions. No source file was modified by this audit.

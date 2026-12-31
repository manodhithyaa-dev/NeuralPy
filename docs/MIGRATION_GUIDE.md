# Migration Guide

This guide helps you move from the original single-file implementation in
[`legacy/neural_network.py`](../legacy/neural_network.py) to the NeuralPy
package. The legacy files are kept untouched for reference and compatibility
testing; the installable library lives entirely under `neuralpy/`.

Companion documents: [README](../README.md#legacy-compatibility),
[architecture](architecture.md#legacy-compatibility-and-fixes),
[FAQ](FAQ.md) and the [CHANGELOG](../CHANGELOG.md).

## 1. The legacy API

The original library exposed a small, flat API:

```python
from neural_network import NeuralNetwork, Dense, ReLU, CrossEntropy, Adam

model = NeuralNetwork(
    [Dense(4, 32), ReLU(), Dense(32, 3, init="xavier")],
    loss=CrossEntropy(),
    optimizer=Adam(lr=0.005, weight_decay=1e-4),
)
model.load("iris_model.npz")
```

Layers stored their own `params`/`grads` dictionaries, a single module-global
RNG seeded with `42` drove every initialiser and dropout mask, and gradients
were overwritten on each backward pass.

## Rename note: migrating from the pre-release `numpyforge` package name

The project was renamed from NumPyForge to NeuralPy before its first public
release. The Python package directory and imports changed from `numpyforge` to
`neuralpy`; update imports and module paths accordingly:

```python
# before (pre-release name)
# import numpyforge as nf
# from numpyforge import MLP

# after
import neuralpy as nf
from neuralpy import MLP
```

No `numpyforge` compatibility package is shipped. Saved `.npz` model archives
and training checkpoints written under the old name still load: model archives
may retain `"format": "numpyforge"`, and checkpoints using
`"format": "numpyforge.checkpoint"` are accepted by
`load_training_checkpoint`. The public class/function API and numerical
behaviour are unchanged.

## 2. The NeuralPy API

NeuralPy keeps the layer-list constructor and adds an explicit, structured
model:

```python
from neuralpy import (
    Adam, CrossEntropy, Dense, Dropout, NeuralNetwork, ReLU,
)

model = NeuralNetwork(
    [
        Dense(4, 32), ReLU(),
        Dense(32, 64), ReLU(), Dropout(0.1),
        Dense(64, 32), ReLU(),
        Dense(32, 3, init="xavier"),
    ],
    loss=CrossEntropy(),
    optimizer=Adam(lr=0.005, weight_decay=1e-4),
)
model.load("legacy/iris_model.npz")     # maps legacy 0_W / 0_b / ... keys
```

Key differences:

- `NeuralNetwork(layers, loss=..., optimizer=...)` subclasses `Sequential`.
  When a `loss` is supplied without an optimizer it defaults to `Adam`, matching
  the original API; `NeuralNetwork(layers)` with no loss stays uncompiled.
- `Dense`, `ReLU`, `Dropout`, `CrossEntropy`, `Adam` and friends are re-exported
  from the top-level `neuralpy` package and from their sub-packages.
- Layers expose `Parameter` objects (with `.data`, `.grad`, `.decay`, masks)
  instead of raw `params`/`grads` dicts; the legacy `params`/`grads` views are
  still available on the `Layer` base class.
- Each module owns its own RNG stream. Pass `seed=` (or `rng=`) to constructors
  and `fit(..., seed=...)` for batch shuffling. `neuralpy.set_seed(seed)`
  resets the global helper used when no explicit RNG is given.

## 3. Loading a legacy checkpoint

Legacy archives are plain `.npz` files with keys such as `<idx>_W`, `<idx>_b`,
`<idx>_gamma`, `<idx>_beta`, `<idx>_mean` and `<idx>_var`. Build the matching
model and call `.load(...)`:

```python
model.load("legacy/iris_model.npz")
```

`model.load(path)` and `load_model_weights(model, path)` map those keys onto the
new module tree; shape mismatches and unexpected keys raise clear errors.
`neuralpy.load_model("legacy/iris_model.npz")` intentionally raises
`ValueError` because legacy files contain no architecture metadata — reconstruct
the model first.

The saved Iris checkpoint reproduces the original logits exactly
(`max diff 0.0`); see `examples/iris_legacy.py`.

## 4. `predict` still returns raw logits

The legacy `predict` returned raw outputs, and NeuralPy preserves that
behaviour: `model.predict(X)` returns raw logits and never applies softmax
implicitly. Classification losses (`CrossEntropy`, `BinaryCrossEntropy`) also
take raw logits, so do not insert `Softmax`/`Sigmoid` before them.

## 5. Optimizer weight-decay semantics changed

This is the most important behavioural change.

- **Legacy `Adam(weight_decay=...)`** applied *decoupled* decay, and only to
  arrays literally named `"W"`. Biases, BatchNorm scales and embeddings were
  never decayed.
- **NeuralPy `Adam`** applies coupled L2 weight decay (through the gradients)
  to every parameter whose `decay` flag is `True` (weights default to `True`;
  biases, norm scales and embeddings are configured appropriately).
- **Use `AdamW`** when you want *decoupled* decay, which is the closest match to
  the legacy behaviour: `AdamW(lr=0.005, weight_decay=1e-4)`.

`SGD` and `RMSProp` likewise apply weight decay to `decay=True` parameters.

## 6. Behaviour changes from the 1.0.0 remediation

These were fixed in the 1.0.0 remediation session (see the
[CHANGELOG](../CHANGELOG.md)); they may change numbers you previously recorded.

- **`Model.evaluate` includes regularization.** The returned `loss` is now
  `data_loss + aux_loss + reg_loss`, matching the training objective. Previously
  regularization was omitted, so reported validation/test losses for L1/L2
  models will be slightly higher and consistent with training.
- **`History` lists are NaN-padded.** Every per-epoch list now has the same
  length as `history.epoch`; epochs skipped by `validation_freq > 1` are padded
  with `NaN`. `EarlyStopping`, `ModelCheckpoint` and `BestModelCheckpoint` skip
  non-validation epochs instead of comparing stale values, and no longer crash
  before the first validation result.
- **`estimate_training_memory` `optimizer_slots` defaults to `None`.** The slot
  count is now resolved from `model.optimizer.state_slots` (plain `SGD` reports
  `0` optimizer bytes; Adam reports 2, AdamW/AMSGrad 3, RMSProp 1–3). Pass an
  explicit integer to override.

### Behaviour changes in the 1.0.1 patch

These changes were made in the final remediation pass and are documented in
the [CHANGELOG](../CHANGELOG.md); `v1.0.0` artifacts are unchanged.

- **`softmax`/`log_softmax` with non-finite values.** A row containing `NaN`
  or `+inf` now returns all `NaN` from both helpers (and the `Softmax` layer)
  instead of leaving `NaN` only at the offending entry. All-`-inf` rows still
  return zeros / `-inf`. Extremely wide finite rows saturate probabilities to
  `0`/`-inf` without an overflow `RuntimeWarning`.
- **`BinaryAccuracy(threshold=...)` is stricter.** Non-numeric, boolean,
  out-of-range or non-finite thresholds raise `TypeError`/`ValueError` at
  construction.
- **`ModuleList` indexing is stricter.** Non-integer indices raise `TypeError`
  and out-of-range integers raise `IndexError` consistently.
- **End-of-training restore precedence.** Weight/buffer changes made by any
  callback during `on_train_end` (custom restoration or mutation) now take
  precedence over the Trainer's `restore_best_weights` restore; callbacks run
  in registration order and the last writer wins. `EarlyStopping` restoration
  ownership and its `min_delta`-aware best state are preserved.

### Performance changes in the 1.0.2 patch

`1.0.2` is a performance release with no public API, signature, return-type or
serialization-format changes. Numerical results are preserved within normal
floating-point rounding/order tolerance; the core arithmetic remains NumPy CPU
and deterministic seeded behavior is unchanged.

- Dense, activation, loss, optimizer and MoE hot paths use fused, in-place or
  cache-blocked NumPy operations. Optimizer chunks preserve update order and
  state dictionaries.
- `evaluate_predictions` streams supported classification metrics
  (`Accuracy`/`BinaryAccuracy`) instead of materializing all predictions.
  Custom/regression metrics still receive full concatenated predictions, and
  duplicate metric names, `return_dict=False`, error validation and mode
  restoration are unchanged.
- See [`CHANGELOG.md`](../CHANGELOG.md) and [`docs/benchmarks.md`](benchmarks.md)
  for measured speedups, memory reductions and the reproducible benchmark
  harness.

## 7. Other differences worth knowing

- **Gradients accumulate.** `backward` adds into `Parameter.grad`; call
  `model.zero_grad()` before a manual backward pass. `train_step` and `Trainer`
  do this for you. The legacy code overwrote gradients each step.
- **Serialization is self-describing.** NeuralPy `.npz` archives carry JSON
  `__meta__` metadata, `state/<name>` arrays, `mask/<name>` pruning masks and
  `opt/<name>/<field>` optimizer state. There is no pickle.
- **`fit` takes NumPy arrays**, not a `DataLoader`. Use a manual loop with
  `model.train_step(xb, yb)` for `DataLoader` batches. `fit` returns a `History`
  object that behaves like the legacy list of per-epoch losses and also exposes
  `.history`, `.epoch`, `.best` and `.best_epoch`.

## 8. Checklist

1. Replace `from neural_network import ...` with `from neuralpy import ...`.
2. Keep `NeuralNetwork(layers, loss=..., optimizer=...)`; add `seed=` for
   reproducibility.
3. Replace `model.load("iris_model.npz")` with
   `model.load("legacy/iris_model.npz")`.
4. Switch `Adam(weight_decay=...)` to `AdamW(...)` if you relied on decoupled
   decay, and re-baseline recorded `evaluate` losses and history arrays in light
   of the behaviour changes in section 6.

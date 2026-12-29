# Migration Guide

This guide helps you move from the original single-file implementation in
[`legacy/neural_network.py`](../legacy/neural_network.py) to the NumPyForge
package. The legacy files are kept untouched for reference and compatibility
testing; the installable library lives entirely under `numpyforge/`.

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

## 2. The NumPyForge API

NumPyForge keeps the layer-list constructor and adds an explicit, structured
model:

```python
from numpyforge import (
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
  from the top-level `numpyforge` package and from their sub-packages.
- Layers expose `Parameter` objects (with `.data`, `.grad`, `.decay`, masks)
  instead of raw `params`/`grads` dicts; the legacy `params`/`grads` views are
  still available on the `Layer` base class.
- Each module owns its own RNG stream. Pass `seed=` (or `rng=`) to constructors
  and `fit(..., seed=...)` for batch shuffling. `numpyforge.set_seed(seed)`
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
`numpyforge.load_model("legacy/iris_model.npz")` intentionally raises
`ValueError` because legacy files contain no architecture metadata — reconstruct
the model first.

The saved Iris checkpoint reproduces the original logits exactly
(`max diff 0.0`); see `examples/iris_legacy.py`.

## 4. `predict` still returns raw logits

The legacy `predict` returned raw outputs, and NumPyForge preserves that
behaviour: `model.predict(X)` returns raw logits and never applies softmax
implicitly. Classification losses (`CrossEntropy`, `BinaryCrossEntropy`) also
take raw logits, so do not insert `Softmax`/`Sigmoid` before them.

## 5. Optimizer weight-decay semantics changed

This is the most important behavioural change.

- **Legacy `Adam(weight_decay=...)`** applied *decoupled* decay, and only to
  arrays literally named `"W"`. Biases, BatchNorm scales and embeddings were
  never decayed.
- **NumPyForge `Adam`** applies coupled L2 weight decay (through the gradients)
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

## 7. Other differences worth knowing

- **Gradients accumulate.** `backward` adds into `Parameter.grad`; call
  `model.zero_grad()` before a manual backward pass. `train_step` and `Trainer`
  do this for you. The legacy code overwrote gradients each step.
- **Serialization is self-describing.** NumPyForge `.npz` archives carry JSON
  `__meta__` metadata, `state/<name>` arrays, `mask/<name>` pruning masks and
  `opt/<name>/<field>` optimizer state. There is no pickle.
- **`fit` takes NumPy arrays**, not a `DataLoader`. Use a manual loop with
  `model.train_step(xb, yb)` for `DataLoader` batches. `fit` returns a `History`
  object that behaves like the legacy list of per-epoch losses and also exposes
  `.history`, `.epoch`, `.best` and `.best_epoch`.

## 8. Checklist

1. Replace `from neural_network import ...` with `from numpyforge import ...`.
2. Keep `NeuralNetwork(layers, loss=..., optimizer=...)`; add `seed=` for
   reproducibility.
3. Replace `model.load("iris_model.npz")` with
   `model.load("legacy/iris_model.npz")`.
4. Switch `Adam(weight_decay=...)` to `AdamW(...)` if you relied on decoupled
   decay, and re-baseline recorded `evaluate` losses and history arrays in light
   of the behaviour changes in section 6.

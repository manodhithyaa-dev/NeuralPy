# Checkpoints and Serialization

NeuralPy saves models and training state as **`.npz` archives** — standard
NumPy archives containing arrays plus a JSON metadata string. **No pickle is
used**, and non-`.npz` extensions are rejected.

```python
import numpy as np
import neuralpy as nf
```

## Archive layout

| Key | Content |
| --- | --- |
| `__meta__` | JSON string: format, model class/config, loss, optimizer, l1/l2. |
| `state/<name>` | Parameter or buffer array (dotted module path, e.g. `layers.0.W`). |
| `mask/<name>` | Boolean pruning mask for parameters that have one. |
| `opt/<name>/<field>` | Optimizer state arrays/scalars (e.g. Adam moments). |

`save_model` writes `state/`, `mask/`, `opt/` and `__meta__`. A training
checkpoint additionally stores the epoch, history, scheduler state, scalar
callback state and RNG state inside `__meta__` (with
`"format": "neuralpy.checkpoint"`).

## Model save / load

```python
model.save("model.npz")                       # metadata + weights + optimizer state
model.export("weights.npz", include_optimizer=False)   # alias of save()

restored = nf.load_model("model.npz")         # rebuild class + config + weights
restored.predict(X_test)

# Load into an existing instance (legacy archives supported):
model.load("weights.npz", strict=True, load_optimizer=True)
nf.load_model_weights(model, "weights.npz", strict=True, load_optimizer=True)
```

- `save_model(model, path, include_optimizer=True)` returns the actual path
  written (`.npz` is appended when no suffix is given).
- `load_model(path, strict=True)` reconstructs the class from `__meta__` via
  `from_config` and recompiles the saved loss/optimizer. It raises `ValueError`
  when metadata is missing — construct the model manually and call
  `load_model_weights` in that case.
- `load_model_weights(model, path, strict=True, load_optimizer=True)` loads
  into an existing instance and validates every key, shape, pruning mask and
  optimizer field **before** mutating anything, so a failed load leaves the
  model unchanged.
- `load_model_weights` also accepts the legacy `legacy/neural_network.py`
  format (`<idx>_W`, `<idx>_b`, `<idx>_gamma`, `<idx>_beta`, `<idx>_mean`,
  `<idx>_var`).
- Pruning masks stored in the archive are authoritative: parameters with a
  stored mask receive it and are re-zeroed; masks on parameters absent from the
  archive are cleared.

## Training checkpoints

```python
trainer.save_checkpoint("checkpoint.npz")     # full training state
state = trainer.load_checkpoint("checkpoint.npz", load_optimizer=True)
print(state["epoch"], state["callbacks_restored"])
```

`Trainer.save_checkpoint(path)` writes model weights/config, optimizer state,
scheduler state, scalar callback state, the training history, the trainer RNG
state and the epoch. `Trainer.load_checkpoint(path, load_optimizer=True)`
restores all of that, updates `trainer.epoch` and rebuilds `trainer.history`,
and returns a dict with keys `epoch`, `history`, `extra`, `meta` and
`callbacks_restored`.

The module-level functions mirror this:

```python
nf.save_training_checkpoint(
    path, model, optimizer=None, scheduler=None, epoch=0,
    history=None, callbacks=None, rng=None, extra=None, include_optimizer=True,
)
state = nf.load_training_checkpoint(
    path, model, optimizer=None, scheduler=None, callbacks=None,
    load_optimizer=True, rng=None, strict=True,
)
```

Callbacks are restored **by position and type**: a callback receives state only
if a callback with the same class name sits at the same index. `EarlyStopping`,
`ModelCheckpoint` and `BestModelCheckpoint` implement
`get_checkpoint_state`/`set_checkpoint_state` for their scalar bookkeeping.

## `CheckpointManager`

```python
trainer = nf.Trainer(
    model, epochs=50, batch_size=32, validation_data=(X_val, y_val),
    checkpoint_dir="checkpoints", checkpoint_every=5, seed=0,
)
history = trainer.train(X_train, y_train)
```

`CheckpointManager(directory, every=1, max_to_keep=3, prefix="checkpoint")` is
a `Callback` that saves `<directory>/checkpoint-{epoch:04d}.npz` every `every`
epochs and prunes old epoch files, keeping at most `max_to_keep` (the latest is
always kept). `Trainer(checkpoint_dir=..., checkpoint_every=...)` appends one
automatically.

Resume with `Trainer(..., resume_from="checkpoints/checkpoint-0050.npz")`; the
trainer loads it at the start of `train` and runs the configured `epochs` as
additional epochs starting from the saved epoch (`start_epoch + epochs` total),
restoring the saved history.

## `BestModelCheckpoint`

```python
cb = nf.BestModelCheckpoint("best.npz", monitor="val_loss", mode="auto", min_delta=0.0)
model.fit(X_train, y_train, epochs=100, val=(X_val, y_val), callbacks=[cb])
```

Saves a **full training checkpoint** whenever `monitor` improves. It skips
epochs where the monitored value is non-finite (e.g. `validation_freq > 1`).

## Config round-tripping

```python
config = model.get_config()
rebuilt = type(model).from_config(config)
```

`Architecture` subclasses and `Sequential`/`NeuralNetwork` implement
`get_config`/`from_config`. Layers round-trip through `layer_to_config` /
`layer_from_config` / `layers_from_config`.

## See also

- [Training Guide](TRAINING_GUIDE.md)
- [Data Pipeline](DATA_PIPELINE.md)
- [Parallel Processing](PARALLEL_PROCESSING.md)
- [Serialization format](architecture.md)

# Training Guide

NeuralPy trains models with mini-batches through a single reusable
`Trainer`. `Model.fit(...)` is a thin wrapper that constructs a `Trainer` and
calls `trainer.train(X, y)`.

```python
import numpy as np
import neuralpy as nf
```

## `Model.fit`

```python
history = model.fit(
    X_train, y_train,          # plain arrays (not a DataLoader)
    epochs=100,
    batch_size=32,
    val=(X_val, y_val),        # or use validation_split=0.1
    log_every=10,
    validation_split=0.0,
    shuffle=True,
    callbacks=None,
    scheduler=None,
    early_stopping=None,
    clipnorm=None,
    clipvalue=None,
    gradient_accumulation_steps=1,
    seed=None,
    verbose=1,
    restore_best_weights=True,
    validation_freq=1,
    parallel=None,
)
```

- **`fit` takes arrays, not a `DataLoader`.** Pass `X`/`y` as NumPy arrays;
  the trainer shuffles and slices them into mini-batches itself. (Use
  `DataLoader` when you want to iterate batches manually — see
  [Data Pipeline](DATA_PIPELINE.md).)
- `val=(X_val, y_val)` or `validation_split` (fraction in `[0, 1)`), not both.
  Self-supervised models (`Autoencoder`, `VAE`) accept `y=None`.
- `parallel` may be a `DataParallelRunner` wrapping the same model instance
  (see [Parallel Processing](PARALLEL_PROCESSING.md)).

## `Trainer`

```python
trainer = nf.Trainer(
    model,
    optimizer=None, loss=None,             # optional recompile
    epochs=100, batch_size=32, shuffle=True,
    validation_data=(X_val, y_val),
    validation_split=0.0,
    validation_freq=1,
    callbacks=None, scheduler=None, early_stopping=None,
    clip_norm=None, clip_value=None,
    gradient_accumulation_steps=1,
    seed=None, verbose=1, log_every=10,
    restore_best_weights=True,
    checkpoint_dir=None, checkpoint_every=1, resume_from=None,
    l1=None, l2=None, parallel=None,
)
history = trainer.train(X_train, y_train)
```

The model must be compiled (`model.compile(...)` or pass `optimizer`/`loss` to
the `Trainer`); otherwise `train` raises `RuntimeError`.

### Gradient accumulation

With `gradient_accumulation_steps=k`, batches are grouped into groups of up to
`k`, gradients are accumulated across the group, and the optimizer steps **once
per group**. Each batch's loss and gradients are weighted by
`len(batch) / group_size`, so the effective batch size is
`batch_size * gradient_accumulation_steps` and the accumulated gradient matches
a single large batch.

### Gradient clipping

- `clip_norm` → `clip_grad_norm_(params, clip_norm)` (global-norm clipping).
- `clip_value` → `clip_grad_value_(params, clip_value)` (per-element clipping).

Both are applied after the group's backward passes and before the optimizer
step. `Model.fit` accepts `clipnorm`/`clipvalue` and forwards them to the
`Trainer` arguments `clip_norm`/`clip_value`.

### Validation frequency

`validation_freq=k` runs validation every `k` epochs. On non-validation epochs
the `val_*` keys are absent from that epoch's logs, and `History` **pads the
missing entries with `NaN`** so every list in `history.history` has the same
length as `history.epoch`. Callbacks that monitor a `val_*` key skip
non-validation epochs instead of raising "monitor not found".

## `History`

`train` returns a `History`, which behaves like the list of per-epoch training
losses while also exposing:

| Attribute | Meaning |
| --- | --- |
| `history` | dict of metric-name → list (all lists length `len(epoch)`) |
| `epoch` | list of epoch numbers |
| `best` / `best_epoch` | best validation loss and its epoch (when validation ran) |
| `stopped_epoch` | epoch at which early stopping fired, if any |

```python
print(history[-1])                 # last epoch's training loss
print(history.history.keys())      # loss, data_loss, lr, time, val_loss, ...
print(history.best, history.best_epoch)
```

## Callbacks

```python
from neuralpy import (
    Callback, LambdaCallback, ModelCheckpoint, CSVLogger,
    BatchProgressCallback, CheckpointManager, BestModelCheckpoint, EarlyStopping,
)
```

- `Callback` — base class with optional hooks `on_train_begin`,
  `on_epoch_begin`, `on_batch_end(trainer, logs)`, `on_epoch_end`,
  `on_train_end`.
- `LambdaCallback(on_train_begin=..., on_epoch_begin=..., on_batch_end=...,
  on_epoch_end=..., on_train_end=...)`.
- `ModelCheckpoint(filepath, monitor="val_loss", mode="auto",
  save_best_only=True, min_delta=0.0, verbose=0)` — saves the model archive on
  improvement; `{epoch}` and `{<monitor>}` placeholders are formatted.
- `CSVLogger(filename, separator=",", append=False)`.
- `BatchProgressCallback(print_every=50)`.
- `CheckpointManager` / `BestModelCheckpoint` — see
  [Checkpoints and Serialization](CHECKPOINTS_AND_SERIALIZATION.md).

`ModelCheckpoint` and `EarlyStopping` skip epochs where the monitored metric is
non-finite (e.g. a `val_*` key on a non-validation epoch).

## Schedulers

```python
from neuralpy import StepLR, ExponentialLR, CosineAnnealingLR, ReduceLROnPlateau, WarmupLR

scheduler = StepLR(model.optimizer, step_size=10, gamma=0.5)
history = model.fit(X_train, y_train, epochs=50, val=(X_val, y_val), scheduler=scheduler)
```

- `StepLR(optimizer, step_size, gamma=0.1)`, `ExponentialLR(optimizer, gamma)`,
  `CosineAnnealingLR(optimizer, T_max, eta_min=0.0)`,
  `WarmupLR(optimizer, warmup_epochs, start_factor=0.0, after=None)`.
- `ReduceLROnPlateau(optimizer, factor=0.1, patience=10, min_delta=1e-4,
  mode="min", cooldown=0, min_lr=0.0, threshold=None)` is stepped with the
  validation metric. It **requires validation data and `validation_freq=1`**;
  otherwise `Trainer.train` raises `ValueError`.

## Early stopping

```python
es = nf.EarlyStopping(monitor="val_loss", patience=8, min_delta=0.0,
                      mode="auto", restore_best_weights=True, baseline=None)
history = model.fit(X_train, y_train, epochs=200, val=(X_val, y_val), early_stopping=es)
```

`early_stopping=True` builds a default `EarlyStopping` monitoring `val_loss`
when validation is configured, else `loss`. Non-finite monitored values do not
advance the patience counter.

### End-of-training restoration precedence

`on_train_end` callbacks run in registration order. Any callback that changes
the model's parameters/buffers in `on_train_end` (for example restoring a
saved state or modifying weights) takes precedence: the Trainer compares the
model state before and after `on_train_end` and skips its own
`restore_best_weights` restore. With multiple callbacks, the last registered
callback that writes weights wins. An `EarlyStopping` with
`restore_best_weights=True` and captured best weights also owns restoration,
even if its load is a no-op. Only when no callback changed state and no
`EarlyStopping` owns restoration does the Trainer restore its best
validation-loss state (when `validation_freq == 1` and validation ran). A
callback can also opt out explicitly with `trainer.restore_best_weights =
False`. Without validation or a captured best state the Trainer does not
restore, but callbacks still run. If an `on_train_end` callback raises, the
exception propagates and the Trainer does not restore.

## See also

- [Checkpoints and Serialization](CHECKPOINTS_AND_SERIALIZATION.md)
- [Data Pipeline](DATA_PIPELINE.md)
- [Parallel Processing](PARALLEL_PROCESSING.md)
- [Profiling and Benchmarking](PROFILING_AND_BENCHMARKING.md)
- [User guides](guides.md)

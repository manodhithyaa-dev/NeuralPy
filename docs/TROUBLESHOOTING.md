# Troubleshooting and FAQ

This page helps diagnose common problems quickly. For deeper explanations see
the [FAQ](FAQ.md), [Debugging Guide](DEBUGGING_GUIDE.md),
[Known limitations](KNOWN_LIMITATIONS.md), and [USAGE_GUIDE](../USAGE_GUIDE.md#22-troubleshooting-and-faq).
If you suspect a bug, check [Known limitations](KNOWN_LIMITATIONS.md) first and
then open an issue with a minimal reproduction and environment details.

---

## Quick symptom index

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `ModuleNotFoundError: No module named 'neuralpy'` | Wrong interpreter/environment, or package not installed | Activate the venv, run `python -m pip show neuralpy-framework`, install with `pip install -e .` or the TestPyPI command in [Installation](INSTALLATION.md). |
| `No matching distribution found for neuralpy-framework==2.0.0rc1` | Querying production PyPI, where 2.0.0rc1 is not published | Use the TestPyPI index flags in [Installation](INSTALLATION.md). |
| `RuntimeError: Model must be compiled before training` | `Sequential(layers)` with no optimizer/loss | Call `model.compile(optimizer=..., loss=...)` or pass `loss=`/`optimizer=` to the constructor. |
| `ValueError: y is required for training` | `fit(X)` on a model that is not self-supervised | Pass `y`, or use `Autoencoder`/`DenoisingAutoencoder`/`VariationalAutoencoder`. |
| `fit` rejects a `DataLoader` | `fit` takes arrays, not loaders | Pass NumPy arrays, or iterate the loader and call `model.train_step(xb, yb)`. |
| `ValueError: CrossEntropy requires 2-D logits` / labels out of range | Output shape or label encoding mismatch | Final `Dense` must output `(N, C)` raw logits; labels are integers `0..C-1` (or soft targets `(N, C)`). |
| Poor converged accuracy / loss not decreasing | Wrong loss/output pairing, unnormalized data, learning rate, or label shape | See [Training problems](#training-problems). |
| Dropout/validation results change between runs | Missing seeds | Pass `seed=` to constructors and `fit`, augmentations/RNG; see [Reproducibility](#reproducibility-problems). |
| `TypeError: callbacks must be Callback instances` | Passed callback classes or functions | Pass callback **objects**; wrap functions in `LambdaCallback`. |
| `MemoryTracker() takes no arguments` | Passed constructor keyword | Use `with MemoryTracker() as tracker:` and set `tracker.enabled = False` if needed. |
| `load_model("legacy/iris_model.npz")` raises `ValueError` | Legacy archive has no metadata | Build matching `NeuralNetwork` and call `model.load(path)` or `load_model_weights`. |
| Pruning/quantization did not shrink memory or speed up inference | Both are mask-based / simulated over dense float arrays | Expected by design; see [Known limitations](KNOWN_LIMITATIONS.md). |
| Process backend hangs or pickling error | Spawn requires picklable models and module-level functions | Prefer `backend="thread"` or `"sequential"`; move worker functions/classes to module scope. |

---

## Installation and import problems

### `ModuleNotFoundError: No module named 'neuralpy'`

1. Confirm which interpreter and environment you are using:
   ```bash
   python -c "import sys; print(sys.executable)"
   python -m pip show neuralpy-framework
   ```
2. Install the package into that same interpreter:
   ```bash
   python -m pip install -e .          # from a checkout
   # or TestPyPI release 2.0.0rc1:
   python -m pip install --index-url https://test.pypi.org/simple/ \
     --extra-index-url https://pypi.org/simple/ neuralpy-framework==2.0.0rc1
   ```
3. Remember the **distribution** name is `neuralpy-framework` and the
   **import** name is `neuralpy`.

### Verification script imports the checkout unexpectedly

If you run verification from the repository root, Python may import the local
`neuralpy/` directory instead of the installed wheel. Run from `/tmp` or another
directory outside the repo and check `neuralpy.__file__`.

### NumPy or Python version errors

The package requires Python `>=3.9` and `numpy>=1.24`. Check with
`python --version` and `python -c "import numpy; print(numpy.__version__)"`.
See [Compatibility](COMPATIBILITY.md) for the verified Python/NumPy matrix.

---

## Training problems

### Model is not compiled

`Sequential([...])` is intentionally uncompiled until you call `compile()` or
pass `loss=`/`optimizer=` to its constructor. Architectures such as `MLP`,
`CNNClassifier`, `Autoencoder`, and `SparseMoE` compile themselves when
constructed (most default to a sensible loss).

### Loss is not decreasing

- Ensure classification losses receive **raw logits**: do not put `Softmax` or
  `Sigmoid` before `CrossEntropy`/`BinaryCrossEntropy`.
- Classification labels for `CrossEntropy` must be integers in `[0, C)` (or
  soft targets with rows summing to 1) and the final layer must emit `C` outputs.
- Standardize/normalize input features (for example with `StandardScaler` fit
  only on training data).
- Try a smaller learning rate (`1e-2` is a reasonable Adam starting point on
  small problems) or gradient clipping (`clipnorm=1.0`).
- Verify custom layers with `grad_check_layer` / `grad_check_model`.
- Check shapes: regression targets usually `(N, 1)`, and `predict` returns raw
  logits rather than probabilities.

### `fit` rejects my `DataLoader` or other iterable

`Model.fit`, `Trainer.train`, and `DataParallelRunner.fit` accept NumPy arrays
(and array-like data converted by Training utilities), not `DataLoader`
objects. For custom batching, write a manual loop:

```python
for xb, yb in loader:
    loss = model.train_step(xb, yb)
```

Call `model.zero_grad()` before manual backward passes, because layer
`backward` accumulates into `.grad`.

### Validation loss differs from training loss

- Training loss averages data loss, auxiliary loss, and regularization;
  validation loss includes data and auxiliary loss but excludes regularization.
- Dropout and BatchNorm behave differently in training vs eval mode. `fit`
  trains in training mode and evaluates validation in eval mode.
- With `validation_freq > 1`, validation metrics are only present every
  `validation_freq` epochs; skipped epochs contain `NaN` in `History`.

### Callback, scheduler, and checkpoint errors

- **`ValueError: ModelCheckpoint monitor 'val_loss' not found`** — validation
  keys exist only when `val=(X_val, y_val)` or `validation_split` is supplied.
  For training-only runs monitor `"loss"`. `EarlyStopping`/checkpoint callbacks
  ignore `NaN`, so they wait for the first finite validation result.
- **`ValueError: ReduceLROnPlateau requires validation data`** — provide
  validation data and keep `validation_freq=1`.
- **`ValueError: Could not format checkpoint filepath`** — `ModelCheckpoint`
  supports `{epoch}` and `{monitor}` placeholders (with normal format specs
  such as `{epoch:03d}`). Parent directories must already exist; create them
  with `os.makedirs(..., exist_ok=True)` or use `BestModelCheckpoint`,
  `CheckpointManager`, or `CSVLogger`, which create directories.
- **`TypeError: callbacks must be Callback instances`** — pass instances, not
  classes: `callbacks=[CSVLogger("log.csv")]`; use
  `LambdaCallback(on_epoch_end=...)` for plain functions.

### `RuntimeError` during backward

A custom layer's `backward` was called before `forward` or after cached state
was cleared. Raise a clear error when cache is missing (see
[Advanced Features](ADVANCED_FEATURES.md#1-custom-modules-and-layers)); each
training step performs forward before backward.

---

## Prediction and metrics problems

### `predict` returns logits, not probabilities

This is by design. `CrossEntropy` and `BinaryCrossEntropy` expect raw logits.
For probabilities apply:

```python
probs = nf.Softmax()(logits, training=False)   # multi-class
p1 = nf.sigmoid(logits)                         # binary logit
labels = logits.argmax(axis=1)                  # or model.predict_classes(X)
```

`predict_classes` exists on `MLP` classifier variants, CNN classifiers, and MoE
classifier architectures.

### `model.evaluate(..., return_metrics=True)` and validation metrics look different

`model.evaluate` uses `model.metrics` (or the `metrics=` argument). `Trainer`
validation uses default metrics keyed to the loss (for example `Accuracy` for
`CrossEntropy`, `BinaryAccuracy` for `BinaryCrossEntropy`, none for
regression). Pass `metrics=` explicitly for consistent reporting.

### `Normalizer` or scaler method errors

- `Normalizer` has `fit`, `transform`, `fit_transform` only; there is no
  `inverse_transform`. Keep original row norms if needed.
- `MinMaxScaler` has no `state_dict`/`load_state_dict`; `StandardScaler` does.
  Persist `MinMaxScaler.data_min_`, `data_max_`, and `feature_range` manually or
  refit.

---

## Serialization problems

### `load_model` fails on a legacy archive

`load_model` requires NeuralPy metadata written by `save_model`. Archives such
as `legacy/iris_model.npz` contain raw weight arrays only; reconstruct the
matching `NeuralNetwork` and call `model.load("legacy/iris_model.npz")` (or
`load_model_weights(model, path)`). See
[Migration Guide](MIGRATION_GUIDE.md).

### `state_dict` values change after mutation

`state_dict()` returns **live views** of parameter and buffer arrays, not
snapshots. Copy values when you need an independent snapshot:
`{k: v.copy() for k, v in model.state_dict().items()}`. Use
`model.save(path)` for persistent archives.

### Checkpoint resume vs model loading

- `save_model` / `model.save` / `ModelCheckpoint` write **model archives**:
  metadata config, weights, buffers, masks, optional optimizer state.
- `Trainer.save_checkpoint` / `save_training_checkpoint` / `CheckpointManager`
  write **training checkpoints** with additional epoch, history, scheduler,
  callback, and RNG state. Resume with `Trainer(..., resume_from=...)` or
  `load_training_checkpoint`.
- Rebuilding with `from_config` creates fresh random weights; use `load_model`
  to restore exact weights.

---

## Parallelism problems

### Process backend hangs, is slow, or fails to pickle

`MultiprocessingBackend` uses the **spawn** start method. Worker functions must
be importable module-level functions and models/items must be picklable. Local
lambdas and local classes cannot be pickled. Startup and per-batch
serialization add overhead, so process pools can be slower than sequential for
small models.

### Thread replicas fail to copy

Thread replicas are created with `copy.deepcopy`; custom modules holding
non-copyable resources cannot be used with thread parallelism. Implement
copy/pickle support or use `"sequential"`.

### Parallel training does not match single-process results

Exact parity is verified for deterministic, sample-decomposable objectives
(such as MSE/cross-entropy MLPs with or without L1/L2). BatchNorm running
statistics, dropout/VAE randomness, and MoE auxiliary losses computed on
replicas are **not** synchronized back to the master. Use sequential training
when exact parity for those models is required.

### Expert-parallel process mode limitations

`ExpertParallelExecutor` with the process backend does not copy expert buffer
updates (for example BatchNorm running state) back from workers, and supports
one backward call per forward cache. It supports sparse top-k routing only;
use a thread backend or stateless experts for deterministic updates.

---

## Pruning, quantization, and profiling questions

### Why do pruning and fake quantization not save memory or time?

- **Pruning** keeps dense arrays and shapes; masked weights are zeroed and kept
  zero by reapplying the mask after optimizer steps. There is no sparse storage
  or kernel. `clear_parameter_mask` does not restore zeroed weights.
- **Fake quantization** writes dequantized float values back into the existing
  arrays. There is no integer storage or quantized kernel.
  `estimate_quantized_size` is analytical and not the `.npz` archive size. Use
  `quantize_tensor` for actual integer codes and metadata.

### `MemoryTracker` errors or reports nothing

`MemoryTracker()` takes no arguments. It is a `tracemalloc` context manager;
set `tracker.enabled = False` to disable an instance. Read
`before_bytes`, `current_bytes`, `peak_bytes`, `delta_bytes`,
`delta_peak_bytes`, or `to_dict()` after the `with` block.

### `estimate_training_memory` reports zero optimizer memory

Plain `SGD` without momentum allocates no optimizer state arrays and reports
`state_slots == 0`. Adam/AdamW report 2 slots (3 with `amsgrad=True`);
RMSProp slot counts depend on momentum and `centered`. Pass `optimizer_slots=`
to override the fallback estimate.

### `Profiler.report(..., include_layers=True)` has an error entry

Per-layer profiling requires a top-level `ModuleList` named `layers`
(`Sequential`, `MLP`, CNN classifiers). Other architectures still get timing
and memory data; the `layers` entry contains `{"error": ...}` instead.
`profile_layers` called directly raises `ValueError` for unsupported models.

### `model.summary(input_shape=...)` shows no output shapes

Shape probing requires the same flat `layers` `ModuleList`. For custom models
summary still lists modules and parameter counts.

---

## Reproducibility problems

- Pass `seed=` (or `rng=`) to layers/models and `fit(..., seed=...)` for batch
  shuffling. `DataLoader`, `train_test_split`, and augmentation helpers accept
  seeds/explicit RNGs.
- `model.seed(seed)` reseeds all module RNGs; `nf.set_seed(seed)` resets the
  global helper generator.
- Benchmark/training profiling restores weights but **not** RNG state, so
  dropout/VAE noise advances after profiling.
- Thread/process execution can introduce scheduling-dependent nondeterminism
  for stochastic layers. Use fixed-seed sequential execution when bit-exact
  results matter.
- Checkpoints store RNG state for exact single-process resume; model archives
  do not. Store your seed separately if recreating a model from config.

---

## Debugging tools

- `model.summary()` — layer table, output shapes (when probes are supported),
  and parameter counts.
- `nf.grad_check_layer(layer, x)` / `nf.grad_check_model(model, x, y)` — finite
  difference checks for custom layers, parameters, inputs, auxiliary losses,
  and regularization.
- `nf.format_grad_check(report)` — readable gradient-check summary.
- `Trainer` verbose output and `History` — per-epoch losses, validation
  metrics, learning rate, and timing.
- `CSVLogger` — persist per-epoch history to CSV.
- `Profiler` / `benchmark_model` / `MemoryTracker` — timing and memory.
- `neuralpy.utils.logging` — `get_logger`, `logger`, `set_log_level`.

See [Debugging Guide](DEBUGGING_GUIDE.md) and
[Gradient Validation](GRADIENT_VALIDATION.md) for detailed workflows.

---

## Common API mistakes

| Mistake | Correct usage |
| --- | --- |
| `register_loss(name, cls, aliases=...)` | `register_loss(name, factory)` has no `aliases` argument; call once per name. |
| Passing a plain list of parameters/modules to a module | Assign directly as attributes, or use `ModuleList` / `register_parameter` / `register_buffer`. |
| Calling `MemoryTracker(enabled=True)` | `tracker = MemoryTracker(); tracker.enabled = False` if needed. |
| Passing a `DataLoader` to `fit` | `fit` takes arrays; use `model.train_step(xb, yb)` in a manual loop. |
| Adding `Softmax` before `CrossEntropy` | Feed raw logits to `CrossEntropy`. |
| Expecting `evaluate` to exclude regularization | `evaluate` total `loss` includes auxiliary and regularization terms; `data_loss` is available separately. |
| `model.load(legacy_path)` after `load_model` fails | Use `model.load(path)` or `load_model_weights(model, path)` on a matching instance. |
| `load_training_checkpoint(path, model)` positional order | Signature: `load_training_checkpoint(path, model, optimizer=None, scheduler=None, callbacks=None, load_optimizer=True, rng=None, strict=True)`. |

Still stuck? Check the [FAQ](FAQ.md), [USAGE_GUIDE](../USAGE_GUIDE.md),
[API Reference](api_reference.md), and open a GitHub issue with a minimal
reproduction, full traceback, and `python --version` / `numpy.__version__` /
`neuralpy.__version__`.

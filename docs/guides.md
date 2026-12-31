# NeuralPy User Guides

This is the index of task-oriented guides and deep dives. New users should
start with the [Introduction](INTRODUCTION.md), [Installation](INSTALLATION.md),
[Getting Started](../GETTING_STARTED.md), [Core Concepts](CORE_CONCEPTS.md),
and [Tutorials](TUTORIALS.md).

| Topic | Guides |
| --- | --- |
| Learn the basics | [Introduction](INTRODUCTION.md), [Installation](INSTALLATION.md), [Getting Started](../GETTING_STARTED.md), [Core Concepts](CORE_CONCEPTS.md), [Tutorials](TUTORIALS.md) |
| Build models | [Layers](LAYERS.md), [Activations](ACTIVATIONS.md), [CNN Guide](CNN_GUIDE.md), [Attention and Transformers](ATTENTION_AND_TRANSFORMERS.md), [Neural Networks](NEURAL_NETWORKS.md), [VAE Guide](VAE_GUIDE.md), [MoE Guide](MOE_GUIDE.md) |
| Train and evaluate | [Training Guide](TRAINING_GUIDE.md), [Loss Functions](LOSS_FUNCTIONS.md), [Optimizers](OPTIMIZERS.md), [Regularization](REGULARIZATION.md), [Initialization](INITIALIZATION.md), [Gradient Validation](GRADIENT_VALIDATION.md) |
| Save, resume, and reuse data | [Checkpoints and Serialization](CHECKPOINTS_AND_SERIALIZATION.md), [Data Pipeline](DATA_PIPELINE.md), [Reproducibility](REPRODUCIBILITY.md) |
| Advanced topics | [Advanced Features](ADVANCED_FEATURES.md), [Parallel Processing](PARALLEL_PROCESSING.md), [Thread Safety](THREAD_SAFETY.md), [Profiling and Benchmarking](PROFILING_AND_BENCHMARKING.md), [Benchmarks](benchmarks.md) |
| Understand internals | [Architecture](architecture.md), [Mathematical Foundations](MATHEMATICAL_FOUNDATIONS.md), [Backpropagation](BACKPROPAGATION.md), [Numerical Stability](NUMERICAL_STABILITY.md), [Project Structure](PROJECT_STRUCTURE.md) |
| Reference, help, and contributing | [API Reference](api_reference.md), [Usage Guide](../USAGE_GUIDE.md), [Examples Guide](EXAMPLES_GUIDE.md), [Troubleshooting](TROUBLESHOOTING.md), [FAQ](FAQ.md), [Debugging Guide](DEBUGGING_GUIDE.md), [Known Limitations](KNOWN_LIMITATIONS.md), [Migration Guide](MIGRATION_GUIDE.md), [Testing Guide](TESTING_GUIDE.md), [Adding New Layers](ADDING_NEW_LAYERS.md), [Adding New Optimizers](ADDING_NEW_OPTIMIZERS.md) |

The practical patterns below cover the main workflows. All snippets assume:

```python
import numpy as np
import neuralpy as nf
```

## 1. Training a model

### Functional API (`Sequential`)

```python
model = nf.Sequential([
    nf.Dense(4, 32), nf.ReLU(),
    nf.Dense(32, 16), nf.ReLU(),
    nf.Dense(16, 3),
])
model.compile(optimizer="adam", loss=nf.CrossEntropy(), metrics=["accuracy"], l2=1e-4)
history = model.fit(
    X_train, y_train,
    epochs=50, batch_size=32,
    val=(X_val, y_val),
    log_every=10, seed=0, verbose=1,
)
print(history.history.keys())              # includes loss, val_loss, val_accuracy, lr, ...
print(history[-1], history.best, history.best_epoch)
metrics = model.evaluate(X_test, y_test, batch_size=64, return_metrics=True)
```

`Sequential` is uncompiled until `compile` (or `loss=`/`optimizer=` constructor
arguments) is used. `NeuralNetwork(layers, loss=..., optimizer=...)` is the
legacy-compatible variant and works the same way.

### High-level architectures

```python
model = nf.MLP(
    input_dim=4, output_dim=3, hidden_dims=(64, 32),
    activation="relu", dropout=0.1, norm="batchnorm",
    loss="cross_entropy", optimizer="adam", lr=1e-3,
    l2=1e-4, metrics=["accuracy"], seed=0,
)
model.fit(X_train, y_train, epochs=30, batch_size=32, val=(X_val, y_val), seed=1)
```

- `MLP`, `DeepMLP`, `WideMLP`, `ResidualMLP`, `FullyConnectedClassifier`,
  `FullyConnectedRegressor` for tabular data.
- `BasicCNN`, `DeepCNN`, `ResNetCNN`, `CNNClassifier` for channels-last images
  `(N, H, W, C)`. `BasicCNN`/`DeepCNN`/`ResNetCNN` default to `loss="mse"`;
  pass `loss="cross_entropy"` (as `CNNClassifier` defaults to) for labels.
- `Autoencoder`, `DenoisingAutoencoder`, `VariationalAutoencoder` for
  self-supervised training: call `fit(X, epochs=...)` without `y`.

### Losses

```python
loss_fn = nf.CrossEntropy(label_smoothing=0.05, class_weights=[1.0, 2.0, 1.0])
model.compile(optimizer="adamw", loss=loss_fn)
```

Classification losses expect **raw logits**; do not place a `Softmax` layer
before `CrossEntropy`. `CrossEntropy` accepts integer labels or `(N, C)` soft
targets; `BinaryCrossEntropy` accepts targets in `[0, 1]`.

### Optimizers

`SGD` (momentum, Nesterov), `RMSProp`, `Adam`, `AdamW`. `AdamW` implements
decoupled weight decay; `SGD`/`RMSProp`/`Adam` add L2 regularization through
parameter gradients when `weight_decay > 0`, applied to parameters with
`decay=True` (weights by default; biases, BatchNorm/LayerNorm scales and
embedding tables are configured with `decay=False` appropriately). Model-level
`l1`/`l2` regularization is added by the model during `train_step`/`fit`.

### Gradient accumulation and clipping

```python
history = model.fit(
    X_train, y_train,
    epochs=20, batch_size=16,
    gradient_accumulation_steps=4,
    clipnorm=1.0,          # or clipvalue=0.5
    seed=0,
)
```

Note: gradient accumulation uses effective batch size `batch_size *
gradient_accumulation_steps`; at the end of each accumulation group the
optimizer steps once.

## 2. Callbacks, schedules, early stopping, checkpoints

```python
from neuralpy import (
    CSVLogger, EarlyStopping, ModelCheckpoint, StepLR,
)

scheduler = StepLR(model.optimizer, step_size=10, gamma=0.5)
callbacks = [
    CSVLogger("history.csv"),
    # Parent directories must exist; run from a writable working directory.
    ModelCheckpoint("checkpoint-{epoch:03d}.npz", monitor="val_loss", save_best_only=True),
]
history = model.fit(
    X_train, y_train, epochs=100, batch_size=32, val=(X_val, y_val),
    callbacks=callbacks, scheduler=scheduler,
    early_stopping=EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
    seed=0,
)
```

Available schedulers: `StepLR`, `ExponentialLR`, `CosineAnnealingLR`,
`ReduceLROnPlateau` (requires validation), `WarmupLR`. Callbacks also include
`LambdaCallback(on_epoch_end=...)` and `BatchProgressCallback`.

For explicit checkpoint/resume control use `Trainer` directly:

```python
trainer = nf.Trainer(
    model, epochs=50, batch_size=32,
    validation_data=(X_val, y_val),
    checkpoint_dir="checkpoints", checkpoint_every=5,
    verbose=1, seed=0,
)
history = trainer.train(X_train, y_train)
# Later: resume from a saved checkpoint file (CheckpointManager writes
# checkpoints/checkpoint-<epoch>.npz, e.g. checkpoint-0050.npz after 50 epochs)
trainer2 = nf.Trainer(
    model, epochs=20, checkpoint_dir="checkpoints",   # 20 additional epochs -> total 70
    resume_from="checkpoints/checkpoint-0050.npz",
)
trainer2.train(X_train, y_train)
```

`CheckpointManager` keeps the last `max_to_keep` checkpoints in a directory;
`save_training_checkpoint` / `load_training_checkpoint` save/restore full
training state (model, optimizer, scheduler, epoch, history, callback state).

## 3. Saving, loading and serialization

```python
model.save("model.npz")                # metadata, weights, buffers, masks, optimizer state
restored = nf.load_model("model.npz")  # reconstructs the class and configuration
restored.predict(X_test)

# Save a config and rebuild later:
config = model.get_config()
rebuilt = type(model).from_config(config)

# Weights only / load into existing instance:
model.export("model_weights.npz", include_optimizer=False)
rebuilt.load("model_weights.npz", load_optimizer=False, strict=True)
```

- Archives are `.npz` files containing JSON metadata and arrays; no pickle is
  used.
- Pruning masks are saved (`mask/<name>`) and restored on load.
- `load_model` requires the metadata written by NeuralPy. For legacy
  checkpoint files such as `legacy/iris_model.npz`, construct the matching
  model and call `model.load(path)` (or `nf.load_model_weights(model, path)`).
- `Architecture` subclasses round-trip through `get_config`/`from_config`; use
  `type(model).from_config(config)`.

## 4. Data loading and preprocessing

### In-memory arrays

```python
from neuralpy.data import ArrayDataset, DataLoader, StandardScaler, train_test_split

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

dataset = ArrayDataset(X_train_s, y_train)
loader = DataLoader(dataset, batch_size=64, shuffle=True, seed=0)
for xb, yb in loader:
    ...
```

`ArrayDataset.split(test_size=0.2, val_size=0.15, stratify=True, seed=0)`
returns `(train, test)` or `(train, val, test)` datasets. `Subset` wraps any
sized indexable dataset. `train_test_split(*arrays, test_size=..., val_size=...,
stratify=..., seed=...)` works on plain NumPy arrays and supports stratified
splits.

### CSV files

```python
from neuralpy.data import load_csv, CSVDataset, DataLoader
X, y, feature_names, target_classes = load_csv("data.csv", target_column=-1)
dataset = CSVDataset("data.csv", target_column=-1, categorical_target=True)
loader = DataLoader(dataset, batch_size=32, shuffle=True)
```

- `load_csv` returns features (float64), target (integers for categorical
  targets with a class mapping, floats for numeric targets), feature names and
  target class names.
- `categorical_target=None` (default) infers categorical targets from string
  columns.

### Augmentations

For NHWC image batches, `augment_batch(images, labels,
horizontal_flip=0.5, max_shift=2, noise_std=0.05, rng=rng)` applies
augmentations consistently to images and labels. Individual helpers:
`random_horizontal_flip`, `random_translate`, `gaussian_noise`, `mixup`.
Pass an explicit `np.random.default_rng(seed)` to `rng` for reproducible
augmentation.

## 5. Mixture of Experts

```python
from neuralpy import SparseMoE

model = SparseMoE(
    input_dim=8, output_dim=4, num_experts=4,
    hidden_dims=(32,), top_k=2, model_dim=16,
    aux_loss_weight=0.01,
    loss="cross_entropy", optimizer="adam", lr=1e-2,
    metrics=["accuracy"], seed=0,
)
model.fit(X_train, y_train, epochs=15, batch_size=32, val=(X_val, y_val), seed=1)
model.predict(X_test)                     # runs a forward pass and records routing data
stats = model.routing_stats()             # expert counts, load imbalance, entropy, confidence, ...
model.evaluate(X_test, y_test, return_metrics=True)   # aux_loss included in total loss
```

`SparseMoE` uses top-k routing with sparse dispatch (only selected experts run);
`DenseMoE` uses the soft strategy (all experts run, zero routing aux loss);
`Top1MoE`/`Top2MoE` are convenience variants; `ResidualMoE`,
`HierarchicalMoE` and `CNNMoE` cover other layouts. All expose `routing_stats()`,
and `model.moe` (the underlying `MoELayer`) exposes `routing_stats()`,
`specialization(labels)`, `visualization_data(num_bins=...)`.

Using a standalone layer:

```python
from neuralpy.moe import MoELayer

layer = MoELayer(input_dim=8, output_dim=8, num_experts=4, hidden_dims=(16,), top_k=2, seed=0)
out = layer(x, training=False)
stats = layer.routing_stats()
loss = layer.auxiliary_loss()
```

`MoELayer` supports 2-D `(tokens, features)` and 3-D `(batch, tokens,
features)` inputs. For efficient sparse routing use `strategy="topk"` with
`dispatch="sparse"`; `DenseMoE`-style soft routing uses `dispatch="dense"`.
Sparse dispatch saves compute but not parameter memory: every expert remains
allocated.

## 6. Parallel training and inference

```python
from neuralpy.parallel import DataParallelRunner, InferenceParallel, ExpertParallelExecutor

# Data-parallel training (batch is split across workers; gradients are accumulated)
runner = DataParallelRunner(model, num_workers=2, backend="thread")
try:
    history = runner.fit(
        X_train, y_train, epochs=10, batch_size=64,
        validation_data=(X_val, y_val), seed=0, verbose=1,
    )
finally:
    runner.close()

# Parallel inference (weights are synced before every call; order is preserved)
with InferenceParallel(model, num_workers=2, backend="thread") as parallel:
    preds = parallel.predict(X_test, batch_size=128)

# Also usable via Model.fit with a fresh (open) runner wrapping the same model:
with DataParallelRunner(model, num_workers=2, backend="thread") as runner:
    history = model.fit(
        X_train, y_train, epochs=10, batch_size=64,
        validation_data=(X_val, y_val), parallel=runner, seed=0, verbose=1,
    )
```

Backends: `"sequential"`, `"thread"`, `"process"` (spawn). Practical notes:

- Use `"thread"` first: NumPy releases the GIL in heavy kernels, startup is
  free, and there is no serialization overhead. `"process"` pools have a fixed
  startup cost and per-call pickling cost; they only pay off for larger compute
  per batch (see [benchmarks](benchmarks.md)).
- `DataParallelRunner` works best for losses that decompose over samples. For
  models using `BatchNorm`, dropout randomness, or MoE auxiliary losses,
  replica behaviour can differ subtly from single-process training; parity
  tests cover deterministic MSE/cross-entropy MLPs (with and without L1/L2).
- Thread/process replicas require a deepcopy-able/picklable model. Custom
  modules holding non-copyable resources are rejected with a clear error.
- `Model.fit(parallel=runner)` validates that the runner wraps the same model
  instance.
- For expert parallelism pass an executor to `SparseMoE(..., expert_parallel=...)`
  or `MoELayer(..., expert_parallel=...)`:

```python
with ExpertParallelExecutor(num_workers=2, backend="thread") as executor:
    moe = nf.SparseMoE(8, 4, num_experts=4, top_k=2, hidden_dims=(32,),
                       expert_parallel=executor, seed=0)
    moe.fit(X_train, y_train, epochs=5, batch_size=32, verbose=0)
```

## 7. Pruning, quantization and profiling

```python
# Magnitude pruning: 50% of weights per matrix (biases skipped by default)
stats = model.prune(0.5)
print(stats["mask_sparsity"], stats["pruned_parameters"])

# Structured pruning: remove 25% of output units along last axis (dim=-1)
model.prune(0.25, dim=-1)

from neuralpy.utils import pruning_statistics, clear_parameter_mask
print(pruning_statistics(model))
```

Masks persist in saved models and after optimizer steps. Pruning zeros weights
but does not make dense kernels sparse or smaller.

```python
from neuralpy.utils import estimate_quantized_size, quantize_model, quantize_tensor, dequantize

est = estimate_quantized_size(model, bits=8, per_channel=True, symmetric=False)
report = quantize_model(model, bits=8, per_channel=True, symmetric=False)
print(report["max_abs_error"], report["rmse"], report["estimated_compression_ratio"])

# Actual integer codes for a single tensor:
q_values, meta = quantize_tensor(weight_array, bits=8, axis=0, symmetric=True)
restored = dequantize(meta["q"], meta["scale"], meta["zero_point"])
```

`quantize_model` performs **fake quantization** (quantize-dequantize in place).
It modifies float weights in place and returns a report; it does not store
integer weights, change inference kernels or speed up execution. The
compression ratios and byte counts are estimates.

```python
from neuralpy.profiling import (
    Profiler, benchmark_model, format_layer_profiles,
    parameter_memory, estimate_training_memory, MemoryTracker,
)

bench = benchmark_model(model, X_test, y_test, repeats=5, warmup=1, batch_size=64)
print(bench["forward"]["mean_ms"], bench["training_step"]["mean_ms"])

report = Profiler(model).report(X_test, y_test, repeats=3, warmup=1, include_layers=True)
print(report["estimated_training_memory"]["total_bytes"])

if hasattr(model, "layers"):
    profiles = Profiler(model).profile_layers(X_test[:32], repeats=3, warmup=1)
    print(format_layer_profiles(profiles))

with MemoryTracker() as tracker:
    _ = model.predict(X_test)
print(tracker.delta_peak_bytes, tracker.delta_mb)
```

`profile_layers` requires a sequential `layers` attribute (`Sequential`, `MLP`,
CNN classifiers). `Profiler.report(..., include_layers=True)` returns an
`{"error": ...}` entry for architectures without a flat `layers` list.

## 8. Gradient checking custom modules

```python
report = nf.grad_check_layer(my_layer, x)
assert report["passed"], nf.format_grad_check(report)

model.compile(optimizer="sgd", loss="mse", l2=1e-3)
report = nf.grad_check_model(model, X[:8], y[:8])
assert report["passed"], nf.format_grad_check(report)
```

`grad_check_model` supports stochastic layers (dropout/VAE sampling) and
`BatchNorm` when run with a fixed seed; it checks parameters plus input
gradients (integer inputs are skipped), auxiliary losses and regularization.
Checks restore RNG/buffer state and clear gradients afterwards.

## 9. Reproducibility

- Most constructors accept `seed=` or `rng=`; `Model.seed(seed)` reseeds all
  module RNGs. `nf.set_seed(seed)` resets the global NeuralPy generator.
- `fit(..., seed=...)` controls batch shuffling. Data augmentation helpers
  accept an explicit RNG.
- Parallel thread/process runs can introduce nondeterminism for operations
  that depend on thread scheduling (e.g. dropout masks); deterministic
  sequential runs and fixed-seed single-process runs are recommended for exact
  reproducibility.

## 10. Legacy checkpoint loading

```python
from neuralpy import NeuralNetwork, Dense, ReLU, Dropout, CrossEntropy, Adam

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
model.load("legacy/iris_model.npz")
prep = np.load("legacy/iris_preprocessing.npz")
X_normalized = (X_raw - prep["mean"]) / prep["std"]
logits = model.predict(X_normalized)
labels = prep["class_names"][logits.argmax(axis=1)]
```

See `examples/iris_legacy.py` for an executable version that also compares
against the original `legacy/neural_network.py` outputs.

## 11. Testing and debugging

- `model.summary()` prints layer shapes/parameter counts.
- `grad_check_layer`/`grad_check_model` validate custom backward code.
- `nf.grad_check_model` raises a clear `RuntimeError` if the model has no loss
  compiled.
- `param.grad` accumulates; call `model.zero_grad()` between manual backward
  passes.
- Layers cache activations during `forward` and consume them in `backward`;
  custom layers should raise a clear error when `backward` is called before
  `forward`.

## 12. Execution backends and the optional native CPU engine

NeuralPy defaults to the pure-NumPy reference backend. The compiled C++ CPU
engine is optional and must be built explicitly from a repository checkout (or
an unpacked sdist) after installing its build prerequisites:

```bash
python -m pip install ".[native]"        # pybind11
python scripts/build_native.py           # CMake + C++17 compiler + Python.h required
# If Python headers are in a non-standard prefix:
python scripts/build_native.py --python-include /usr/include/python3.14
# Build without installing the extension into the package:
python scripts/build_native.py --no-copy
```

`build_native.py` copies `_neuralpy_cpu*.so` into `neuralpy/backends/`;
removing that file returns to a clean NumPy-only installation.
`NEURALPY_NATIVE_LIB` or `NEURALPY_BLAS_LIB` can override extension discovery
or the runtime CBLAS library.

```python
import numpy as np
import neuralpy as nf
from neuralpy.backends import (
    ExecutionConfig, NativeCPUBackend, NumPyBackend,
    available_devices, device_capabilities, get_backend,
    native_available, use_backend,
)

print(native_available())                  # True only if the extension loads
print(available_devices())                 # ['numpy'] or ['numpy', 'cpu', 'cuda', 'hybrid']
print(device_capabilities()["devices"]["cuda"])  # real availability + reason

# Opt in per model; the NumPy backend remains the default everywhere:
model = nf.Sequential(
    [nf.Dense(4, 32, seed=0), nf.ReLU(), nf.Dense(32, 3, seed=1)],
    loss="cross_entropy", optimizer="adam",
    device="cpu",                          # default: NumPy; "auto" selects per workload
)
model.compile(optimizer="adam", loss="cross_entropy")
model.fit(X, y, epochs=5, batch_size=32, verbose=0)

# Explicit CPU configuration and thread selection:
model.set_device("cpu", cpu_threads=4)
print(model.execution_summary())

# GPU / hybrid (float32) when the CUDA extension is built:
# model.astype(np.float32)
# model.to("cuda")            # or "hybrid" for layer-level CPU/GPU placement

# Scoped backend for standalone layers, losses and optimizers:
with use_backend("cpu") as backend:
    out = nf.Dense(4, 2, seed=0)(X[:2])
    loss, grad = nf.CrossEntropy()(out, y[:2])

# Inspect/validate resolution and fallback:
backend = get_backend("cpu")
print(type(backend).__name__, backend.fallback_reason)
strict = get_backend("cpu", strict=True)   # raises DeviceUnavailableError if no native build
```

Behavior:

- `device="numpy"` always uses the reference backend. `device="cpu"` uses the
  native extension when available and otherwise falls back to NumPy with a
  clear `fallback_reason` (or raises with `strict=True`). `device="cuda"` uses
  the CUDA extension (float32), `device="hybrid"` runs a model across CPU and
  GPU with layer-level placement, and `device="auto"` selects per workload
  (native CPU for small/float64 models, CUDA for large float32 models, hybrid
  when only part of the model fits in VRAM). See
  [Execution Backends](backends.md).
- Layers, losses and optimizers always keep their authoritative NumPy
  implementations. With a native/CUDA backend they dispatch supported
  operations to the compiled engine and fall back per operation for unsupported
  dtypes/layouts/operations.
- Explicit `device=`/`execution_config=` settings are saved in `.npz` metadata
  and restored by `load_model` (falling back to NumPy if the extension is
  missing). Default models store no execution config and remain portable.
- In one process, OpenMP and OpenBLAS thread counts are process-global; create
  native backends with the desired `cpu_threads` consistently and avoid
  assuming per-instance thread isolation. See
  [THREAD_SAFETY.md](THREAD_SAFETY.md).

# Core Concepts

NeuralPy is small enough to understand completely. This page explains the
objects and conventions behind every model, layer, loss, and training loop.
For implementation internals and the serialization format, see
[Architecture](architecture.md); for the derivation of gradients, see
[Mathematical Foundations](MATHEMATICAL_FOUNDATIONS.md) and
[Backpropagation](BACKPROPAGATION.md).

```python
import numpy as np
import neuralpy as nf
```

---

## 1. The object model at a glance

| Object | Role |
| --- | --- |
| `Parameter` | A trainable NumPy array with its gradient and metadata. |
| `Module` | Base class for anything with `forward` and `backward`; registers parameters, child modules, and buffers automatically. |
| `Layer(Module)` | A `Module` with legacy-compatible `params` / `grads` dictionary views. Built-in layers derive from this. |
| `ModuleList` | An ordered list of child modules that participates in registration and traversal. |
| `Model(Module)` | A trainable module with `compile`, `fit`, `train_step`, `predict`, `evaluate`, `summary`, save/load, and pruning. |
| `Sequential(Model)` | A model that runs child layers in order. Uncompiled until you call `compile(...)` or pass `loss=`. |
| `NeuralNetwork(Sequential)` | Legacy-compatible list-of-layers model. If `loss` is supplied without an `optimizer`, it defaults to `Adam`. |
| `Architecture(Model)` | Base class for ready-made models such as `MLP`, `CNNClassifier`, `Autoencoder`, `SparseMoE`. |

All of these are available from the top-level package and from their
sub-packages (`neuralpy.core`, `neuralpy.layers`, etc.).

---

## 2. Arrays, shapes, and dtypes

NeuralPy works directly with NumPy arrays. It does not maintain a separate
tensor type.

### Common input shapes

| Data | Expected shape |
| --- | --- |
| Tabular/vector features | `(N, features)` |
| Regression targets | `(N, 1)` for one output, `(N, output_dim)` in general |
| Classification labels for `CrossEntropy` | `(N,)` integers `0 .. C-1` (or `(N, C)` soft targets) |
| Binary labels for `BinaryCrossEntropy` | `(N,)` or `(N, 1)` values in `[0, 1]` |
| Images for CNN layers | Channels-last NHWC: `(N, H, W, C)` |
| Sequences for attention/embedding | `(N, T, E)` or integer index array accepted by `Embedding` |

Conv2D weights have shape `(kernel_h, kernel_w, in_channels // groups, out_channels)`.
`Dense` weights have shape `(in_features, out_features)`.

### Numeric precision

- Numeric inputs are converted/validated as needed; parameterised layers store
  parameters in `float64` and promote `float32` activations to `float64`.
- Parameter-free transforms such as `ReLU`, `Tanh`, `softmax`, and `log_softmax`
  preserve floating input dtypes; non-floating inputs are cast to `float64`.
- There is no automatic mixed precision or GPU placement.

---

## 3. `Parameter`: data, gradients, and decay

A `Parameter` wraps a float array and its accumulated gradient:

```python
w = nf.Parameter(np.zeros((2, 3)), name="W")
print(w.data.shape)       # (2, 3)
print(w.grad.shape)       # (2, 3) - initialized to zeros
print(w.requires_grad)    # True
print(w.decay)            # True - participates in weight decay/regularization
```

Key attributes and methods:

| Member | Meaning |
| --- | --- |
| `.data` | The NumPy array holding the value. |
| `.grad` | Accumulated gradient array; `backward` adds to it. |
| `.requires_grad` | Whether the parameter receives gradients. |
| `.decay` | Whether weight decay / L1-L2 regularization applies. Weights normally use `True`; biases, normalization scales, and embeddings are configured with `False` where appropriate. |
| `.name` | Name used for state dicts, optimizer state, and diagnostics. |
| `.mask` | Optional boolean pruning mask (`True` = keep, `False` = zeroed). |
| `.zero_grad()` | Resets `.grad` to zeros. |
| `.apply_mask()` | Re-applies the pruning mask to `.data`. |
| `.copy()` | Returns an independent copy. |

> **Gradients accumulate.** `backward` uses `+=` into `.grad`. Call
> `model.zero_grad()` before a manual backward pass. `Model.train_step` and
> `Trainer` reset gradients for you.

---

## 4. `Module`, `Layer`, and automatic registration

Subclass `Module` (or `Layer`) to create a layer or composite model. Assign
`Parameter` and child `Module` objects as attributes and they are registered
automatically:

```python
class Scale(nf.Module):
    def __init__(self, features, seed=0):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.gamma = nf.Parameter(
            rng.normal(1.0, 0.01, size=features), name="gamma"
        )
        self._x = None

    def forward(self, x, training=None):
        self._x = np.asarray(x, dtype=np.float64)
        return self._x * self.gamma.data

    def backward(self, grad):
        if self._x is None:
            raise RuntimeError("Scale.backward called before forward")
        self.gamma.grad += np.sum(grad * self._x, axis=0)
        dx = grad * self.gamma.data
        self._x = None
        return dx
```

A custom layer can be checked numerically before you use it in a model:

```python
layer = Scale(3)
x = np.random.default_rng(0).normal(size=(4, 3))
report = nf.grad_check_layer(layer, x)
print(report["passed"], report["num_checked"])
```

Important rules:

- **Direct attributes register.** A parameter placed inside a plain Python
  list or dictionary is not discovered automatically. Use a `ModuleList` for
  lists of child modules, or `register_parameter` / `register_buffer` when
  needed.
- **Buffers** are persistent non-trainable arrays (for example BatchNorm running
  statistics). Register them with `self.register_buffer("name", array)`.
- **Traversal** uses `parameters()`, `named_parameters()`, `buffers()`,
  `named_buffers()`, `modules()`, and `named_modules()`.
- **`forward` signature:** a normal module accepts `forward(self, x, training=None)`.
  Calling the module (`layer(x)`) routes through `__call__`.
- **State dicts:** `state_dict()` returns name-keyed live views of parameter and
  buffer arrays. Copy values if you need an independent snapshot:
  `{k: v.copy() for k, v in model.state_dict().items()}`.
- **`get_config()`:** built-in layers and architectures return a
  JSON-serializable description used by `save_model` / `load_model` and
  `from_config`.

A full layer-authoring walkthrough is in
[Adding New Layers](ADDING_NEW_LAYERS.md).

---

## 5. Training and evaluation modes

Every `Module` has a `training` flag and `train()` / `eval()` methods. Modules
start in **eval mode**.

- **Dropout** is inverted dropout in training mode and identity in eval mode.
- **BatchNorm** uses batch statistics in training mode and running statistics
  in eval mode (unless `track_running_stats=False`; see
  [Known limitations](KNOWN_LIMITATIONS.md)).
- **`Model.fit` / `train_step`** switch to training mode explicitly.
- **`Model.predict` / `evaluate`** run in eval mode and restore the previous
  modes afterward.
- **VAE evaluation** uses the posterior mean `z = mu` instead of sampling
  noise.

If you call `forward` manually, pass or respect the intended mode:

```python
layer = nf.Dropout(0.5, seed=0)
x = np.ones((4, 8))
layer.train()
y_train = layer(x)
layer.eval()
y_eval = layer(x)
print(y_eval.shape)   # same shape; eval dropout is identity
```

---

## 6. Explicit backward passes and the loss contract

There is no autograd engine. The training step is explicit:

1. `forward` runs the layers and caches whatever each layer needs for backward.
2. The loss computes both a scalar and its gradient with respect to predictions:
   `loss_value, grad_pred = loss_fn(pred, target)`.
3. `backward(grad_pred)` runs layers in reverse order, accumulating into each
   `Parameter.grad` and returning the gradient with respect to the input.
4. Regularization gradients are added where configured.
5. The optimizer updates parameters and then re-applies pruning masks.

The model orchestrates this through `loss_and_gradients(x, y, training=True)`,
which returns a dictionary with `loss`, `data_loss`, `aux_loss`, `reg_loss`, and
`output`. `train_step(x, y)` performs zero-grad, forward, backward, and the
optimizer update for one batch and returns the scalar loss.

### Losses expect the right output

- **`CrossEntropy`** and **`BinaryCrossEntropy`** take **raw logits** and apply
  their own stable softmax/sigmoid internally. Do not put `Softmax` or `Sigmoid`
  before them.
- **`Model.predict`** returns raw outputs/logits, not probabilities.
- To obtain probabilities for a classification model, apply
  `nf.Softmax()(logits, training=False)` (or `nf.softmax(logits, axis=-1)`).
- `MSE` and `BinaryCrossEntropy` align `(N,)` and `(N, 1)` shapes where
  documented; use explicit shapes for clarity.

---

## 7. Losses, optimizers, and regularization

`model.compile(...)` attaches:

```python
model.compile(
    optimizer="adam",             # string alias or Optimizer instance
    loss="cross_entropy",         # string alias or Loss instance
    metrics=["accuracy"],         # metric names/instances
    l1=0.0,
    l2=1e-4,
)
```

- **Optimizers:** `SGD`, `RMSProp`, `Adam`, and `AdamW`, plus gradient clipping
  helpers. Optimizer state is keyed by parameter name and saved in checkpoints.
- **Losses:** `MSE`, `MAE`, `Huber`, `CrossEntropy`, `BinaryCrossEntropy`, plus
  regularizer helpers.
- **Model-level `l1`/`l2`:** add a regularization term to the loss on
  `decay=True` parameters. `Model.evaluate` includes this regularization term,
  auxiliary losses, and data loss in its reported `loss`.
- **Optimizer `weight_decay`:** applied by the optimizer itself. `Adam`
  couples decay through gradients; `AdamW` uses decoupled decay.
- **`Parameter.decay`** controls which parameters participate in both
  mechanisms.

Full constructor options are in [Loss Functions](LOSS_FUNCTIONS.md),
[Optimizers](OPTIMIZERS.md), and [Regularization](REGULARIZATION.md).

---

## 8. `Sequential`, `NeuralNetwork`, and ready-made architectures

### `Sequential`

```python
model = nf.Sequential([
    nf.Dense(8, 32, seed=0),
    nf.ReLU(),
    nf.Dense(32, 3, seed=1),
])
model.compile(optimizer="adam", loss="cross_entropy", metrics=["accuracy"])
```

`Sequential` is uncompiled until `compile` is called or `loss=`/`optimizer=`
are passed to the constructor.

### `NeuralNetwork`

`NeuralNetwork(layers, loss=..., optimizer=...)` is the legacy-compatible API.
It is a subclass of `Sequential`; when a loss is given without an optimizer it
uses `Adam`, matching the original single-file implementation. It can load the
legacy Iris checkpoint via `.load("legacy/iris_model.npz")`; see
[Migration Guide](MIGRATION_GUIDE.md).

### Ready-made architectures

`MLP`, `DeepMLP`, `WideMLP`, `ResidualMLP`, `FullyConnectedClassifier`,
`FullyConnectedRegressor`, `BasicCNN`, `DeepCNN`, `ResNetCNN`, `CNNClassifier`,
`Autoencoder`, `DenoisingAutoencoder`, `VariationalAutoencoder`, and the MoE
architectures construct complete models and usually compile themselves with
sensible defaults. They accept `loss`, `optimizer`, `lr`, `l1`, `l2`,
`metrics`, `seed`, and `name`.

Architectures can be rebuilt from JSON-compatible configuration:

```python
model = nf.MLP(4, 2, hidden_dims=(16,), loss="cross_entropy", seed=0)
config = model.get_config()
rebuilt = type(model).from_config(config)
```

`from_config` creates freshly initialized weights; use `load_model` to restore
exact saved weights.

---

## 9. Fitting, history, evaluation, and prediction

```python
history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=32,
    val=(X_val, y_val),       # or validation_split=0.1
    verbose=0,
    seed=0,
)
```

- `fit` takes **NumPy arrays, not a `DataLoader`**. For custom batching, iterate
  a `DataLoader` manually and call `model.train_step(xb, yb)`.
- `val=(X_val, y_val)` and `validation_split` are mutually exclusive.
- Self-supervised models (`Autoencoder`, `DenoisingAutoencoder`,
  `VariationalAutoencoder`) accept `y=None`; targets default to `X`.
- `fit` returns a `History` that behaves like a list of per-epoch training
  losses and also exposes:
  - `history.history`: dict of metric-name → per-epoch list,
  - `history.epoch`: epoch indices,
  - `history.best`, `history.best_epoch`, `history.stopped_epoch`.
- Validation metrics are recorded according to `validation_freq`; epochs where
  validation did not run are padded with `NaN` in `history.history`.
- `model.evaluate(x, y, return_metrics=True)` returns a dictionary with
  `loss`, `data_loss`, `aux_loss`, and configured metric values.
- `model.predict(x)` returns raw model outputs/logits.

Full training controls are covered in [Training Guide](TRAINING_GUIDE.md).

---

## 10. Serialization and configuration

NeuralPy saves models to `.npz` archives (no pickle):

```python
model.save("model.npz")
restored = nf.load_model("model.npz")
```

A neural-network archive contains:

- `__meta__`: JSON metadata (format version, model class/config, compile
  settings, optimizer config),
- `state/<name>`: parameter and buffer arrays,
- `mask/<name>`: pruning masks when present,
- `opt/<name>/<field>`: optimizer state when saved with the optimizer.

Loading behavior:

- `load_model(path)` reconstructs the model class/config and requires NeuralPy
  metadata.
- `model.load(path)` / `load_model_weights(model, path)` load weights into an
  existing model and also support legacy key layouts.
- `model.export(path)` is `save(path, include_optimizer=False)`.
- `model.state_dict()` / `load_state_dict(state, strict=True)` work in memory.

A metadata-less legacy file such as `legacy/iris_model.npz` must be loaded into
a matching `NeuralNetwork` instance; `load_model` intentionally rejects it.
See [Checkpoints and Serialization](CHECKPOINTS_AND_SERIALIZATION.md).

---

## 11. Reproducibility

- Constructors accept `seed=` or an explicit `rng=` NumPy `Generator`. Each
  module owns its own RNG stream.
- `model.seed(seed)` reseeds all module RNGs.
- `fit(..., seed=...)` controls batch shuffling; `DataLoader(..., seed=...)`
  controls loader shuffling; augmentation helpers accept `rng=`.
- `nf.set_seed(seed)` resets the global helper RNG used when no explicit RNG is
  supplied.
- Exact reproducibility is expected for sequential fixed-seed single-process
  runs. Thread/process execution can introduce scheduling-dependent
  nondeterminism for stochastic layers.

See [Reproducibility](REPRODUCIBILITY.md) and [Thread Safety](THREAD_SAFETY.md).

---

## 12. Common pitfalls checklist

- **Forgot to compile?** `Sequential` needs `compile(...)` or a `loss=` argument
  before `fit`.
- **Put `Softmax` before `CrossEntropy`?** Remove it; cross-entropy expects raw
  logits.
- **Passed a `DataLoader` to `fit`?** `fit` expects arrays; use `train_step` in
  a manual loop.
- **Forgot `model.zero_grad()` in a manual loop?** Gradients accumulate; zero
  them before each backward pass.
- **Lost reproducibility?** Check constructor `seed=`, `fit(seed=...)`,
  `DataLoader(seed=...)`, augmentation `rng=`, and avoid thread/process
  variability when exactness matters.
- **Expected pruning or fake quantization to shrink memory?** Both keep dense
  float arrays; see [Known limitations](KNOWN_LIMITATIONS.md).
- **Expected `load_model` to read a legacy file?** Build the matching model and
  use `model.load(path)` instead.

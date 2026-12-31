# NeuralPy Usage Guide

**Version:** 2.0.0rc1 · **Python:** >= 3.9 (tested on 3.9–3.14) · **NumPy:** >= 1.24 (tested on 1.24.0–2.6.0 across the compatibility matrix) · **License:** MIT

This is the complete, standalone usage manual for NeuralPy. It covers installation, core concepts, every public module, class, method and parameter, end-to-end workflows, legacy compatibility, limitations, troubleshooting and a complete index of the 292 public exports.

> **Source of truth.** This guide is written against the package source in `neuralpy/`. Where other documentation disagrees (for example on callback types, `MemoryTracker` arguments, `register_loss` aliases, benchmark defaults or `Normalizer.inverse_transform`), the source and this guide take precedence.

---

## Table of contents

1. [Design honesty and what NeuralPy is](#1-design-honesty-and-what-neuralpy-is)
2. [Installation and verification](#2-installation-and-verification)
3. [Quick start](#3-quick-start)
4. [Core concepts and conventions](#4-core-concepts-and-conventions)
5. [Core API: `Parameter`, `Module`, `Layer`, `Model`](#5-core-api-parameter-module-layer-model)
6. [Serialization and gradient checking](#6-serialization-and-gradient-checking)
7. [Layers](#7-layers)
8. [Losses, regularizers and optimizers](#8-losses-regularizers-and-optimizers)
9. [Initialization and low-level operations](#9-initialization-and-low-level-operations)
10. [Built-in architectures](#10-built-in-architectures)
11. [Mixture-of-Experts engine](#11-mixture-of-experts-engine)
12. [Training: `Trainer`, callbacks, checkpoints, schedulers, metrics](#12-training-trainer-callbacks-checkpoints-schedulers-metrics)
13. [Data: datasets, loaders, preprocessing, augmentation](#13-data-datasets-loaders-preprocessing-augmentation)
14. [Parallel execution](#14-parallel-execution)
15. [Pruning and fake quantization](#15-pruning-and-fake-quantization)
16. [Profiling, memory accounting and benchmarking](#16-profiling-memory-accounting-and-benchmarking)
17. [Utilities: validation, RNG and logging](#17-utilities-validation-rng-and-logging)
18. [Reproducibility](#18-reproducibility)
19. [Legacy compatibility](#19-legacy-compatibility)
20. [Runnable examples](#20-runnable-examples)
21. [Known limitations](#21-known-limitations)
22. [Troubleshooting and FAQ](#22-troubleshooting-and-faq)
23. [Complete public API index (273 exports)](#23-complete-public-api-index-273-exports)
24. [Companion documentation](#24-companion-documentation)

---

## 1. Design honesty and what NeuralPy is

NeuralPy is a lightweight, modular neural-network framework built on NumPy alone (NumPy is its only runtime dependency). It provides explicit forward/backward layers, training, metrics, data utilities, serialization, common architectures (MLP, CNN, ResNet, autoencoders, VAE, Mixture-of-Experts), parallel execution facades, mask-based pruning, simulated quantization and profiling.

The design boundaries are intentional and should inform how you use it:

- **No autograd.** Every layer implements `forward` and `backward` explicitly. Gradients are accumulated into `Parameter.grad`; custom modules must write their own backward pass and can be verified numerically.
- **No GPU, mixed precision, sparse kernels or integer inference.** Everything runs on CPU with NumPy/BLAS, primarily in `float64`.
- **Pruning is mask-based.** Pruned weights are set to zero and stay zero across optimizer steps, but dense arrays and matrix shapes are unchanged. There is no memory or speed benefit from pruning.
- **Quantization is fake (simulated) and evaluation-oriented.** `quantize_model` replaces float weights with dequantized float approximations. `estimate_quantized_size` is an analytical estimate. There is no quantization-aware training and no integer storage in the model.
- **MoE saves compute, not parameter storage.** Sparse dispatch executes only selected experts, but every expert's parameters remain allocated and are saved in checkpoints.
- **No pickle.** Archives are `.npz` files containing JSON metadata and named arrays.
- **No computation graph.** Calling a module caches only the state required by its own `backward`, which clears that cache on use.

---

## 2. Installation and verification

### From a repository checkout (recommended for development)

```bash
git clone <your-repo-url> neuralpy   # or use your existing checkout
cd neuralpy

python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate

pip install -e ".[dev]"                # editable install + pytest
# or: pip install -e .
```

The repository also ships a pre-created environment. If you use it, replace `python`/`pip` with `.venv/bin/python` and `.venv/bin/pip`.

### Regular install, extras and builds

```bash
pip install .                          # wheel-style install from source
pip install ".[dev,build]"             # pytest + build/wheel/setuptools
python -m build                        # dist/neuralpy_framework-2.0.0rc1-py3-none-any.whl and .tar.gz
pip install dist/neuralpy_framework-2.0.0rc1-py3-none-any.whl
```

| Extra | Installs | Purpose |
| --- | --- | --- |
| `dev` | `pytest>=7.0` (`tomli>=2.0` on Python < 3.11) | Run the test-suite. |
| `build` | `build>=1.0`, `twine>=5.0`, `wheel`, `setuptools>=77.0` | Build and check wheels and source distributions. |

The wheel is pure Python (`py3-none-any`) and includes `neuralpy/py.typed`. The `legacy/` directory is **not** installed in the wheel or the minimal source distribution; use a repository checkout to run the legacy scripts and fixtures. The distribution name is `neuralpy-framework`; the import name remains `neuralpy`.

### From TestPyPI (current 2.0.0rc1 release candidate)

Version `2.0.0rc1` is published and verified on TestPyPI; production PyPI publication is disabled. Install the pinned release while resolving NumPy from production PyPI:

```bash
python -m pip install \
  --index-url https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple/ \
  neuralpy-framework==2.0.0rc1
```

See [docs/INSTALLATION.md](docs/INSTALLATION.md) for details and verification.

### Verify the installation

```python
import neuralpy as nf
from neuralpy import NeuralNetwork
from neuralpy.layers import Dense, ReLU
from neuralpy.optimizers import Adam
from neuralpy.losses import CrossEntropy
from neuralpy.architectures import MLP, SparseMoE

print(nf.__version__)   # 2.0.0rc1
print(len(nf.__all__))  # 292 public exports
```

Sub-packages have their own `__all__`: `neuralpy.core`, `layers`, `losses`, `optimizers`, `architectures`, `moe`, `training`, `parallel`, `data`, `profiling`, `utils`. Nearly every public name is also re-exported at the top level.

Run the tests and examples from the repository root:

```bash
.venv/bin/python -m pytest tests -q
.venv/bin/python examples/iris_legacy.py
```

---

## 3. Quick start

Train a small classifier end to end:

```python
import numpy as np
from neuralpy import MLP, Softmax

rng = np.random.default_rng(0)
X = rng.normal(size=(256, 4))
y = (X[:, 0] + X[:, 1] > 0).astype(int)       # binary labels 0 / 1

model = MLP(
    input_dim=4,
    output_dim=2,
    hidden_dims=(32, 16),
    activation="relu",
    loss="cross_entropy",
    optimizer="adam",
    lr=0.01,
    l2=1e-4,
    metrics=["accuracy"],
    seed=0,
)
history = model.fit(
    X[:200], y[:200],
    epochs=20, batch_size=32,
    val=(X[200:], y[200:]),                  # Model.fit uses val=
    log_every=10, verbose=1, seed=0,
)

logits = model.predict(X[200:])              # raw logits, shape (56, 2)
probabilities = Softmax()(logits, training=False)
accuracy = (logits.argmax(axis=1) == y[200:]).mean()

print(f"test loss={model.evaluate(X[200:], y[200:]):.4f} accuracy={accuracy:.3f}")
print(model.evaluate(X[200:], y[200:], return_metrics=True))
print(history.history.keys())                # loss, data_loss, lr, time, val_*
model.summary()
```

`train_test_split`, `StandardScaler` and `DataLoader` compose with the same model:

```python
from neuralpy.data import DataLoader, StandardScaler, train_test_split

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, seed=0)
scaler = StandardScaler().fit(X_tr)
X_tr, X_te = scaler.transform(X_tr), scaler.transform(X_te)

# fit() takes arrays, not DataLoaders. For custom batching, use train_step():
loader = DataLoader((X_tr, y_tr), batch_size=32, shuffle=True, seed=0)
for epoch in range(5):
    total, batches = 0.0, 0
    for xb, yb in loader:
        total += model.train_step(xb, yb)
        batches += 1
    print(epoch, total / batches)
```

---

## 4. Core concepts and conventions

| Concept | Meaning |
| --- | --- |
| `Parameter` | Float NumPy array with `.data`, accumulating `.grad`, `requires_grad`, `decay` (whether weight decay applies), `name`, optional boolean pruning `mask`, plus `zero_grad()`, `apply_mask()`, `copy()`. |
| `Module` | Base class for anything with `forward`/`backward`. Assigning a `Parameter`, `Module` or `ModuleList` attribute registers it; assign plain arrays with `register_buffer`. Provides traversal, `state_dict`/`load_state_dict`, train/eval modes, per-module RNG, `count_params()` and `auxiliary_loss()`. |
| `Layer(Module)` | Backwards-compatible base exposing live `params`/`grads` dictionary views. |
| `Model(Module)` | Adds compile, training/evaluation, prediction, summary, save/load, pruning and config round-tripping. |
| `Sequential(Model)` | Linear stack of layers; uncompiled until you call `compile(...)` or pass `loss=`/`optimizer=` to the constructor. |
| `NeuralNetwork(Sequential)` | Legacy-compatible list-of-layers model. With `loss=` and no optimizer, defaults to `Adam()`; with neither it stays uncompiled. |

### Forward/backward contract

- `forward(self, x, training=None, ...)` returns predictions and stores whatever cache `backward` needs. Composite modules resolve the training flag once and pass an explicit boolean to children.
- `backward(self, grad)` receives the gradient of the loss with respect to the output and returns the gradient with respect to the input. It **accumulates** parameter gradients (`+=`) rather than overwriting them.
- `Model.backward` is the same contract; call `model.zero_grad()` before a manual backward pass. `Model.train_step` and `Trainer` zero gradients for you.
- `layer(x)` goes through `Module.__call__(x, training=None)`, passing `training` down. Calling a layer directly with `training=None` uses its current mode.

### Modes

- Modules start in **eval** mode (`training == False`).
- `model.train()` / `model.eval()` recursively mutate modes and return `self`.
- Passing an explicit `training=True/False` to `forward`/`__call__` overrides the current mode for that call and propagates recursively; it does **not** permanently change modes.
- `Model.predict`, `Model.evaluate`, `Trainer.evaluate` and `evaluate_predictions` run in eval mode and restore every module's prior mode afterwards.
- `Trainer` switches to training mode each epoch.
- Dropout is inverted dropout in training mode and identity in eval mode. BatchNorm uses batch statistics (biased variance) in training mode, updates running statistics, and uses running statistics in eval mode.

### Loss and classification conventions

- Loss objects are callable: `loss(pred, target) -> (float_loss, grad_pred)`. `Model.compute_loss(pred, y)` exposes this.
- **Classification losses take raw logits** (`CrossEntropy`, `BinaryCrossEntropy`). Do not apply `Softmax`/`Sigmoid` before them. Apply `Softmax()` to `predict()` output when you need probabilities.
- `predict` returns raw model outputs; `evaluate` returns total loss by default (`loss + aux_loss`, excluding regularization? see note below) or a metric dictionary.
- Training regularization (`l1`, `l2` passed to `compile`/model constructors) applies only to parameters with `requires_grad and decay`.

### Data and dtype conventions

- Expected input ranks: vector models `(N, features)`; conv/pool/attention-free image models `(N, H, W, C)` (channels-last); sequence layers/attention `(N, T, E)`; embeddings take integer index arrays of any shape and append the embedding dimension.
- Most compute layers cast non-floating inputs to `float64`. `Parameter` coerces non-floating data to `float64` and reshapes 0-D data to `(1,)`.
- Empty batches/datasets are rejected where noted in individual APIs (for example `BatchNorm`, `LayerNorm`, `MoELayer`, losses, metrics and training). Layers that do not need batch statistics (`Dense`, `ReLU`, `Dropout`, `Softmax`) and `Model.predict` accept empty batches and return empty outputs.

### Errors and validation

NeuralPy raises explicit `TypeError`/`ValueError`/`RuntimeError` for invalid arguments, un-compiled training, calling `backward` before `forward`, invalid shapes, missing monitors, closed pools, missing files/keys and out-of-range labels. `RuntimeError` is used for state/order errors (e.g. `module.auxiliary_loss()` before forward in MoE, `backward` before `forward`, using a fitted transformer before `fit`, a closed backend).

---

## 5. Core API: `Parameter`, `Module`, `Layer`, `Model`

### 5.1 `Parameter`

```python
Parameter(data, name: str = "", requires_grad: bool = True, decay: bool = True)
```

- `data` is converted to a floating NumPy array (`float64` if not already floating). 0-D values are reshaped to `(1,)`.
- Attributes/properties: `data` (ndarray), `grad` (ndarray or `None`), `requires_grad`, `decay`, `name`, `mask` (boolean ndarray or `None`), `shape`, `ndim`, `size`, `dtype`.
- Methods:
  - `zero_grad()` — set `grad` to zeros (same shape/dtype as `data`).
  - `apply_mask()` — zero `data` where `mask` is `False`; no-op without a mask.
  - `copy()` — independent copy of data/flags/name/mask.
- Optimizers skip parameters with `requires_grad=False`. Masked entries are re-applied after every optimizer update.
- `decay` controls eligibility for weight decay and L1/L2 regularization. Weights default to `decay=True`; biases, normalization scales and embeddings are configured with `decay=False` by their modules.
- Parameter names are derived from the attribute path in the owning module (e.g. `layers.0.W`).

### 5.2 `Module`

`Module()` is the registration and traversal base class.

Registration and structure:

- Assigning a `Parameter` or `Module` as an attribute registers it. Assigning a plain array does not.
- `register_parameter(name, data, requires_grad=True, decay=True) -> Parameter` — create and register a parameter attribute.
- `register_buffer(name, value) -> np.ndarray` — store a non-trainable persistent array (e.g. running statistics). Buffers are included in `state_dict()` and are shape-validated on later assignment.
- Assign lists of modules inside `ModuleList`, not plain Python lists, to register them (use `register_buffer` for fixed arrays).

Traversal and counting:

- `named_parameters(prefix="")` / `parameters()` — parameters deduplicated by identity.
- `named_buffers(prefix="")` / `buffers()`.
- `named_modules(prefix="")` / `modules()` — includes `self` with name `""`; deduplicated by identity.
- `children()` — direct child modules.
- `count_params(trainable_only=True) -> int`.

State and execution:

- `forward(*args, **kwargs)` / `backward(grad)` — implement in subclasses; base `forward` raises `NotImplementedError`.
- `__call__(*args, training=None, **kwargs)` — invokes `forward`; passing `training` overrides and propagates the mode.
- `train(mode=True)` / `eval()` — recursively set/return `self`; `training` property reads the module's current mode.
- `zero_grad()` — zero gradients of all parameters.
- `state_dict() -> dict` — name-keyed views of all parameters and buffers (not pruning masks). Arrays are shared with the module (PyTorch convention); use `{k: v.copy() for k, v in state_dict().items()}` for an independent snapshot.
- `load_state_dict(state, strict=True)` — exact-shape load; raises on missing/unexpected keys when `strict=True`; re-applies existing pruning masks to loaded weights.
- `seed(seed)` — reseed this module's private RNG; returns `self`.
- `rng` property — module's private `numpy.random.Generator`.
- `auxiliary_loss() -> float` — module-specific auxiliary loss (default `0.0`); composites sum children.
- `extra_repr() -> str` — short config string used in `repr`.
- `get_config() -> dict` — serialisable config; the base implementation raises `NotImplementedError` so custom modules must implement it if they need `from_config`.
- Class method `from_config(config)` is defined on `Model`/`Architecture`/serialisable layers; base `Model.from_config` raises.

Module-level conventions:

- Composite modules that use `training` should resolve it once (`self._resolve_training(training)`) and pass the resolved boolean to children so an explicit argument overrides every descendant's mode.
- Per-module RNG streams mean constructing one seeded model does not disturb another; `seed` is passed down to children at construction.

### 5.3 `ModuleList`

```python
ModuleList(modules=None)
```

Ordered container of child modules named `"0"`, `"1"`, ... Supports `append(module)`, `extend(modules)`, indexing/slicing, item assignment, `len()` and iteration. Out-of-range integer indices raise `IndexError`; non-integer indices raise `TypeError`. `forward(x)` applies modules in order, so a `ModuleList` can be called as a sequential block. `get_config()` returns a list of child configs.

### 5.4 `Layer`

`Layer(Module)` is the legacy-compatible layer base. In addition to `Module` API it exposes live `params` and `grads` dictionary-style views (`_ParamView`):

```python
dense = Dense(4, 2, seed=0)
dense.params["W"].data           # read/write underlying Parameter
dense.grads["W"] += grad_W       # accumulate into the parameter's grad
```

The views are backed by the underlying `Parameter` objects; they are not separate copies. Modern code should use named attributes (`dense.W`, `dense.b`) and `Parameter.grad`.

### 5.5 `Model`

```python
Model(loss=None, optimizer=None, name: str | None = None)
```

Base class for trainable models; subclass it (or `Architecture`) and implement `forward`/`backward` plus optional `get_config`/`from_config`.

#### Compilation

```python
model.compile(optimizer=None, loss=None, metrics=None, l1=0.0, l2=0.0)
```

- Requires **both** a loss and an optimizer. Passing only one raises; when recompiling, unresolved values fall back to the model's existing ones and changes are validated atomically before mutating.
- `loss` accepts a `Loss` instance, a string alias registered in the loss registry, or a callable `(pred, target) -> (loss, grad)`.
- `optimizer` accepts an `Optimizer` instance, a registered class/factory, or a string alias.
- `metrics` accepts a list/string/metric instance/callable; strings resolve via `get_metric`. Default metrics are derived from the loss at evaluation time if not configured.
- `l1` and `l2` must be non-negative. They add `l1 * Σ|w|` and `0.5 * l2 * Σw²` respectively over trainable `decay=True` parameters, with gradients `l1*sign(w)` and `l2*w`.
- After `compile`, `model.optimizer`, `model.loss_fn`, `model.metrics`, `model.l1`, `model.l2` are available. `NeuralNetwork(layers, loss=...)` auto-compiles with `Adam()` when only a loss is supplied; `Sequential`/architectures compile automatically when a loss is supplied or defaulted.

#### Forward, loss and gradients

- `forward(x, training=None)` — model output; implement in subclasses.
- `compute_loss(pred, y)` — returns `(data_loss, grad_pred)` from the configured loss.
- `regularization_loss(add_grads=False)` — returns `l1*Σ|w| + 0.5*l2*Σw²` over trainable `decay=True` parameters; when `add_grads=True`, also adds the corresponding gradients into `Parameter.grad`.
- `total_auxiliary_loss()` — sum of `auxiliary_loss()` over all modules (e.g. MoE load-balancing terms; VAE includes its KL term directly in `compute_loss`).
- `loss_and_gradients(x, y, training=True)` — zeroes gradients, runs forward/compute_loss/backward, adds auxiliary and regularization gradients, and returns a dictionary with `loss`, `data_loss`, `aux_loss`, `reg_loss`, `output`. `loss = data_loss + aux_loss + reg_loss`.
- `train_step(x, y)` — full step: `zero_grad → forward(training=True) → compute_loss → backward → auxiliary/regularization grads → optimizer.step`; returns the total loss (`data + aux + reg`, no regularization term when zero). Used by manual loops.
- `zero_grad()` — zero all parameter gradients.

#### `Model.fit`

```python
fit(
    X, y=None,
    epochs=100, batch_size=32,
    val=None, log_every=10,
    *,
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

Delegates to `Trainer`. Key points:

| Parameter | Meanings and rules |
| --- | --- |
| `X`, `y` | NumPy arrays (or array-likes). `y` may be `None` only for self-supervised models (`Autoencoder`, `DenoisingAutoencoder`, `VariationalAutoencoder`), where targets default to `X`. **`fit` does not accept a `DataLoader`.** |
| `epochs`, `batch_size` | Positive integers. |
| `val=(X_val, y_val)` | Explicit validation arrays. For self-supervised models `val=(X_val, None)` is allowed. Mutually exclusive with `validation_split`. |
| `validation_split` | Fraction in `[0, 1)` held out from the training arrays using the trainer's seeded shuffle RNG. |
| `validation_freq` | Evaluate validation every N epochs. `ReduceLROnPlateau` requires `validation_freq=1`. In `History`, validation keys on skipped epochs are `NaN`, so every list stays aligned with `history.epoch`; callbacks ignore non-finite monitored values. |
| `shuffle` | Shuffle training indices each epoch with the seeded trainer RNG. |
| `seed` | Seeds the trainer's batch-shuffling/validation-split RNG (not model weight init). |
| `callbacks` | Iterable of **`Callback` instances** — classes or plain functions are rejected with `TypeError`. |
| `scheduler` | Scheduler instance; stepped once per epoch after validation metrics (see §12). |
| `early_stopping` | `EarlyStopping`/`Callback` instance, `True` (auto-created on `val_loss` if validation exists else `loss`), or `None`. |
| `clipnorm`, `clipvalue` | Global gradient-norm or per-element gradient-value clipping; must be positive. |
| `gradient_accumulation_steps` | Accumulate gradients over this many mini-batches per optimizer step; loss is weighted by micro-batch sample counts. |
| `restore_best_weights` | With `validation_freq=1`, restore the best validation-loss model state at the end, unless a callback changed/restored model state during `on_train_end` or an `EarlyStopping` callback owns restoration (callbacks win). |
| `log_every`, `verbose` | Logging cadence (non-negative int or `None`) and verbosity (`0` quiet). |
| `parallel` | A `DataParallelRunner` wrapping the **same model instance**. |
| model state | Model must be compiled (or have default loss/optimizer auto-compiled). |

Return value: a `History` list (per-epoch training `loss` values) with `.history` dict, `.epoch`, `.params`, `.best`, `.best_epoch`, `.stopped_epoch`. Training keys are `loss`, `data_loss`, `lr`, `time`; `aux_loss` and `reg_loss` appear only when nonzero. Validation adds `val_loss`, `val_data_loss`, `val_aux_loss` and validation metric keys such as `val_accuracy`. Training-set metrics are not computed per epoch.

`Trainer.evaluate`/`evaluate_predictions` computes `loss = data_loss + aux_loss` (no regularization), and if `return_metrics`/metrics configured, evaluation includes `loss`, `data_loss`, `aux_loss` and metric entries. `Model.evaluate(..., return_metrics=True)` uses the model's configured metrics or the `metrics=` override and excludes `reg_loss` from the reported loss. Regularization is still added only during training steps.

#### `predict` and `evaluate`

```python
pred = model.predict(x, batch_size=None)
```

Runs eval-mode batched forward passes and restores modes; returns concatenated raw outputs. `batch_size=None` evaluates all samples at once.

```python
loss = model.evaluate(x, y, batch_size=None, return_metrics=False, metrics=None)
```

- Default returns a float: mean `data_loss + aux_loss` (plus auxiliary, no regularization term).
- `return_metrics=True` returns a dict: `{"loss": ..., "data_loss": ..., "aux_loss": ..., <metric>: ...}`. Metrics come from the model's `metrics` configuration (or default metrics for the loss), unless `metrics=` is supplied.
- For self-supervised models, `Autoencoder`/VAE `evaluate` accepts `y=None`.

#### `summary`

```python
text = model.summary(input_shape=None, print_fn=print)
```

Prints (via `print_fn`) and returns a table string. If `input_shape` is given and the model has a top-level `ModuleList` named `layers` (e.g. `Sequential`, `MLP`, CNN classifiers), it probes the layers to show output shapes; otherwise falls back to module/parameter counts. `print_fn=None` suppresses output while still returning the string.

#### Config round-trip

- `get_config() -> dict` — JSON-serialisable description (architecture/config/loss/optimizer/etc.). `Sequential` round-trips layers via `layer_to_config`/`layers_from_config`.
- `cls.from_config(config)` — reconstructs a new model of that class. The base `Model.from_config` raises `NotImplementedError`; use it on built-in architectures/`Sequential`.

#### Model pruning and saving shortcuts

- `model.prune(amount, dim=None, method="magnitude", include_bias=False, accumulate=True) -> dict` — see §15.
- `model.save(path, include_optimizer=True)`, `model.load(path, strict=True, load_optimizer=True)`, `model.export(path, include_optimizer=False)` — see §6.

### 5.6 `Sequential`

```python
Sequential(layers=None, loss=None, optimizer=None, name: str | None = None)
```

- `layers` is an iterable of `Module`s (converted to a `ModuleList`; `add(layer)` appends and returns `self`).
- `forward(x, training=None)` applies layers in order; `backward(grad)` reverses through them.
- `get_config()` stores layer configs and model settings; `from_config(config)` rebuilds via `layers_from_config`.
- Auto-compiles only if a loss/optimizer is supplied; otherwise call `compile(...)`.

```python
import numpy as np
from neuralpy import Sequential, Dense, ReLU, BatchNorm, Dropout, CrossEntropy

model = Sequential([
    Dense(8, 64, seed=0), BatchNorm(64), ReLU(), Dropout(0.1, seed=0),
    Dense(64, 32, seed=1), ReLU(), Dense(32, 3, seed=2),
])
model.compile(optimizer="adamw", loss="cross_entropy", metrics=["accuracy"], l2=1e-4)
```

### 5.7 `NeuralNetwork`

```python
NeuralNetwork(layers, loss=None, optimizer=None, name: str | None = None)
```

Legacy-compatible subclass of `Sequential`.

- `layers` is required: `NeuralNetwork(None)` raises `TypeError("NeuralNetwork requires a list of layers")`.
- With `loss=` and `optimizer=None`, defaults to `Adam()`, matching the original API. With no loss it stays uncompiled; with both it compiles.
- `forward`/`predict` return raw logits. `load(path)` maps legacy weight keys (`0_W`, `0_b`, ...) into the module tree.

---

### 5.8 Minimal custom model

```python
import numpy as np
from neuralpy import Model, Parameter, Dense, ReLU, grad_check_model

class TwoLayerModel(Model):
    def __init__(self, n_in=3, n_hidden=8, n_out=1, seed=0):
        super().__init__()
        self.fc1 = Dense(n_in, n_hidden, seed=seed)
        self.act = ReLU()
        self.fc2 = Dense(n_hidden, n_out, seed=seed + 1)

    def forward(self, x, training=None):
        training = self._resolve_training(training)
        h = self.act(self.fc1(x, training=training), training=training)
        return self.fc2(h, training=training)

    def backward(self, grad):
        return self.fc1.backward(self.act.backward(self.fc2.backward(grad)))

    def get_config(self):
        return {"n_in": self.fc1.n_in, "n_hidden": self.fc1.n_out, "n_out": self.fc2.n_out}

    @classmethod
    def from_config(cls, config):
        return cls(**config)

model = TwoLayerModel()
model.compile(optimizer="adam", loss="mse", metrics=["mse"])
x = np.random.default_rng(0).normal(size=(16, 3))
y = np.random.default_rng(1).normal(size=(16, 1))
report = model.loss_and_gradients(x, y)
assert report["loss"] > 0
```

`Dense` exposes `.n_in`/`.n_out` (and `W`, `b`). You can also inspect `model.named_parameters()`.

## 6. Serialization and gradient checking

### 6.1 `.npz` archive format

NeuralPy never pickles. A saved model is a `.npz` archive (not compressed by default) containing:

| Key | Content |
| --- | --- |
| `__meta__` | JSON metadata: `format`, `format_version`, `model_class`, `config`, `loss`, `optimizer`, `l1`, `l2`. |
| `state/<name>` | Parameter and buffer arrays keyed by dotted module path (e.g. `layers.0.W`). |
| `mask/<name>` | Boolean pruning masks; **authoritative on load**. |
| `opt/<name>/<field>` | Optimizer state arrays (moments, step counters) when saved with optimizer state. |

Rules:

- A path with no suffix gets `.npz` appended. Any other suffix (e.g. `.pkl`, `.h5`, `.bin`) is rejected with `ValueError`. Parent directories are **not** created by `save_model`/`Model.save`/`export`; create them first.
- `save_model(model, path, include_optimizer=True) -> str` writes the archive and returns the resolved path string.
- `load_model(path, strict=True)` requires `__meta__` metadata with `config` and reconstructs the class via `from_config`, then loads weights. Only built-in loss and optimizer classes are reconstructible; unknown/custom classes cannot be revived by `load_model`.
- `load_model_weights(model, path, strict=True, load_optimizer=True)` loads into an existing instance. Works for both metadata archives and legacy weight archives. If the archive carries optimizer state and metadata identifies a different optimizer class than `model.optimizer`, it raises `ValueError` unless `load_optimizer=False`. Optimizer state is only loaded if the model already has an optimizer.
- `model.load(path, strict=True, load_optimizer=True)` is the method form.
- Stored masks are authoritative: when an archive contains mask entries, they replace/set parameter masks; parameters without stored masks are cleared when any masks are present. `Module.load_state_dict` also re-applies existing parameter masks.
- `model.save(path, include_optimizer=True)` and `model.export(path, include_optimizer=False)` are shortcuts (`export` is not ONNX/TorchScript; it is a weights-and-config `.npz` archive).
- `state_dict()`/`load_state_dict()` are the in-memory equivalents (parameters + buffers only; masks separate; strict key check by default; exact shapes required).

```python
import os
import numpy as np
from neuralpy import MLP, load_model, load_model_weights, save_model

os.makedirs("artifacts", exist_ok=True)
model = MLP(4, 2, hidden_dims=(32, 16), loss="cross_entropy",
            optimizer="adam", lr=0.01, l2=1e-4, metrics=["accuracy"], seed=0)
X = np.random.default_rng(0).normal(size=(16, 4))
model.save("artifacts/model.npz")
restored = load_model("artifacts/model.npz")
assert np.allclose(restored.predict(X), model.predict(X))

model.export("artifacts/weights_only.npz")
rebuilt = type(model).from_config(model.get_config())
load_model_weights(rebuilt, "artifacts/model.npz")
rebuilt.load("artifacts/model.npz", load_optimizer=False)

state = model.state_dict()
clone = type(model).from_config(model.get_config())
clone.load_state_dict(state, strict=True)
```

### 6.2 Gradients and numerical checks

```python
numerical_gradient(func, x, eps=1e-06) -> np.ndarray
grad_check_layer(layer, x, grad_output=None, eps=1e-06, rtol=1e-05, atol=1e-07, training=True, seed=0) -> dict
grad_check_model(model, x, y, eps=1e-06, rtol=1e-05, atol=1e-07, training=True, max_params=None) -> dict
format_grad_check(report) -> str
```

- `numerical_gradient(func, x, eps=1e-6)` computes central finite differences of a scalar function `func(x)`.
- `grad_check_layer` checks parameter gradients and input gradients (if the input is floating point; integer inputs such as embedding indices skip the input check). It captures and restores RNG/buffer state, clears gradients on exit, uses a deterministic probe output unless `grad_output` is supplied, and works with `training=True` (default) so stochastic layers are handled consistently.
- `grad_check_model` checks parameter gradients of the **data loss plus auxiliary loss plus configured L1/L2 regularization** with respect to parameters only. `max_params=None` checks all parameters; pass an integer to sample/limit the number checked.
- Both return a report dictionary with `passed`, `max_abs_error`, `max_rel_error`, `num_checked`, `non_smooth`, `failures` (plus layer-specific details). Perturbations that straddle a non-smooth point (such as a ReLU kink) are detected from the forward/backward finite-difference disagreement, counted in `non_smooth`, and excluded from the pass/fail comparison. `format_grad_check(report)` renders a readable summary including the non-smooth count.
- For `CrossEntropy`/`BinaryCrossEntropy`, provide targets the loss accepts (integer labels or soft targets for CE; `[0, 1]` targets for BCE).

```python
from neuralpy import Sequential, Dense, ReLU, grad_check_layer, grad_check_model, format_grad_check

x = np.random.default_rng(0).normal(size=(4, 3))
layer = Dense(3, 4, seed=0)
rep = grad_check_layer(layer, x)
assert rep["passed"], format_grad_check(rep)

model = Sequential([Dense(3, 8, seed=0), ReLU(), Dense(8, 1, seed=1)])
model.compile(optimizer="adam", loss="mse", l2=1e-3)
rep = grad_check_model(model, x, np.ones((4, 1)))
assert rep["passed"], format_grad_check(rep)
```

---

## 7. Layers

All layers live in `neuralpy.layers` and are re-exported at top level. Every layer inherits `Module`/`Layer` (registration, state, modes, config).

### 7.1 Dense and activations

```python
Dense(n_in, n_out, init="he", bias=True, rng=None, seed=None, gain=1.0, init_scale=None, init_value=None)
```

- `y = x @ W + b`, applied to the last axis; leading dimensions are preserved. `W` has shape `(n_in, n_out)`, `b` `(n_out,)`; `b` is omitted when `bias=False`.
- `init` accepts any name in the initializer registry; `gain`, `init_scale`, `init_value` configure the initializer. `seed` creates a private generator; `rng` accepts an existing `Generator`.
- `get_config()` round-trips the layer.

Activation layers (no parameters; `axis` only on `Softmax`):

| Layer | Constructor | Forward/backward notes |
| --- | --- | --- |
| `ReLU` | `ReLU()` | Caches `x > 0` mask; gradient masked. |
| `LeakyReLU` | `LeakyReLU(alpha=0.01)` | Slope 1 for `x > 0`, `alpha` otherwise; `alpha` must be finite. |
| `Sigmoid` | `Sigmoid()` | Numerically stable sigmoid. |
| `Tanh` | `Tanh()` | `tanh`; gradient `1 - tanh²`. |
| `Softmax` | `Softmax(axis=-1)` | Numerically stable softmax along `axis`. |
| `GELU` | `GELU()` | Tanh approximation of GELU. |
| `Identity` | `Identity()` | Pass-through. |

```python
get_activation(spec)
```

Resolves a name (`"relu"`, `"leaky_relu"`, `"sigmoid"`, `"tanh"`, `"softmax"`, `"gelu"`, `"linear"`/`"identity"`/`"none"`), an already-constructed layer instance, or `None` (no activation, returns `None`). Unknown names raise `ValueError`.

### 7.2 Regularization layers

```python
Dropout(p=0.5, rng=None, seed=None)
```

- Inverted dropout: scales surviving units by `1/(1-p)` in training mode; identity in eval mode. `p` must be in `[0, 1)` (so `p=1` is rejected). Uses its own RNG; `seed` seeds it.

```python
BatchNorm(num_features, momentum=0.9, eps=1e-05, affine=True, track_running_stats=True)
```

- Normalizes the **last axis**, which must equal `num_features`. Works for 2-D and higher-rank inputs.
- Training: normalizes with batch mean and **biased** variance (`ddof=0`); updates running mean/var buffers with `momentum * old + (1 - momentum) * batch` (i.e., `momentum` is the weight on the old running statistic). A single-sample batch is allowed and remains well defined via `eps` (`std = sqrt(var + eps)`).
- Eval: uses running statistics when `track_running_stats=True`; otherwise batch statistics. `affine=True` adds trainable `gamma`/`beta` with `decay=False`; `gamma` initialised to ones, `beta` to zeros.
- Running stats are registered buffers and are saved in checkpoints/state dicts.

```python
LayerNorm(normalized_shape, eps=1e-05, elementwise_affine=True)
```

- Normalizes over the last `normalized_shape` axes (int or tuple summing to the trailing axes). Useful for `(N, T, E)` and `(N, E)`. `elementwise_affine=True` adds trainable `gamma`/`beta` (`decay=False`).

```python
Flatten(start_dim=1)
```

- Collapses dimensions from `start_dim` onward, preserving leading axes (default keeps batch axis 0). Backward restores the original input shape.

### 7.3 Convolution, pooling and image shapes

Conventions: inputs are channels-last **NHWC** `(N, H, W, C)`. `Conv2D` weights have shape `(kh, kw, in_channels // groups, out_channels)`.

```python
Conv2D(in_channels, out_channels, kernel_size=3, stride=1, padding=0, dilation=1,
       groups=1, use_bias=True, init="he", rng=None, seed=None)
```

- `kernel_size` may be int or pair (the constructor validates and stores it); supports stride, zero padding, dilation and grouped convolution. `in_channels` and `out_channels` must be divisible by `groups` appropriately.
- Output spatial size uses `conv_output_size(size, kernel, stride, padding, dilation) = floor((size + 2*padding - dilation*(kernel-1) - 1)/stride) + 1`; too-small inputs raise.
- Uses `im2col`/`col2im` + matrix multiplication; caches column matrices for backward.

```python
MaxPool2D(pool_size=2, stride=None, padding=0)
AvgPool2D(pool_size=2, stride=None, padding=0)
GlobalAveragePooling2D()
```

- Pool sizes/stride/padding may be int or pair (padding non-negative). Stride defaults to `pool_size`.
- `MaxPool2D`: ties send the gradient to the first maximum (row-major kernel scan); padding uses `-inf`.
- `AvgPool2D`: padded positions are excluded from the average denominator.
- `GlobalAveragePooling2D`: averages `(N, H, W, C) -> (N, C)`; backward broadcasts evenly.

### 7.4 Embedding and sequence layers

```python
Embedding(num_embeddings, embedding_dim, init="normal", init_scale=0.01, rng=None, seed=None)
```

- Maps integer indices (any shape) to dense vectors by appending `embedding_dim`. Weight shape `(num_embeddings, embedding_dim)`, `decay=False` by default. Indices must be integer-valued within `[0, num_embeddings)`. Backward scatters-adds gradients (repeated indices accumulate) and does not produce an input gradient.

```python
MultiHeadAttention(embed_dim, num_heads, dropout=0.0, bias=True, causal=False, rng=None, seed=None)
```

- Self-attention over `(batch, seq, embed_dim)`; `embed_dim` must be divisible by `num_heads`. `dropout` applies to attention probabilities during training (`[0, 1)`).
- `forward(x, training=None, mask=None)`: `mask` is boolean and broadcastable to `(batch, heads, seq, seq)`, where `True` **keeps** (allows attending to) a key and `False` masks it out. `causal=True` applies a lower-triangular keep mask (position `t` attends to `<= t`). Empty sequences raise.
- Internally projects Q/K/V/out with bias-free/bias-controlled `Dense` layers; `get_config` stores `embed_dim`, `num_heads`, `dropout`, `bias`, `causal`.

```python
TransformerBlock(embed_dim, num_heads, mlp_dim=None, dropout=0.0, activation="gelu", causal=False, rng=None, seed=None)
```

- Pre-norm encoder block: `x + attn(norm1(x))` then `h + ffn(norm2(h))`, where the FFN is `Dense → activation → Dense`. `mlp_dim` defaults to `4 * embed_dim`. `dropout` is used in attention and after both residual branches. `forward(x, training=None, mask=None)` forwards `mask` to attention. `activation=None` or linear-only names fall back to `"gelu"` for the FFN.

### 7.5 Residual blocks and normalization helper

```python
Residual(block, shortcut=None)
```

- Computes `block(x) + shortcut(x)` (identity if `shortcut is None`). Shapes must match; pass a projection (e.g. `Dense`) otherwise. Both `block` and `shortcut` must be `Module`s. `get_config()` serialises child configs.

```python
ResidualMLPBlock(dim, hidden_dim=None, activation="relu", dropout=0.0,
                 norm="layernorm", init="he", rng=None, seed=None)
```

- Pre-norm residual MLP block: normalizes input (`norm` via `resolve_norm`), applies `Dense(dim, hidden_dim or dim) → activation → dropout → Dense(hidden_dim or dim, dim)`, and adds the input. `norm="layernorm"` is the default; `None` disables normalization.

```python
resolve_norm(norm, num_features)
```

- Returns `None`, a `Module` instance unchanged, or a normalization layer for `norm` strings: `"batchnorm"`/`"bn"`/`"batch_norm"` → `BatchNorm(num_features)`; `"layernorm"`/`"ln"`/`"layer_norm"` → `LayerNorm(num_features)`; `"none"`/`""` → `None`. Unknown strings/other types raise.

---

## 8. Losses, regularizers and optimizers

### 8.1 Losses (`neuralpy.losses`)

All losses subclass `Loss` and are callable as `loss(pred, target) -> (float, grad_pred)`; they validate shapes and raise `ValueError`/`TypeError` on invalid inputs (empty batches, wrong ranks, out-of-range labels).

| Loss | Constructor | Behaviour |
| --- | --- | --- |
| `MSE` | `MSE()` | Mean squared error `mean((pred - target)²)`, gradient `2*(pred-target)/size`. Aligns `(N,1)` predictions with `(N,)` targets. |
| `MAE` | `MAE()` | Mean absolute error; gradient `sign(pred-target)/size`; same alignment. |
| `Huber` | `Huber(delta=1.0)` | Quadratic (`0.5*d²`) when `|d| <= delta`, linear (`delta*(|d|-0.5*delta)`) otherwise; `delta` must be positive. |
| `CrossEntropy` | `CrossEntropy(label_smoothing=0.0, class_weights=None, ignore_index=None)` | Raw logits with shape `(N, C)`; targets are 1-D integer class labels **or** `(N, C)` soft targets whose rows sum to 1. Supports label smoothing, class weights (per-class array) and ignoring a class index. Requires non-empty batches and validates label ranges. |
| `BinaryCrossEntropy` | `BinaryCrossEntropy()` | Raw logits; targets in `[0, 1]`; accepts predictions `(N,)` or `(N, 1)` with matching targets; uses numerically stable `logaddexp`. |

Registry and helpers:

```python
register_loss(name, factory)           # registers a lower-case name -> factory; no aliases argument
list_losses() -> list[str]             # sorted registered names (including built-in aliases)
get_loss(name, **kwargs) -> Loss       # instantiate a registered loss by name
resolve_loss(spec)                     # Loss instance, registered string name, or callable -> loss
```

Built-in registered aliases include:

- Regression: `mse`, `mean_squared_error`, `l2_loss` → `MSE`; `mae`, `mean_absolute_error`, `l1_loss` → `MAE`; `huber` → `Huber`.
- Classification: `cross_entropy`, `categorical_cross_entropy`, `ce` → `CrossEntropy`; `binary_cross_entropy`, `bce`, `bce_with_logits` → `BinaryCrossEntropy`.
- `resolve_loss` accepts already-instantiated `Loss` objects or arbitrary callables so custom losses need no registration; register only to use string names.

### 8.2 Regularizers and penalties

```python
L1Regularizer(strength=0.01, decay_only=True)
L2Regularizer(strength=0.01, decay_only=True)
WeightDecay(strength=0.01, decay_only=True)     # alias of L2Regularizer
```

These objects can be called on a `Parameter`, a `Module`, or iterables of them:

- `loss(target) -> float` — L1: `strength * Σ|w|`; L2/WeightDecay: `0.5 * strength * Σw²`.
- `add_grads(target)` — accumulates `strength*sign(w)` (L1) or `strength*w` (L2) into gradients.
- `__call__(target)` — evaluates and returns the penalty and adds gradients appropriately for standalone use with an optimizer.
- Non-trainable parameters are skipped; with `decay_only=True`, parameters with `decay=False` are skipped.

```python
l1_penalty(parameters, strength=1.0) -> float
l2_penalty(parameters, strength=1.0) -> float
```

Functional helpers computing the penalties **without mutating gradients**. `Model.compile(..., l1=..., l2=...)` is the usual way to add weight penalties during training; `l1_penalty`/`l2_penalty` are useful for reporting.

### 8.3 Optimizers (`neuralpy.optimizers`)

```python
Optimizer(lr=0.001, weight_decay=0.0)
```

Base class. Common methods (inherited by all optimizers):

- `step(target)` — applies one update to a `Parameter`, `Module`/`Model`, or iterable thereof. Masked entries stay zero; parameters with `requires_grad=False` are skipped. Weight decay applies to parameters with `decay=True` (and finiteness/shape validation applies).
- `zero_grad(target)` — zero gradients on target.
- `state_dict()` / `load_state_dict(state)` — serialisable optimizer state keyed by parameter name (moments, step counters, hyperparameters; actual state arrays are empty until the first step).
- `get_config()` — hyperparameter dict.

| Optimizer | Constructor | Notes |
| --- | --- | --- |
| `SGD` | `SGD(lr=0.1, momentum=0.0, weight_decay=0.0, dampening=0.0, nesterov=False)` | Coupled L2 weight decay added to gradients on `decay=True` parameters; momentum buffer; Nesterov supported. |
| `RMSProp` | `RMSProp(lr=0.01, alpha=0.99, eps=1e-08, weight_decay=0.0, momentum=0.0, centered=False)` | Exponential moving average of squared gradients; optional momentum and centered RMS estimate. |
| `Adam` | `Adam(lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.0, amsgrad=False)` | Bias-corrected first/second moments; L2 weight decay through gradients on `decay=True` params. |
| `AdamW` | `AdamW(lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.01, amsgrad=False)` | Decoupled weight decay, applied directly to `decay=True` parameters. |

- String aliases: `sgd`, `rmsprop`/`rms_prop`, `adam`, `adamw`.
- **Legacy migration note:** legacy `Adam(weight_decay=...)` applied decoupled decay only to arrays named `"W"`. NeuralPy `Adam` applies L2 decay to all `decay=True` parameters; use `AdamW` for decoupled decay.
- Optimizer state is keyed by parameter name and saved in checkpoints/archives (when included).

Gradient helpers:

```python
compute_grad_norm(parameters, norm_type=2.0) -> float
clip_grad_norm_(parameters, max_norm, norm_type=2.0) -> float
clip_grad_value_(parameters, clip_value) -> None
```

- `compute_grad_norm` supports `norm_type` 1, 2, any positive p, and `inf`; returns `0.0` when no gradients exist.
- `clip_grad_norm_` rescales all gradients in place if the global norm exceeds `max_norm` and returns the pre-clip norm.
- `clip_grad_value_` clamps each gradient element to `[-clip_value, clip_value]`.
- `fit`/`Trainer` expose these as `clipnorm`/`clipvalue`; both must be positive.

Registry:

```python
register_optimizer(name, factory)
list_optimizers() -> list[str]
get_optimizer(name, **kwargs) -> Optimizer
resolve_optimizer(spec)     # Optimizer instance, registered string name, or class -> instance
```

---

## 9. Initialization and low-level operations

### 9.1 Weight initialization (`neuralpy.core.initialization`)

```python
KNOWN_INITS                       # canonical name -> initializer function mapping
resolve_init_name(init) -> str    # canonicalises an alias; unknown names raise ValueError
compute_fans(shape, fan_in=None, fan_out=None) -> tuple[int, int]
initialize_weights(shape, init="he", rng=None, fan_in=None, fan_out=None,
                   gain=1.0, scale=None, value=None) -> np.ndarray
```

- `KNOWN_INITS`/`resolve_init_name` aliases: `he`/`he_normal`/`kaiming`/`kaiming_normal`; `he_uniform`/`kaiming_uniform`; `xavier`/`xavier_normal`/`glorot`/`glorot_normal`; `xavier_uniform`/`glorot_uniform`; `lecun`/`lecun_normal`; `lecun_uniform`; `orthogonal`; `zeros`/`zero`; `ones`/`one`; `constant`/`const`; `normal`/`gaussian`; `uniform`.
- `compute_fans`: a 1-D shape `(n,)` returns `(n, n)`; a 2-D shape `(rows, cols)` returns `(rows, cols)` (dense `(fan_in, fan_out)`). For convolution-style shapes (`ndim >= 3`, `(kh, kw, in_channels_per_group, out_channels)`), `fan_in = prod(shape[:-1])` and `fan_out = fan_in * out_channels / in_channels_per_group` (integer division guarded by `max(..., 1)`). Passing both `fan_in` and `fan_out` overrides the estimate and returns them unchanged.
- Initializer functions: `xavier_normal`, `xavier_uniform`, `he_normal`, `he_uniform`, `lecun_normal`, `lecun_uniform`, `orthogonal`, `zeros`, `ones`, `constant`, `normal`, `uniform`. Each accepts `(shape, rng=None, ...)` plus the relevant scale/fan/gain parameters.
  - `normal(shape, rng=None, std=0.01, mean=0.0, gain=1.0, ...)` and `uniform(shape, rng=None, limit=0.05, gain=1.0, ...)` are explicit-scale initializers.
  - `constant(shape, value=0.0, ...)`, `zeros`, `ones`.
  - `orthogonal` generates a (semi-)orthogonal matrix scaled by `gain`.
- `initialize_weights` dispatches by canonical name; `scale` overrides the standard deviation/limit for normal/uniform-like initializers; `value` is used for constant initializers. `rng` defaults to NeuralPy's global RNG helper (`get_global_rng()`), and none of the functions mutate `rng` when an explicit generator is passed? They do consume it as expected.

```python
import numpy as np
from neuralpy import KNOWN_INITS, initialize_weights, compute_fans

W = initialize_weights((4, 8), init="he", rng=np.random.default_rng(0))
print(W.shape, compute_fans(W.shape))    # (4, 8) (4, 8)
```

### 9.2 Operations (`neuralpy.core.operations`)

Dense-array primitives used by layers and available publicly:

```python
sigmoid(x)
softmax(x, axis=-1)
log_softmax(x, axis=-1)
one_hot(labels, num_classes)          # 1-D integer labels -> (N, num_classes) float array
im2col(x_padded, kh, kw, stride, dilation, out_h, out_w)   # -> (N, out_h, out_w, kh*kw*C)
col2im(cols, x_shape, kh, kw, stride, dilation, padding, out_h, out_w)
conv_output_size(size, kernel, stride=1, padding=0, dilation=1) -> int
conv2d_forward(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1) -> (out, cache)
conv2d_backward(grad, cache) -> (dx, dweight, dbias)
```

- `conv2d_forward` expects 4-D NHWC `x`, weight `(kh, kw, C/groups, out_channels)`, optional bias `(out_channels,)`, and returns `(out, cache)` where `cache` is opaque and passed to `conv2d_backward`. `conv2d_backward` returns gradients in the same shapes (`dbias` is `None` if no bias was used).
- `one_hot` requires 1-D integer labels; `im2col`/`col2im` are exposed for custom convolution kernels.
- `conv_output_size` raises `ValueError` when the effective kernel does not fit the input.
- `softmax`/`log_softmax` propagate `NaN` across rows containing `NaN` or `+inf`; all-`-inf` rows keep the zeros / `-inf` convention. Floating-point dtype is preserved; extremely wide finite rows saturate to `0`/`-inf` without overflow warnings.

## 10. Built-in architectures

All architectures live in `neuralpy.architectures` (and are re-exported at top level), subclass `Architecture(Model)` and accept the common training configuration:

- `loss=None`, `optimizer=None`, `lr=0.001`, `l1=0.0`, `l2=0.0`, `metrics=None`, `seed=None`, `name=None` (some subclasses forward `**kwargs`).
- Each architecture has a default loss (MSE unless noted). When `loss` is supplied or defaulted, the architecture auto-compiles: an explicit optimizer instance is used as-is (retaining its own `lr`); a string optimizer (or the default `"adam"`) is constructed with the architecture's `lr`.
- `model.get_config()` returns a JSON-serialisable config, and `type(model).from_config(config)` reconstructs the model.
- Every architecture supports the `Model` API (`fit`, `predict`, `evaluate`, `summary`, `save`/`load`, `prune`, `state_dict`, etc.).

```python
from neuralpy.architectures import create_architecture, list_architectures, get_architecture

print(list_architectures())
model = create_architecture("mlp", 4, 2, hidden_dims=(32, 16), seed=0)
assert isinstance(model, get_architecture("mlp"))
```

### 10.1 MLP family

```python
MLP(input_dim, output_dim=None, hidden_dims=(128,), activation="relu", output_activation=None,
    dropout=0.0, norm=None, init="he", loss=None, optimizer=None, lr=0.001,
    l1=0.0, l2=0.0, metrics=None, seed=None, name=None)
```

- Stack of hidden `Dense` layers with optional normalization (`norm`: `None`/`"none"`, `"batchnorm"`/`"bn"`/`"batch_norm"`, or `"layernorm"`/`"ln"`/`"layer_norm"`, or a `BatchNorm`/`LayerNorm` class) applied after each hidden activation and before dropout, followed by a linear output `Dense`. `output_dim` defaults to `input_dim`; `hidden_dims` may be an int or sequence (empty gives a single linear layer); `output_activation` can be any activation spec for the output layer.
- Default loss: MSE. `layers` is a top-level `ModuleList` (supports `summary(input_shape=...)` and per-layer profiling).

| Class | Defaults / behaviour |
| --- | --- |
| `DeepMLP(input_dim, output_dim=None, hidden_dims=(256, 128, 64), **kwargs)` | Deeper `MLP` default widths; sets `dropout=0.1` unless overridden in `kwargs`. |
| `WideMLP(input_dim, output_dim=None, hidden_dims=(1024,), **kwargs)` | Single wide hidden layer by default. |
| `ResidualMLP(input_dim, output_dim=None, hidden_dim=128, num_blocks=2, block_hidden_dim=None, activation="relu", dropout=0.0, norm=None, init="he", loss=None, optimizer=None, lr=0.001, l1=0.0, l2=0.0, metrics=None, seed=None, name=None)` | Input projection to `hidden_dim`, `num_blocks` `ResidualMLPBlock`s, output head. Default loss MSE. |
| `FullyConnectedClassifier(input_dim, num_classes, hidden_dims=(128, 64), activation="relu", dropout=0.0, norm=None, init="he", loss=None, optimizer=None, lr=0.001, l1=0.0, l2=0.0, metrics=None, seed=None, name=None)` | MLP with `num_classes` logits; default loss `"cross_entropy"`; `predict_classes(x, batch_size=None)` returns `argmax` labels. |
| `FullyConnectedRegressor(input_dim, output_dim=1, hidden_dims=(128, 64), activation="relu", output_activation=None, dropout=0.0, norm=None, init="he", loss=None, optimizer=None, lr=0.001, l1=0.0, l2=0.0, metrics=None, seed=None, name=None)` | MLP regressor; default loss MSE. |

```python
from neuralpy import MLP, FullyConnectedClassifier

clf = FullyConnectedClassifier(input_dim=4, num_classes=3, hidden_dims=(32,), seed=0)
labels = clf.predict_classes(X_val, batch_size=64)   # argmax(logits)
```

### 10.2 CNN and ResNet family

Inputs are channels-last `(N, H, W, C)`; `input_shape` is `(H, W, C)`.

| Class | Constructor highlights | Default loss / notes |
| --- | --- | --- |
| `BasicCNN(input_shape=(28,28,1), num_classes=10, conv_channels=(16, 32), kernel_size=3, pool_size=2, hidden_dims=(64,), activation="relu", dropout=0.0, use_batchnorm=False, init="he", ...)` | `Conv2D → [BatchNorm] → activation → MaxPool2D` stack, flatten, optional dense hidden layers, linear head to `num_classes` (same-padded odd kernels). | MSE by default — pass `loss="cross_entropy"` for classification labels. |
| `DeepCNN(input_shape=(28,28,1), num_classes=10, conv_channels=(32, 64, 128), kernel_size=3, pool_size=2, hidden_dims=(128,), activation="relu", dropout=0.2, use_batchnorm=True, init="he", **kwargs)` | Deeper `BasicCNN` defaults. | MSE by default. |
| `ResNetCNN(input_shape=(28,28,1), num_classes=10, channels=(16, 16, 32, 32), blocks_per_stage=1, kernel_size=3, downsample=True, use_batchnorm=True, hidden_dims=(64,), activation="relu", dropout=0.0, init="he", ...)` | Stem conv, residual stages built from `ResidualConvBlock`s (projection shortcuts when channels/shape change), pooling, dense head. | MSE by default. |
| `CNNClassifier(input_shape=(28,28,1), num_classes=10, conv_channels=(16, 32), kernel_size=3, pool_size=2, hidden_dims=(64,), activation="relu", dropout=0.0, use_batchnorm=True, init="he", ...)` | `BasicCNN` with cross-entropy logits output. | Cross-entropy default; `predict_classes(x, batch_size=None)`. |
| `ResidualConvBlock(in_channels, out_channels, kernel_size=3, stride=1, activation="relu", use_batchnorm=True, rng=None, seed=None)` | `Module` building block (not an `Architecture`/registry entry): `Conv2D → norm → activation → Conv2D → norm` plus shortcut; projection (`1×1` conv + norm) when shape/channel changes. | Not trainable on its own; compose it inside a `Model`/`Sequential`. |

```python
from neuralpy import CNNClassifier

model = CNNClassifier(input_shape=(8, 8, 1), num_classes=2, conv_channels=(8, 16),
                      kernel_size=3, pool_size=2, use_batchnorm=False,
                      loss="cross_entropy", optimizer="adam", lr=0.01, seed=0)
model.fit(X_train_images, y_train, epochs=8, batch_size=16,
          val=(X_test_images, y_test), seed=0)
pred_labels = model.predict_classes(X_test_images)
```

### 10.3 Autoencoders and VAE (self-supervised)

These set `self_supervised = True`; `fit(X)` and `evaluate(X)`/`fit(X, validation_data=(X_val, None))` treat `X` as the target. Default loss is MSE. `Autoencoder`/`DenoisingAutoencoder` accept inputs with last dimension `input_dim` and preserve leading dimensions; `VariationalAutoencoder` requires exactly 2-D `(N, input_dim)` inputs.

```python
Autoencoder(input_dim, encoder_dims=(128, 64), latent_dim=16, decoder_dims=None,
            activation="relu", latent_activation=None, output_activation=None,
            dropout=0.0, init="he", loss=None, optimizer=None, lr=0.001,
            l1=0.0, l2=0.0, metrics=None, seed=None, name=None)
```

- `decoder_dims=None` means reverse of `encoder_dims`. Encoder ends at `latent_dim` (optionally followed by `latent_activation`); decoder reconstructs to `input_dim` (optionally `output_activation`).
- Methods: `encode(x, training=None)` → latent codes; `decode(z, training=None)` → reconstructions; `reconstruct(x, batch_size=None)` → eval-mode reconstruction; `evaluate(x, y=None, batch_size=None, return_metrics=False, metrics=None)`. Forward returns reconstructions.
- `forward(x, training=None)` encodes/decodes with dropout disabled in eval mode.

```python
DenoisingAutoencoder(input_dim, encoder_dims=(128, 64), latent_dim=16, decoder_dims=None,
                     activation="relu", latent_activation=None, output_activation=None,
                     dropout=0.0, init="he", noise_type="gaussian", noise_std=0.1,
                     mask_prob=0.2, loss=None, optimizer=None, lr=0.001,
                     l1=0.0, l2=0.0, metrics=None, seed=None, name=None)
```

- Same as `Autoencoder` plus input corruption **only in training mode**: `noise_type="gaussian"` adds zero-mean Gaussian noise with `noise_std`; `noise_type="masking"` zeroes each input element with probability `mask_prob` (values validated). Forward in training corrupts input and reconstructs the clean `x`; eval mode reconstructs clean input; `encode` does not add noise.

```python
VariationalAutoencoder(input_dim, encoder_dims=(128, 64), latent_dim=16, decoder_dims=None,
                       activation="relu", output_activation=None, dropout=0.0, init="he",
                       beta=1.0, loss=None, optimizer=None, lr=0.001,
                       l1=0.0, l2=0.0, metrics=None, seed=None, name=None)
```

- Encoder outputs `mu` and `logvar` heads; training forward samples `z = mu + exp(0.5*logvar)*eps` via reparameterisation; eval forward uses deterministic `mu`.
- Loss: reconstruction loss (configured loss, MSE default) + `beta * KL(q||N(0,I))` per sample mean. Both terms are returned together by `compute_loss` (so `last_losses` contains `recon_loss`, `kl_loss`, and `loss = recon_loss + beta * kl_loss`), and the KL gradient is added to the reparameterization path inside `backward`; there is no separate auxiliary-loss term (avoiding double counting).
- Methods:
  - `encode_distribution(x, training=None)` → `(mu, logvar)`
  - `reparameterize(mu, logvar, rng=None)` → sampled `z`
  - `encode(x)` → `mu` (deterministic)
  - `decode(z)` → reconstruction
  - `sample(num_samples, rng=None)` → samples decoded from `N(0, I)` latents, shape `(num_samples, input_dim)`
  - `forward(x, training=None)` → reconstruction of `x` (for training/eval); `evaluate(x, y=None, ...)`.

```python
from neuralpy import Autoencoder, VariationalAutoencoder

ae = Autoencoder(input_dim=8, encoder_dims=(16, 8), latent_dim=2,
                 loss="mse", optimizer="adam", lr=0.01, seed=0)
ae.fit(X_train, epochs=40, batch_size=32, verbose=0, seed=0)
codes = ae.encode(X_test)
recon = ae.reconstruct(X_test)

vae = VariationalAutoencoder(input_dim=8, encoder_dims=(16, 8), latent_dim=2,
                             beta=0.05, loss="mse", optimizer="adam", lr=0.01, seed=0)
vae.fit(X_train, epochs=50, batch_size=32, verbose=0, seed=0)
mu, logvar = vae.encode_distribution(X_test)
samples = vae.sample(4, rng=np.random.default_rng(0))   # (4, 8)
```

### 10.4 MoE architectures

All MoE architectures auto-compile (default MSE except `CNNMoE`, which defaults to cross-entropy) and accept the common training arguments `loss`, `optimizer`, `lr`, `l1`, `l2`, `metrics`, `seed`, `name` (also listed as `...` below). Vector MoE architectures accept inputs with last dimension `input_dim` and arbitrary leading dimensions (e.g. `(N, T, input_dim)`); leading shapes are flattened to tokens for routing and restored on output. Details of routing/dispatch are in §11.

| Class | Constructor highlights | Structure / defaults / methods |
| --- | --- | --- |
| `SparseMoE(input_dim, output_dim=None, num_experts=4, hidden_dims=(128,), top_k=2, model_dim=None, normalize_gates=None, aux_loss_weight=0.01, activation="relu", dropout=0.0, init="he", strategy="topk", dispatch="sparse", ...common..., expert_parallel=None)` | Sparse top-k MoE. | `self.moe = MoELayer(input_dim, model_dim)` (experts map `input_dim → model_dim`) followed by `self.head = Dense(model_dim, output_dim)`. Default loss MSE. Supports `expert_parallel`. `predict_classes` and `routing_stats()` (delegates to `moe`). |
| `Top1MoE(input_dim, output_dim=None, num_experts=4, hidden_dims=(128,), top_k=1, **kwargs)` | `SparseMoE` constrained to `top_k=1` (raises if another `top_k` is passed). | Accepts all `SparseMoE` keyword arguments, including `expert_parallel`. Default MSE. |
| `Top2MoE(input_dim, output_dim=None, num_experts=4, hidden_dims=(128,), top_k=2, **kwargs)` | `SparseMoE` constrained to `top_k=2`. | Accepts all `SparseMoE` keyword arguments, including `expert_parallel`. Default MSE. |
| `DenseMoE(input_dim, output_dim=None, num_experts=4, hidden_dims=(128,), top_k=None, model_dim=None, normalize_gates=None, aux_loss_weight=0.0, activation="relu", dropout=0.0, init="he", strategy="soft", dispatch="dense", ...common...)` | Soft/dense routing over all experts (`top_k=None` becomes `num_experts`; non-soft/dense `strategy`/`dispatch` raise). | `self.moe` + `self.head`; `aux_loss_weight=0.0` by design. No `expert_parallel` argument. Default MSE; inherits `predict_classes`/`routing_stats()`. |
| `ResidualMoE(input_dim, output_dim=None, num_experts=4, hidden_dims=(128,), top_k=2, model_dim=None, normalize_gates=None, aux_loss_weight=0.01, activation="relu", dropout=0.0, init="he", strategy="topk", dispatch="sparse", ...common..., expert_parallel=None)` | Sparse top-k MoE added to a skip connection: `head(moe(x) + shortcut(x))`. | `shortcut` is the identity when `input_dim == model_dim`, else `Dense(input_dim, model_dim, init="xavier")`. Supports `expert_parallel`. Default MSE. |
| `HierarchicalMoE(input_dim, output_dim=None, num_groups=2, experts_per_group=2, model_dim=None, hidden_dims=(64,), aux_loss_weight=0.01, activation="relu", dropout=0.0, init="he", ...common...)` | Two-level routing: a top-level `gate = Router(input_dim, num_groups)` selects one group per token, each group is a sparse top-1 `MoELayer` with `experts_per_group` experts, and `head = Dense(model_dim, output_dim)`. | Does **not** subclass `_MoEArchitecture`, has no `.moe` or `expert_parallel`, and has **no** `predict_classes`. Default MSE; `routing_stats()` (top gate) and `group_routing_stats()` (list of per-group stats; `None` for groups that never ran). |
| `CNNMoE(input_shape=(28,28,1), num_classes=10, conv_channels=(16, 32), kernel_size=3, pool_size=2, model_dim=64, num_experts=4, hidden_dims=(64,), top_k=2, normalize_gates=None, aux_loss_weight=0.01, activation="relu", dropout=0.0, use_batchnorm=True, init="he", ...common...)` | `conv` (conv trunk + `Flatten`) → `input_proj = Dense(flat, model_dim)` → `moe = MoELayer(model_dim, model_dim)` → `head = Dense(model_dim, num_classes)`. Expects exact NHWC `input_shape`. | No `expert_parallel` argument. Default loss **cross-entropy**; defines `predict_classes(x, batch_size=None)` and `routing_stats()`. |

Notes:

- `model_dim` defaults to `hidden_dims[-1]` when `hidden_dims` is non-empty, otherwise to `output_dim`. Vector MoEs route directly through `MoELayer(input_dim → model_dim)` and then `Dense(model_dim → output_dim)`; there is no separate projection layer. `CNNMoE` fixes `model_dim` (default 64) via `input_proj`.
- `normalize_gates=None` uses the `MoELayer` default (`True` for top-k with `k > 1`, `False` for top-1).
- `aux_loss_weight` scales the Switch-style load-balancing auxiliary loss for top-k routing; soft/dense routing always has zero aux loss. `HierarchicalMoE` adds a top-gate balancing loss plus each active group's own MoE balancing loss (`total_auxiliary_loss()` sums all modules).
- `predict_classes` (on all `_MoEArchitecture` subclasses and `CNNMoE`) returns `np.argmax(self.predict(x, batch_size=batch_size), axis=-1)`.
- After at least one forward/predict call, query routing via `model.routing_stats()` or `model.moe.specialization(labels)` / `model.moe.visualization_data(num_bins=...)` (for models that have `.moe`), or `model.groups[i].specialization(...)` on `HierarchicalMoE`. Calling routing statistics before any forward raises `RuntimeError`.

### 10.5 Architecture registry

```python
register_architecture(name, cls=None, *, aliases=())
get_architecture(name) -> type
list_architectures() -> list[str]
create_architecture(name, *args, **kwargs)
```

- `register_architecture` can be used directly or as a decorator (`@register_architecture("my_model")`). It registers lower-case names plus the class name and any aliases.
- `list_architectures()` returns the sorted registered names (including aliases).
- `get_architecture(name)` looks up case-insensitively; unknown names raise `ValueError` listing available names.
- `create_architecture(name, *args, **kwargs)` instantiates the registered class.

Registered names and aliases:

| Canonical class | Registry names / aliases |
| --- | --- |
| `MLP` | `mlp`, `multilayer_perceptron`, `dense_network` |
| `DeepMLP` | `deep_mlp` |
| `WideMLP` | `wide_mlp` |
| `ResidualMLP` | `residual_mlp`, `resmlp`, `resnet_mlp` |
| `FullyConnectedClassifier` | `fully_connected_classifier`, `classifier`, `fc_classifier`, `mlp_classifier` |
| `FullyConnectedRegressor` | `fully_connected_regressor`, `regressor`, `fc_regressor`, `mlp_regressor` |
| `BasicCNN` | `basic_cnn`, `cnn` |
| `DeepCNN` | `deep_cnn` |
| `ResNetCNN` | `resnet_cnn`, `resnet` |
| `CNNClassifier` | `cnn_classifier` |
| `Autoencoder` | `autoencoder`, `ae` |
| `DenoisingAutoencoder` | `denoising_autoencoder`, `dae` |
| `VariationalAutoencoder` | `variational_autoencoder`, `vae` |
| `DenseMoE` | `dense_moe`, `soft_moe` |
| `SparseMoE` | `sparse_moe`, `moe` |
| `Top1MoE` | `top1_moe`, `top_1_moe`, `switch_moe` |
| `Top2MoE` | `top2_moe`, `top_2_moe` |
| `ResidualMoE` | `residual_moe` |
| `HierarchicalMoE` | `hierarchical_moe`, `hier_moe` |
| `CNNMoE` | `cnn_moe` |

---

## 11. Mixture-of-Experts engine

`neuralpy.moe` exposes the routing, dispatch, balancing, statistics and layer building blocks separately from the high-level architectures.

### 11.1 Building blocks

```python
Router(input_dim, num_experts, bias=True, init="xavier", temperature=1.0, rng=None, seed=None)
```

- Linear gate followed by softmax over experts. `temperature` scales logits (`softmax(logits / temperature)`) and must be positive. `forward(x)` accepts `(..., input_dim)` and returns routing probabilities `(..., num_experts)`. Caches forward state for `backward`; the router receives gradients both from the main gate path and the load-balancing aux loss via the combined gradient computed by `MoELayer`.

```python
Expert(input_dim, output_dim, hidden_dims=(128,), activation="relu", dropout=0.0, init="he", seed=None)
build_expert_factory(input_dim, output_dim, hidden_dims, activation="relu", dropout=0.0, init="he")
```

- `Expert` is a small MLP: `Dense → activation → Dropout → Dense` (dropout omitted when `0.0`). `hidden_dims` may be an int or sequence of ints. Inputs/outputs are 2-D `(tokens, features)`.
- `build_expert_factory` returns a callable `factory(index, seed=None)` producing a configured `Expert`. Custom `expert_factory` callables passed to `MoELayer` receive `(index, seed=...)` if they accept `seed` (or `**kwargs`), otherwise `(index,)`.

```python
MoELayer(input_dim, output_dim=None, num_experts=4, hidden_dims=128, top_k=1,
         strategy="topk", dispatch="sparse", normalize_gates=None, aux_loss_weight=0.01,
         activation="relu", dropout=0.0, init="he", expert_factory=None,
         expert_parallel=None, router_temperature=1.0, router_bias=True, seed=None)
```

- `output_dim` defaults to `input_dim`; `hidden_dims=None` defaults to `(max(input_dim, output_dim),)`.
- `strategy`: `"topk"` (route each token to `top_k` experts) or `"soft"` (dense soft routing over all experts; aux loss zero).
- `dispatch`: for `"topk"`, `"sparse"` evaluates only assigned experts; `"dense"` evaluates all experts and masks outputs. Sparse and dense produce identical outputs for identical routing.
- `normalize_gates`: for top-k, normalize selected gate weights to sum to 1. Default `True` when `top_k > 1`, `False` for top-1.
- `aux_loss_weight`: non-negative weight of Switch-style balancing loss `aux = E * Σ_e f_e * P_e`; only applies to `"topk"` (and if `> 0`). `auxiliary_loss()` returns the value from the last forward (or `0.0`).
- `expert_parallel`: an executor with `forward(x, indices, gates, experts, training)` and `backward(grad, cache, experts)` (e.g. `ExpertParallelExecutor`); only allowed with `strategy="topk"`, `dispatch="sparse"`.
- Input may be 2-D `(tokens, features)` or 3-D `(batch, tokens, features)` (any leading shape whose last dim is `input_dim`); leading shape is restored on output.
- Attributes: `router`, `experts` (`ModuleList`), `last_routing` (dict of the most recent routing info or `None`), config fields.
- Methods beyond `Module`:
  - `forward(x, training=None)` — routes, dispatches, sets `last_routing` and `_aux_loss`.
  - `backward(grad)` — backprops through dispatch, gates (including normalization/Jacobian), load-balancing aux gradient and router; returns input gradient.
  - `compute_dprobs(grad)` — returns `(dx, dprobs)`; gradient of the total loss with respect to router probabilities (`dprobs` has shape `(tokens, experts)`), including the aux-loss gradient for top-k. Useful for inspection/custom heads.
  - `auxiliary_loss() -> float`.
  - `routing_stats() -> dict` — statistics of the most recent batch; raises `RuntimeError` if no forward has run.
  - `specialization(labels) -> dict` — class/expert specialisation for the most recent batch; raises before forward.
  - `visualization_data(num_bins=10) -> dict` — plot-ready data for the most recent batch; raises before forward.
  - `reset_routing_stats()` — clears `last_routing` and aux loss.
  - `get_config()` / `from_config(config)`.

**Memory note:** sparse dispatch skips computation for inactive experts but all expert parameters remain stored and are saved in checkpoints.

### 11.2 Routing functions

```python
top_k_routing(probs, k) -> (indices (N,k), gates (N,k))
top1_routing(probs); top2_routing(probs)
normalize_gates(gates) -> ndarray
gate_grad_to_raw_grad(grad_gates, raw_gates) -> ndarray
soft_routing(probs) -> (indices (N,E), gates == probs)
route(probs, strategy="topk", top_k=1, normalize=False) -> (indices, gates)
```

- `probs` must be 2-D `(tokens, experts)`, finite, non-negative, non-empty. Ties break by lower expert index (stable sort). Top-k indices are ordered by descending probability. `top_k_routing` validates `1 <= k <= num_experts`.
- `normalize_gates` divides each row by its sum and raises if a row sums to zero.
- `gate_grad_to_raw_grad` backpropagates through gate normalization: `(dL/dg − Σ(dL/dg · g)) / Σs`.
- `soft_routing` returns all expert indices `[0..E-1]` per token and raw probabilities as gates.
- `route` supports `"topk"` and `"soft"` only.

### 11.3 Dispatch, grouping and balancing

```python
group_assignments(topk_indices, num_experts)
sparse_dispatch_forward(x, topk_indices, topk_gates, experts, training=False)
sparse_dispatch_backward(grad, cache, experts)
dense_dispatch_forward(x, topk_indices, topk_gates, experts, training=False)
dense_dispatch_backward(grad, cache, experts)
assignment_counts(topk_indices, num_experts) -> np.ndarray
load_balancing_loss(probs, topk_indices, num_experts=None) -> float
load_balancing_grad(probs, topk_indices, num_experts=None) -> np.ndarray
router_entropy(probs, normalize=False) -> float
router_confidence(probs) -> float
```

- Dispatch helpers operate on `(tokens, features)` inputs and lists of `Module` experts; forward returns `(out, cache)`, backward returns `(dx, dgates)`. Backward accumulates gradients into the supplied experts. Sparse dispatch executes only experts with assigned tokens and is the path used for `strategy="topk", dispatch="sparse"`; dense dispatch is used for `"dense"` and `"soft"`.
- `assignment_counts` counts `(token, slot)` assignments per expert (supports top-k). `load_balancing_loss = E * Σ_e f_e * mean_n(probs[n, e])`; its gradient with respect to `probs` treats assignment fractions as constants: `d aux / d probs[n,e] = (E/N) * f_e`. Both validate shapes and reject zero total assignments.
- `router_entropy` is the mean per-token entropy (divide by `log(E)` when `normalize=True`); `router_confidence` is the mean maximum routing probability per token.

### 11.4 Routing statistics, specialisation and visualisation

```python
expert_load(probs=None, topk_indices=None) -> dict
    # {"counts", "fractions", "total_assignments"}; if probs given, top-1 argmax is used when indices omitted
expert_utilization(probs=None, topk_indices=None) -> float      # fraction of experts with >=1 token
load_imbalance(probs=None, topk_indices=None) -> float          # coefficient of variation of counts
normalized_mutual_information(labels, clusters) -> float         # NMI in [0,1]
expert_specialization(probs, labels) -> dict
    # {"classes", "expert_choice_fractions" (classes x experts), "nmi", "expert_dominance"}
token_specialization_split(probs, features=None) -> dict
    # {"chunk_ownership" (E x E row-stochastic), "sorted_indices", optional "chunk_means"}
routing_statistics(probs, topk_indices=None, topk_gates=None, aux_loss=0.0) -> dict
routing_visualization_data(probs, topk_indices=None, num_bins=10) -> dict
```

`routing_statistics` returns keys: `expert_choice_fractions`, `num_tokens`, `num_experts`, `probs`, `indices`, `gates`, `expert_counts`, `expert_fractions`, `utilization`, `imbalance`, `entropy`, `normalized_entropy`, `confidence`, `max_probability_histogram`, `aux_loss`.

`routing_visualization_data` returns keys: `confidence` (per-token max probability), `entropy` (per-token entropy), `top1_expert`, `expert_counts`, `hist_counts`, `hist_edges` (histogram over `[0, 1]` with `num_bins` bins).

`token_specialization_split` sorts tokens by their strongest routing probability (descending), splits into `E` equal chunks, and records the expert-choice distribution per chunk (`chunk_ownership[i]` is the row over experts for chunk `i`). If `features` `(N, D)` is supplied, `chunk_means` contains the mean feature vector of each non-empty chunk.

## 12. Training: `Trainer`, callbacks, checkpoints, schedulers, metrics

### 12.1 `Trainer`

```python
Trainer(
    model, optimizer=None, loss=None,
    *, epochs=100, batch_size=32, shuffle=True,
    validation_data=None, validation_split=0.0, validation_freq=1,
    callbacks=None, scheduler=None, early_stopping=None,
    clip_norm=None, clip_value=None, gradient_accumulation_steps=1,
    seed=None, verbose=1, log_every=10, restore_best_weights=True,
    checkpoint_dir=None, checkpoint_every=1, resume_from=None,
    l1=None, l2=None, parallel=None,
)
```

Construction rules:

- If `optimizer`, `loss`, `l1` or `l2` is supplied, the model is recompiled with those values (falling back to the model's current settings for the rest). The model must end up compiled, otherwise `RuntimeError`.
- `validation_data=(X_val, y_val)` and `validation_split` are mutually exclusive; for self-supervised models `(X_val, None)` is accepted. `validation_split` must be in `[0, 1)` and leave non-empty train/validation sets.
- `validation_freq` is a positive int. `ReduceLROnPlateau` requires validation data and `validation_freq == 1` (checked in `train`).
- `callbacks` must be `Callback` **instances** (classes/functions raise `TypeError`). `early_stopping=True` creates `EarlyStopping(monitor="val_loss")` when validation data/split exists, otherwise `EarlyStopping(monitor="loss")`; it is appended to callbacks if not already present.
- `checkpoint_dir` appends a `CheckpointManager(checkpoint_dir, every=checkpoint_every)`. Checkpoint files are written every `checkpoint_every` epochs and old ones pruned by the manager (default keeps 3).
- `clip_norm`/`clip_value` must be positive if given.
- `parallel` must be a `DataParallelRunner`-like object with `accumulate_gradients`, wrapping the **same model instance**; otherwise `TypeError`/`ValueError`.

Methods:

```python
history = trainer.train(X, y=None, epochs=None, validation_data=None)
```

- `epochs` overrides constructor `epochs` for this call; `validation_data` overrides constructor validation data. Returns `History`.
- Before the loop, validation data is resolved/resplit (using `self.rng` when `validation_split` is used). If `resume_from` is set, the checkpoint is loaded after `on_train_begin` and training continues for the requested number of epochs starting from the saved epoch (`start_epoch + epochs` is the target).
- Each epoch: `on_epoch_begin` → shuffle batches with `self.rng` (if `shuffle`) → group micro-batches by `gradient_accumulation_steps` → zero grads → forward/loss/backward per micro-batch (weighted by sample count; uses `parallel.accumulate_gradients` when `parallel` is set) → add regularization gradients → clip (norm then value) → `optimizer.step` → batch callbacks (`logs = {"batch", "num_batches", "loss", "size"}`).
- Validation runs every `validation_freq` epochs via `evaluate_predictions` with **default metrics for the loss** (not `model.metrics`). When `validation_freq == 1`, the best validation state is tracked. On epochs skipped by `validation_freq`, `History.record` pads missing validation keys with `NaN` (and back-fills later-appearing keys), so every list in `history.history` always has the same length as `history.epoch`. `EarlyStopping`/`ModelCheckpoint`/`BestModelCheckpoint` skip non-finite monitored values and do not act until a validation epoch has produced one. `Trainer.validation_active` records whether validation data was resolved.
- Scheduler is stepped once per epoch **after** validation (`ReduceLROnPlateau.step(val_loss)`, others `.step()`), then `lr` and epoch `time` are logged.
- At the end, `on_train_end` fires for every callback in registration order. If any callback changes the model's parameters/buffers during `on_train_end` (restoring or mutating weights), the state left by the callbacks wins and the Trainer skips its own restore; when multiple callbacks write weights, the last one in registration order wins. An `EarlyStopping` callback with `restore_best_weights=True` and captured `best_weights` also owns restoration even when its load is a no-op. Otherwise, if `restore_best_weights` is true and a best validation state was captured (`validation_freq == 1`), the Trainer's best state is restored. Without validation (or with no captured best state) the Trainer does not restore, and callbacks still run; if an `on_train_end` callback raises, the exception propagates and no Trainer restore is attempted. A callback that wants to keep unchanged final weights can set `trainer.restore_best_weights = False` during `on_train_end`.
- `history.best`/`history.best_epoch` reflect the best validation loss when tracked; `history.stopped_epoch` reflects early stopping when triggered.

Other methods:

```python
trainer.evaluate(X, y=None, batch_size=None, return_dict=True)
trainer.save_checkpoint(path) -> str
trainer.load_checkpoint(path, load_optimizer=True) -> dict
```

- `evaluate` uses `evaluate_predictions` with default metrics (ignores `model.metrics`), computing `loss/data_loss/aux_loss` and metrics; `return_dict=False` returns the float total loss. For self-supervised models `y` defaults to `X`.
- `save_checkpoint` writes model weights/config, optimizer, scheduler, callbacks with `get_checkpoint_state()`, history, epoch and trainer RNG state.
- `load_checkpoint` restores those into the model/trainer and updates `self.epoch` and the history object; returns the metadata dict (`epoch`, `history`, `extra`, `meta`, `callbacks_restored`).

For most users, `model.fit(...)` is the convenient entry point; use `Trainer` directly for explicit resume control, `checkpoint_dir`, or custom flows.

### 12.2 `History`

`History` subclasses `list` (elements are per-epoch training `loss` values for legacy compatibility) and adds:

- `history` — dict mapping metric name to a list of per-epoch values.
- `epoch` — list of epoch numbers.
- `params` — dict of training parameters (e.g. `{"epochs": ..., "batch_size": ...}`).
- `best`, `best_epoch` — best validation loss/epoch when validation ran with `validation_freq=1`.
- `stopped_epoch` — epoch at which training stopped, if early stopping fired.
- `record(epoch, logs)` — append one epoch record. Keys absent from `logs` (e.g. validation metrics on epochs skipped by `validation_freq`) are stored as `NaN`, and keys seen for the first time later are back-filled with `NaN`, so all lists remain the same length as `epoch`.
- `replace(history_dict, last_epoch=None)` — rebuild from a saved history dict (used on checkpoint resume).

History keys: training `loss`, `data_loss`, `lr`, `time`; `aux_loss` and `reg_loss` appear only when nonzero in that epoch; validation adds `val_loss`, `val_data_loss`, `val_aux_loss` and metric keys (`val_accuracy`, ...). Training-set accuracy is not recorded per epoch; evaluate on training data for that.

### 12.3 Callbacks

```python
Callback()          # hooks: on_train_begin(trainer), on_epoch_begin(trainer),
                    #        on_batch_end(trainer, logs), on_epoch_end(trainer), on_train_end(trainer)
LambdaCallback(on_train_begin=None, on_epoch_begin=None, on_batch_end=None,
               on_epoch_end=None, on_train_end=None)
```

- Subclass `Callback` and override only the hooks you need. Non-callable `LambdaCallback` hooks raise `TypeError`.
- `Callback.on_batch_end` is only invoked when a subclass overrides it (the trainer filters to callbacks with custom batch hooks).

| Callback | Constructor | Behaviour |
| --- | --- | --- |
| `CSVLogger` | `CSVLogger(filename, separator=",", append=False)` | Creates parent directories; writes a header row `epoch,<history keys>` and one row per epoch. With `append=True` and an existing file, reuses the existing header, filling missing keys with empty strings. |
| `ModelCheckpoint` | `ModelCheckpoint(filepath, monitor="val_loss", mode="auto", save_best_only=True, min_delta=0.0, verbose=0)` | On each epoch end, reads `trainer.history[monitor][-1]` (raises `ValueError` if the monitor key is missing). Saves the **model archive** (`save_model`, with optimizer) on improvement (or every epoch if `save_best_only=False`). `filepath` may use `{epoch}` and `{<monitor>}` (e.g. `best-{epoch:03d}.npz`); formatting errors raise `ValueError`. Parent directories must already exist (saving fails otherwise). Tracks `best`, `best_epoch`, `saved_paths`; supports `get_checkpoint_state`/`set_checkpoint_state`. |
| `BatchProgressCallback` | `BatchProgressCallback(print_every=50)` | Prints a progress line every `print_every` batches and at the final batch. `print_every` must be positive. |
| `CheckpointManager` | `CheckpointManager(directory, every=1, max_to_keep=3, prefix="checkpoint")` | Creates `directory` in `on_train_begin`; every `every` epochs saves a full training checkpoint to `<directory>/<prefix>-{epoch:04d}.npz` via `trainer.save_checkpoint`; keeps only the latest `max_to_keep` files matching `<prefix>-*.npz` (the newest is always kept). |
| `BestModelCheckpoint` | `BestModelCheckpoint(filepath, monitor="val_loss", mode="auto", min_delta=0.0)` | Saves a **full training checkpoint** to the fixed `filepath` whenever the monitored metric improves, using `trainer.save_checkpoint` (which creates parent directories). Tracks `best`, `best_epoch`, `best_path`; supports checkpoint state. Raises `ValueError` if monitor is missing. |
| `EarlyStopping` | `EarlyStopping(monitor="val_loss", patience=10, min_delta=0.0, mode="auto", restore_best_weights=True, baseline=None, verbose=0)` | Monitors history key every epoch. Mode `"auto"` picks `min` for names containing `loss`/`error`/`mse`/`mae`, otherwise `max`. Stops when `wait >= patience` non-improving epochs have elapsed (so `patience=0` stops on the first non-improving epoch); restores the best captured state dict in `on_train_end` when `restore_best_weights=True` (its restoration takes precedence over the Trainer's `restore_best_weights`; see the `on_train_end` precedence rule in §12.1). With `baseline`, the first epoch must beat the baseline to count as an improvement. Missing monitor raises `ValueError`. `get_checkpoint_state`/`set_checkpoint_state` persist scalars (`best`, `best_epoch`, `wait`, `stopped_epoch`); best weights are re-captured after resume. |

Improvement rule (`metric_improved`): with `min_delta`, a value improves if `current < best - min_delta` (mode `min`) or `current > best + min_delta` (mode `max`); the first finite value is always an improvement (subject to baseline for `EarlyStopping`).

Example:

```python
import os
from neuralpy import CSVLogger, EarlyStopping, ModelCheckpoint, StepLR

os.makedirs("checkpoints", exist_ok=True)
callbacks = [
    CSVLogger("history.csv"),
    ModelCheckpoint("checkpoints/best-{epoch:03d}.npz", monitor="val_loss", save_best_only=True),
]
history = model.fit(
    X_train, y_train, epochs=100, batch_size=32, val=(X_val, y_val),
    callbacks=callbacks,
    scheduler=StepLR(model.optimizer, step_size=10, gamma=0.5),
    early_stopping=EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
    seed=0, verbose=1,
)
```

### 12.4 Checkpoint functions

```python
save_training_checkpoint(path, model, optimizer=None, scheduler=None, epoch=0,
                         history=None, callbacks=None, rng=None, extra=None,
                         include_optimizer=True) -> str
load_training_checkpoint(path, model, optimizer=None, scheduler=None, callbacks=None,
                         load_optimizer=True, rng=None, strict=True) -> dict
```

- Checkpoints are `.npz` archives with metadata `format == "neuralpy.checkpoint"` (and `format_version`, `epoch`, `history`, `model` metadata, `scheduler` state, callback states, `rng_state`, `extra`), model `state/...` arrays and flattened optimizer state (`opt/...`). Parent directories are created; `.npz` is appended when no suffix is given; non-`.npz` rejected.
- `optimizer` defaults to `model.optimizer`; `include_optimizer=False` omits optimizer state.
- `save_training_checkpoint` stores scalar callback state from callbacks implementing `get_checkpoint_state()`, together with the callback index and class name.
- `load_training_checkpoint` requires the checkpoint format, loads model weights (masks authoritative via the same state loader), optionally optimizer state (raises on optimizer class mismatch), restores scheduler state, restores callbacks **by index and class name** (a callback receives state only if a callback of the same class name sits at that index and implements `set_checkpoint_state`), and restores RNG state when an `rng` generator is supplied and state exists.
- Returns `{"epoch": int, "history": dict, "extra": dict, "meta": dict, "callbacks_restored": list_of_class_names}`.

```python
from neuralpy import Trainer

trainer = Trainer(model, epochs=50, batch_size=32, validation_data=(X_val, y_val),
                  checkpoint_dir="checkpoints", checkpoint_every=5, verbose=1, seed=0)
history = trainer.train(X_train, y_train)

resumed = Trainer(model, epochs=50, batch_size=32, validation_data=(X_val, y_val),
                  checkpoint_dir="checkpoints", resume_from="checkpoints/checkpoint-0050.npz")
resumed.train(X_train, y_train)
```

### 12.5 Learning-rate schedulers

All schedulers subclass `LRScheduler(optimizer)` and are stepped once per epoch by the trainer (or manually). They read `optimizer.lr` at construction as `base_lr`, keep `last_epoch = 0`, increment `last_epoch` in `step()`, set `optimizer.lr = get_lr()`, and return the new lr.

Common API:

- `get_lr() -> float`, `get_last_lr() -> float` (current optimizer lr), `step(metric=None) -> float`.
- `state_dict()` / `load_state_dict(state)` — save/restore scalar schedule state (including `base_lr` and `last_epoch`); `load_state_dict` validates the scheduler class name and restores matching attributes. It does not immediately overwrite `optimizer.lr`; the next `step()` applies the restored schedule (full training checkpoints restore `optimizer.lr` separately).

| Scheduler | Constructor | Rule (after `step`) |
| --- | --- | --- |
| `StepLR` | `StepLR(optimizer, step_size, gamma=0.1)` | `base_lr * gamma ** (last_epoch // step_size)`; `step_size` positive int, `gamma > 0`. |
| `ExponentialLR` | `ExponentialLR(optimizer, gamma)` | `base_lr * gamma ** last_epoch` (every epoch); `gamma > 0`. |
| `CosineAnnealingLR` | `CosineAnnealingLR(optimizer, T_max, eta_min=0.0)` | `eta_min + 0.5*(base_lr-eta_min)*(1 + cos(pi * min(last_epoch, T_max)/T_max))`; clamps at `T_max`. `T_max` positive int, `eta_min >= 0`. |
| `ReduceLROnPlateau` | `ReduceLROnPlateau(optimizer, factor=0.1, patience=10, min_delta=1e-4, mode="min", cooldown=0, min_lr=0.0, threshold=None)` | `step(metric)` is **required** (`step(None)` raises `ValueError`). Tracks `best`, `num_bad_epochs`, `num_reductions`, `cooldown_counter`. If no improvement (`min`: `metric < best - min_delta`; `max`: `metric > best + min_delta`) increments bad epochs; reduces lr by `factor` only when `num_bad_epochs > patience`, clamped at `min_lr`, then resets bad epochs and starts cooldown. Cooldown epochs count down without updating best/bad epochs. Non-finite metric is treated as worst-case. `factor` in `(0, 1)`, `patience >= 0`, `mode` in `min/max`. |
| `WarmupLR` | `WarmupLR(optimizer, warmup_epochs, start_factor=0.0, after=None)` | If `warmup_epochs > 0`, constructor sets `optimizer.lr = base_lr * start_factor` (`start_factor` in `[0, 1]`). During `last_epoch <= warmup_epochs`, linearly moves from `base_lr*start_factor` to `base_lr`. Afterwards delegates `step(metric)` to `after` (which must share the same optimizer) and uses its lr, or keeps `base_lr` if no `after`. `state_dict` includes nested `after` state. |

`Trainer` passes `val_loss` to `ReduceLROnPlateau` and no argument to other schedulers; `ReduceLROnPlateau` therefore requires validation and `validation_freq=1`.

### 12.6 Metrics

Functional utilities:

```python
accuracy_score(y_true, y_pred) -> float
confusion_matrix(y_true, y_pred, num_classes=None) -> np.ndarray   # rows=true, cols=predicted
precision_recall_f1(y_true, y_pred, average="macro") -> (precision, recall, f1)
```

- `y_pred` may be 1-D labels or 2-D scores/logits (`argmax` over the last axis). `accuracy_score` requires matching 1-D labels.
- `precision_recall_f1` supports `average="macro"` (default), `"weighted"` (support-weighted) and `"binary"` (requires exactly two classes; reports metrics for the positive class 1). Zero denominators yield 0.
- `confusion_matrix` infers `num_classes` from max label + 1 when omitted and rejects out-of-range labels.

Metric classes (callable as `metric(y_true, y_pred, loss_fn=None) -> float`):

| Class | `name` | Behaviour |
| --- | --- | --- |
| `Metric` | `"metric"` | Base class; raises `NotImplementedError`. |
| `Accuracy` | `"accuracy"` | `accuracy_score` on labels or 2-D logits. |
| `BinaryAccuracy(threshold=0.5)` | `"binary_accuracy"` | `threshold` must be a finite real number in `[0, 1]` (`TypeError` for non-numeric values, `ValueError` out of range/non-finite). Thresholds predictions (`>= threshold`) after aligning `(N,1)` with `(N,)`. If `loss_fn` is a `BinaryCrossEntropy` instance, applies sigmoid to logits first. |
| `MeanSquaredError` | `"mse"` | Mean squared error with `(N,1)`/`(N,)` alignment. |
| `MeanAbsoluteError` | `"mae"` | Mean absolute error with alignment. |
| `R2Score` | `"r2"` | `1 - SS_res/SS_tot`; returns `1.0` if both zero, else `0.0` when total variance is zero. |

Helpers:

```python
get_metric(spec) -> Metric
    # string aliases: accuracy/acc, binary_accuracy/bin_acc, mse, mae, r2/r2_score
    # or a Metric instance, or a callable (returned as-is)
default_metrics_for_loss(loss_fn) -> list
    # CrossEntropy -> [Accuracy()], BinaryCrossEntropy -> [BinaryAccuracy()], otherwise []
compute_metrics(y_true, y_pred, loss_fn=None, metrics=None) -> dict
    # if metrics is None, uses default_metrics_for_loss(loss_fn)
    # duplicate metric names get "_2" (e.g. two accuracy metrics -> "accuracy", "accuracy_2")
evaluate_predictions(model, x, y, batch_size=None, metrics=None, return_dict=True)
```

- `evaluate_predictions` is the shared evaluation loop. It requires a compiled loss, runs batched eval-mode forward passes, restores module modes, computes mean `data_loss` and auxiliary loss over all samples, returns `loss = data_loss + aux_loss` (no regularization), and adds metric values (`compute_metrics`). With `return_dict=False` it returns only the float total loss. `metrics=None` means default metrics for the loss.
- `Model.evaluate` uses the model's configured `metrics` (or `metrics=` override), which can differ from `Trainer.evaluate`'s default metrics. `Model.evaluate(..., return_metrics=True)` returns the same style dict (`loss`, `data_loss`, `aux_loss`, metric keys) excluding `reg_loss`.

## 13. Data: datasets, loaders, preprocessing, augmentation

### 13.1 Datasets

```python
Dataset()
```

Minimal map-style interface: `__len__`, `__getitem__`, and `__iter__` yielding items for indices `0..len-1`.

```python
ArrayDataset(X, y=None)
```

- In-memory dataset over NumPy arrays. `X` must have at least one dimension; `y` (if given) must have matching first-dimension length. `.X`, `.y`, `len(dataset)`, integer/array-like indexing, and iteration are supported.
- `dataset.split(test_size=0.2, val_size=None, shuffle=True, stratify=None, seed=None)` returns new `ArrayDataset`s: `(train, test)` or, with `val_size`, `(train, val, test)`. Split sizes can be fractions in `(0, 1)` or positive counts; `stratify` takes labels; `seed` seeds the split permutation.

```python
Subset(dataset, indices)
```

- Map-style subset view over any `Dataset` with explicit indices; supports integer and array-like indexing and `len`.

```python
CSVDataset(path, target_column=-1, feature_columns=None, delimiter=",", has_header=True, categorical_target=None)
load_csv(path, target_column=-1, feature_columns=None, delimiter=",", has_header=True,
         categorical_target=None, dtype=np.float64)
```

- CSV-backed dataset and one-shot loader. Supports custom delimiters, optional headers and feature selection; target defaults to the last column. Numeric targets stay numeric; string targets are automatically label-encoded (or controlled with `categorical_target`). Rejects malformed files with clear errors.
- `load_csv` returns `(X, y, feature_names, target_classes)` where `target_classes` is `None` for numeric targets or the array of class names for categorical targets.
- `CSVDataset` subclasses `ArrayDataset` and adds `feature_names`, `target_classes`, and `path`; `DataLoader` can wrap it.
- `CSVDataset` inherits `ArrayDataset.split(...)`, which returns new in-memory `ArrayDataset` objects (not views of the file).

### 13.2 `DataLoader`

```python
DataLoader(dataset, batch_size=32, shuffle=False, drop_last=False, seed=None, collate_fn=None)
```

- `dataset` may be a `Dataset`, a `(X, y)` tuple (wrapped in `ArrayDataset`) or a NumPy array (unlabelled `ArrayDataset`).
- Iterating yields batches: `(x_batch, y_batch)` for labelled data, or just `x_batch` for unlabelled data. `len(loader)` returns the number of batches and respects `drop_last` (`floor(n / batch_size)` if `drop_last`, otherwise `ceil`, and `0` for empty datasets).
- Shuffling happens at the start of each epoch using the loader's private RNG seeded by `seed` at construction. Different `DataLoader` instances are independent.
- `collate_fn` receives the list of samples for a batch and returns the batch; it is not called for empty datasets (iteration yields nothing when length is 0).
- `fit` and `Trainer` do **not** accept a `DataLoader`: iterate manually and call `model.train_step(xb, yb)`, or write your own loop that uses `model.loss_and_gradients`/`optimizer.step`.

```python
from neuralpy.data import ArrayDataset, DataLoader

loader = DataLoader(ArrayDataset(X_train, y_train), batch_size=32,
                    shuffle=True, drop_last=False, seed=0)
for xb, yb in loader:
    loss = model.train_step(xb, yb)

# Unlabelled data yields just x batches:
unlabelled = DataLoader(X_train, batch_size=32, shuffle=False)
for xb in unlabelled:
    ...
```

### 13.3 Splitting and preprocessing

```python
train_test_split(*arrays, test_size=0.2, val_size=None, shuffle=True, stratify=None, seed=None)
```

- Splits one or more equally long arrays into train / (validation) / test. Returns a flat list ordered per array: with two arrays and no validation `[X_train, X_test, y_train, y_test]`; with `val_size` `[X_train, X_val, X_test, y_train, y_val, y_test]`.
- `test_size`/`val_size` are floats in `(0, 1)` (fraction, at least 1 sample via `floor`) or positive integer counts; `test_size + val_size < n`. A float validation/test size cannot consume the whole dataset.
- `stratify` accepts a 1-D label array and preserves class proportions using largest-remainder allocation; `shuffle` controls permutation; `seed` seeds the RNG.
- All arrays must share first-dimension length; empty input raises.

Feature and label transformers:

| Transformer | Constructor | API and notes |
| --- | --- | --- |
| `StandardScaler` | `StandardScaler(with_mean=True, with_std=True)` | `fit(X)`, `transform(X)`, `fit_transform(X)`, `inverse_transform(X)`. Requires non-empty 2-D numeric `X`. Stores `mean_`, `scale_`, `n_features_in_`. Zero-variance features get `scale_ = 1`. Supports `state_dict()` → `{"mean", "scale"}` and `load_state_dict(state)`. |
| `MinMaxScaler` | `MinMaxScaler(feature_range=(0.0, 1.0))` | `fit`, `transform`, `fit_transform`, `inverse_transform`; requires `low < high`; stores `data_min_`, `data_max_`, `scale_`, `n_features_in_`. Constant features use a range of 1. **No `state_dict`/`load_state_dict`.** |
| `LabelEncoder` | `LabelEncoder()` | `fit(y)`, `transform(y)`, `fit_transform(y)`, `inverse_transform(codes)`. Sorts unique classes into `classes_`; maps labels to integer codes; unknown labels raise `ValueError`. |
| `OneHotEncoder` | `OneHotEncoder(num_classes=None)` | `fit(y)`, `transform(y)`, `fit_transform(y)`, `inverse_transform(onehot)`. Expects integer non-negative labels (use `LabelEncoder` for strings); stores `n_classes_`; `inverse_transform` returns `argmax`. `num_classes` fixes/validates the width. |
| `Normalizer` | `Normalizer(norm="l2")` | Row-wise normalization with `norm` in `{"l1", "l2", "max"}`. `fit(X)` validates and returns `self`, `transform(X)`, `fit_transform(X)`. Zero rows remain zero. **There is no `inverse_transform`.** |

```python
import numpy as np
from neuralpy.data import LabelEncoder, OneHotEncoder, StandardScaler

scaler = StandardScaler().fit(X_tr)
X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)
assert np.allclose(scaler.inverse_transform(X_tr_s), X_tr)

state = scaler.state_dict()
restored = StandardScaler().load_state_dict(state)

encoder = LabelEncoder().fit(y_tr)
codes = encoder.transform(y_tr)
labels = encoder.inverse_transform(codes)
onehot = OneHotEncoder().fit_transform(codes)
```

```python
compute_class_weights(y, num_classes=None, normalize=True) -> np.ndarray
```

- Balanced inverse-frequency weights: `n_samples / (n_classes * class_count)` per class. With `normalize=True` (default) weights are rescaled to mean 1. Integer labels only; classes with zero samples raise `ValueError`; labels out of range raise. Pass the result to `CrossEntropy(class_weights=...)`.

### 13.4 Image and batch augmentation

All augmentation helpers expect channels-last images `(N, H, W, C)` (converted to float if needed). With `labels` given they return `(images, labels)`; otherwise just `images`. `rng` defaults to the global NeuralPy RNG if omitted.

```python
random_horizontal_flip(images, labels=None, p=0.5, rng=None)
random_translate(images, labels=None, max_shift=2, rng=None)
gaussian_noise(images, labels=None, std=0.01, rng=None)
mixup(x, y, alpha=0.2, num_classes=None, rng=None)
augment_batch(images, labels=None, horizontal_flip=0.0, max_shift=0, noise_std=0.0, rng=None)
```

- `random_horizontal_flip`: flips each image independently with probability `p` (`0 <= p <= 1`).
- `random_translate`: shifts each image by independent integer `(dy, dx)` in `[-max_shift, max_shift]` with zero fill; `max_shift` non-negative int.
- `gaussian_noise`: adds zero-mean Gaussian noise with standard deviation `std >= 0`.
- `mixup`: returns `(mixed_x, mixed_y)` with soft targets. 1-D integer labels are converted to one-hot (`num_classes` inferred as `max + 1` if omitted); 2-D targets are treated as soft targets. A single `lambda ~ Beta(alpha, alpha)` mixes a random permutation. With `alpha <= 0`, `x` is returned as a float64 copy and `y` as float one-hot/soft targets (no mixing).
- `augment_batch`: applies horizontal flip (if `horizontal_flip > 0`), random translation (if `max_shift > 0`) and Gaussian noise (if `noise_std > 0`) in that order using the same RNG.

---

## 14. Parallel execution

`neuralpy.parallel` provides backend pools plus three facades. All backends preserve input order and support context-manager use; using a backend after `close()` raises `RuntimeError`.

### 14.1 Backends

```python
Backend(num_workers=None)                     # base: execute(fn, items), close()
SequentialBackend(num_workers=None)           # runs inline
ThreadBackend(num_workers=None)               # persistent ThreadPoolExecutor
MultiprocessingBackend(num_workers=None, initializer=None, initargs=())
make_backend(backend="thread", num_workers=None, **kwargs) -> Backend
default_num_workers(num_workers=None) -> int
```

- `default_num_workers(None)` returns `max(1, os.cpu_count() or 1)`; explicit values must be positive integers.
- `make_backend` accepts a `Backend` instance or a backend alias: `"sequential"` (also `"serial"`, `"single"`; returns `SequentialBackend(1)`), `"thread"` (also `"threads"`, `"threading"`), `"process"` (also `"processes"`, `"multiprocessing"`, `"mp"`). Extra kwargs (e.g. `initializer`, `initargs`) are forwarded to the chosen backend (the process backend).
- `MultiprocessingBackend` uses a spawn-context `ProcessPoolExecutor` (`mp_context="spawn"`), so worker functions must be module-level/importable and all items/results picklable. Threads require the model/functions to be deep-copyable where replicas are made.
- `backend.execute(fn, items)` applies `fn` to each item and returns results in input order. `SequentialBackend` has no pool; thread/process pools are persistent until `close()`/context exit.

```python
from neuralpy.parallel import make_backend

with make_backend("thread", num_workers=2) as backend:
    results = backend.execute(len, [[1, 2], [3], []])   # [2, 1, 0]
```

### 14.2 `DataParallelRunner`

```python
DataParallelRunner(model, num_workers=None, backend="thread")
```

- Wraps the same compiled model instance and splits each batch across backend workers (replicas are copies of the model; gradients/losses are scaled and accumulated into the master model's existing gradients).
- `shard_indices(num_samples, num_shards) -> list[np.ndarray]` gives contiguous near-equal index shards; the runner uses the same sharding.
- `compute_gradients(x, y=None) -> dict` — runs forward/backward across shards on replicas, accumulates gradients into the master model (call `model.zero_grad()` first), and returns a statistics dict including loss components (used keys include `loss`/`data_loss`/`aux_loss`). For self-supervised models `y=None` defaults targets to `x`.
- `accumulate_gradients(x, y=None, scale=1.0) -> dict` — like `compute_gradients` but multiplies gradients by `scale` and **adds** to existing master gradients (preserves them), so micro-batch accumulation works. Used by `Trainer` when `parallel` is set.
- `train_step(x, y=None, clip_norm=None, clip_value=None) -> float` — accumulate gradients over the full batch, optionally clip, step the master optimizer, and return the loss.
- `fit(X, y=None, epochs=100, batch_size=32, validation_data=None, **kwargs)` — delegates to `Trainer(model, parallel=self, ...)`; supports the trainer kwargs (`callbacks`, `scheduler`, `early_stopping`, `validation_split`, `verbose`, `seed`, etc.). Returns `History`.
- `close()` and context-manager support. The runner requires a compiled model.
- Also usable via `model.fit(..., parallel=runner)`, where the runner must wrap the same model.

**Parity caveats.** Exact parity with single-process training is only expected for sample-decomposable deterministic objectives (verified for MSE and cross-entropy MLPs with/without L1/L2). BatchNorm running-stat updates, dropout/VAE randomness, and MoE auxiliary losses computed on replicas are not synchronised back to the master, so such models can diverge. Thread replicas must be `copy.deepcopy`-able; process mode requires picklable models under spawn and adds startup/per-batch serialization overhead.

```python
from neuralpy import MLP
from neuralpy.parallel import DataParallelRunner

model = MLP(16, 3, hidden_dims=(48, 24), loss="mse", optimizer="adam", lr=0.005, seed=0)
with DataParallelRunner(model, num_workers=2, backend="thread") as runner:
    history = model.fit(X_train, y_train, epochs=10, batch_size=64,
                        val=(X_val, y_val), parallel=runner, seed=0)
```

### 14.3 `InferenceParallel`

```python
InferenceParallel(model, num_workers=None, backend="thread")
```

- `predict(x, batch_size=None)` and `__call__(x, batch_size=None)`: run eval-mode inference, splitting samples across workers, preserving sample order, and returning concatenated predictions. Master weights/state are synchronised to replicas before **every** call, so mutations to the master model are picked up.
- Context-manager support and `close()`.

```python
from neuralpy.parallel import InferenceParallel

with InferenceParallel(model, num_workers=2, backend="thread") as parallel:
    predictions = parallel.predict(X_test, batch_size=128)
```

### 14.4 `ExpertParallelExecutor`

```python
ExpertParallelExecutor(num_workers=None, backend="thread")
```

- Executor implementing `forward(x, indices, gates, experts, training=False)` and `backward(grad, cache, experts)` for `MoELayer`/`SparseMoE(..., expert_parallel=executor)`.
- Supports **sparse top-k routing only** (the layer rejects other combinations). Tokens assigned to each expert are dispatched to workers.
- In process mode, backward can be called only once per forward cache, and expert buffer updates (e.g. BatchNorm running stats) are not copied back from workers. Use a thread backend when determinism/simple copy-back is needed, or keep expert modules stateless.
- Context-manager support and `close()`.

```python
from neuralpy import SparseMoE
from neuralpy.parallel import ExpertParallelExecutor

with ExpertParallelExecutor(num_workers=2, backend="thread") as executor:
    model = SparseMoE(8, 4, num_experts=4, top_k=2, hidden_dims=(32,),
                      expert_parallel=executor, loss="cross_entropy",
                      optimizer="adam", lr=0.01, seed=0)
    model.fit(X_train, y_train, epochs=5, batch_size=32, verbose=0, seed=0)
```

---

## 15. Pruning and fake quantization

### 15.1 Mask-based pruning

Pruning attaches a boolean mask to a `Parameter`, sets masked weights to zero, and re-applies the mask after every optimizer step. Shapes and dense storage never change: there is **no memory or speed benefit**. Masks are stored in archives and restored authoritatively on load.

```python
compute_mask(param, amount, dim=None, method="magnitude") -> np.ndarray
set_parameter_mask(param, mask, accumulate=True) -> np.ndarray
clear_parameter_mask(param) -> None
prune_parameter(param, amount, dim=None, method="magnitude", accumulate=True) -> np.ndarray
apply_pruning(model, amount, dim=None, method="magnitude", include_bias=False, accumulate=True) -> dict
prune_model(...)   # alias of apply_pruning
model.prune(amount, dim=None, method="magnitude", include_bias=False, accumulate=True) -> dict
pruning_statistics(model) -> dict
```

- `amount` must be finite and in `[0, 1)`. The number of entries removed is `round(amount * count)` (for structured pruning, `count` is the number of slices along `dim`).
- `dim=None`: unstructured per-element pruning ranked by `|w|`. `dim=<int>`: structured pruning removes entire slices along that axis, scored by the L2 norm of each slice. `method` accepts `"magnitude"` (also `l1`, `abs`, `weight_magnitude` aliases).
- `accumulate=True` (default) intersects a new mask with any existing mask (never unprunes); `accumulate=False` replaces the mask.
- `prune_parameter` and `apply_pruning`/`prune_model`/`model.prune` target trainable weight parameters (`requires_grad` and `decay=True`); biases are skipped unless `include_bias=True`. They zero masked weights, set masks (with accumulation), and return a statistics dict.
- `clear_parameter_mask(param)` removes the mask only; it does **not** restore previously zeroed weights.
- `pruning_statistics(model)` returns keys: `parameter_sparsity` (zero fraction over all parameters), `zero_elements`, `total_elements`, `mask_sparsity` (masked fraction among masked tensors), `masked_elements`, `masked_parameters`, `per_parameter` (dict keyed by parameter name with `shape`, `size`, `sparsity`, `masked_fraction`, and `has_mask`). `apply_pruning`/`prune_model`/`model.prune` augment those statistics with `pruned_parameters` (list of names), `target_count`, `amount`, and `dim`.

```python
from neuralpy import MLP
from neuralpy.utils import clear_parameter_mask, pruning_statistics

model = MLP(12, 2, hidden_dims=(64, 32), loss="mse", optimizer="adam", seed=0)
model.fit(X_train, y_train, epochs=12, batch_size=32, verbose=0)

stats = model.prune(0.5)                 # unstructured 50% of decay=True weights
print(stats["mask_sparsity"], stats["parameter_sparsity"])
model.prune(0.25, dim=-1)                # structured: remove 25% of slices along last axis
model.prune(0.2, include_bias=True)      # allow biases to be pruned
print(pruning_statistics(model))
```

### 15.2 Fake (simulated) quantization

Quantization here is **fake weight-only affine quantization for evaluation**: weights are quantized and dequantized back to float and written over the original arrays. No integer kernels or compact storage are used.

```python
quantize_tensor(values, bits=8, axis=None, symmetric=False) -> (dequantized, meta)
dequantize(q, scale, zero_point=None) -> np.ndarray
fake_quantize_parameter(param, bits=8, axis=None, symmetric=False) -> dict
quantize_model(model, bits=8, per_channel=True, symmetric=False, include_bias=False) -> dict
estimate_quantized_size(model, bits=8, per_channel=True, symmetric=False) -> dict
```

- `quantize_tensor`: `bits` must be an integer in `[2, 16]`. `axis=None` uses per-tensor scaling; `axis=int` uses per-channel scaling along that axis. `symmetric=False` is asymmetric unsigned affine quantization; `symmetric=True` uses a signed symmetric range with zero point 0. Returns `(dequantized_float_array, meta)`.
- `meta` keys: `q` (integer codes), `scale`, `zero_point`, `bits`, `axis`, `symmetric`, `qmin`, `qmax`, `max_abs_error`, `mean_abs_error`, `rmse`. `dequantize(q, scale, zero_point)` reconstructs floats (broadcasting `scale`/`zero_point` as needed).
- `fake_quantize_parameter` overwrites `param.data` with dequantized values in the parameter's existing float dtype and returns the tensor metadata/error stats **without** `q` (the integer codes), plus `shape`; `axis=None` means per-tensor when called directly. If the parameter has a pruning mask it is re-applied afterwards.
- `quantize_model` fake-quantizes trainable weight tensors: by default parameters with `ndim >= 2`; with `include_bias=True` all trainable `requires_grad` parameters (note: it does not filter on `decay`). `per_channel=True` quantizes along the **last axis**; `per_channel=False` uses per-tensor scaling. Returns a report with keys `bits`, `per_channel`, `symmetric`, `quantized_parameters`, `num_parameters`, `elements`, `float_weight_bytes`, `packed_weight_bytes`, `overhead_bytes`, `estimated_quantized_bytes`, `estimated_compression_ratio`, `max_abs_error`, `mean_abs_error`, `rmse`, `note`, `per_parameter`. A summary is stored at `model._quantization` as `{"bits", "per_channel", "symmetric", "report"}` where `report` is the returned report without `per_parameter`.
- `estimate_quantized_size` is purely analytical (no model mutation): returns `bits`, `per_channel`, `symmetric`, `num_parameters`, `float_bytes`, `packed_weight_bytes`, `overhead_bytes`, `estimated_total_bytes`, `estimated_compression_ratio`, `note`. It is not the size of a saved `.npz` archive.
- There is no quantization-aware training (QAT). `quantize_tensor` provides actual integer codes/scale/zero-point for offline analysis.

```python
from neuralpy.utils import (
    dequantize, estimate_quantized_size, fake_quantize_parameter,
    quantize_model, quantize_tensor,
)

est = estimate_quantized_size(model, bits=8, per_channel=True, symmetric=False)
print(est["estimated_total_bytes"], est["estimated_compression_ratio"])

report = quantize_model(model, bits=8, per_channel=True, symmetric=False)
print(report["max_abs_error"], report["rmse"], report["estimated_compression_ratio"])

values = model.layers[0].W.data
dequantized, meta = quantize_tensor(values, bits=8, axis=0, symmetric=True)
restored = dequantize(meta["q"], meta["scale"], meta["zero_point"])
```

---

## 16. Profiling, memory accounting and benchmarking

### 16.1 Timing and benchmarks

```python
TimingResult(name, repeats, mean_ms, median_ms, min_ms, max_ms, std_ms, total_s,
             samples=None, per_sample_ms=None, samples_per_second=None, extra={})
```

- Dataclass returned by timing helpers; `.to_dict()` returns all fields with `extra` flattened into the top-level dict. `samples_per_second` is `1000 * samples / mean_ms`.

```python
time_function(fn, repeats=5, warmup=1, name="call", samples=None) -> TimingResult
```

Runs `warmup` untimed calls, then `repeats` timed calls (`repeats >= 1`, `warmup >= 0`, optional positive `samples` for throughput fields).

Benchmark functions (defaults differ):

```python
benchmark_forward(model, x, training=False, repeats=10, warmup=1) -> TimingResult
benchmark_inference(model, x, batch_size=None, repeats=10, warmup=1) -> TimingResult
benchmark_forward_backward(model, x, y=None, repeats=5, warmup=1) -> TimingResult
benchmark_training_step(model, x, y=None, repeats=5, warmup=1) -> TimingResult
benchmark_model(model, x, y=None, repeats=5, warmup=1, batch_size=None) -> dict
snapshot_model_state(model) -> dict
restore_model_state(model, snapshot) -> None
```

- `benchmark_forward` times `model.forward(x, training=training)` (default eval); `benchmark_inference` times `model.predict(x, batch_size=...)`; `benchmark_forward_backward` times `model.loss_and_gradients(x, y, training=True)`; `benchmark_training_step` times `model.train_step(x, y)`.
- The training benchmarks accept `y=None` only for self-supervised models, where targets default to `x`. They snapshot and restore parameters, buffers and optimizer state in a `finally` block, so benchmarking does not mutate weights. **RNG state is not restored** (dropout/VAE/denoising noise advances). `benchmark_forward_backward` leaves parameter gradients populated from the last measured pass; `benchmark_training_step` leaves the restored state but the final gradients/zeroing reflect the last step.
- `snapshot_model_state`/`restore_model_state` expose this snapshot mechanism (`state_dict` copies plus optimizer `state_dict`).
- `benchmark_model` returns `{"model", "params", "trainable_params", "memory_bytes", "forward", "inference"}` and, when `y` is given (or the model is self-supervised) and the model is compiled, adds `"forward_backward"` and `"training_step"` dicts. Each timing entry is `TimingResult.to_dict()`.

```python
from neuralpy.profiling import benchmark_model

bench = benchmark_model(model, X_test, y_test, repeats=5, warmup=1, batch_size=64)
print(bench["forward"]["mean_ms"], bench["inference"]["mean_ms"])
print(bench["forward_backward"]["mean_ms"], bench["training_step"]["mean_ms"])
```

### 16.2 Memory accounting

```python
parameter_memory(model, trainable_only=False, itemsize=None) -> dict
buffer_memory(model) -> dict
gradient_memory(model, itemsize=None) -> int
optimizer_state_memory(optimizer) -> dict
estimate_training_memory(model, optimizer_slots=None, itemsize=None) -> dict
MemoryTracker()
```

- `parameter_memory`: `{"total_bytes", "total_mb", "by_parameter"}`. `itemsize` overrides the storage dtype size (e.g. pass `1` to estimate 8-bit storage).
- `buffer_memory`: `{"total_bytes", "total_mb", "by_buffer"}`.
- `gradient_memory`: total bytes for one gradient array per parameter (uses existing grad dtype or 8 bytes; `itemsize` overrides).
- `optimizer_state_memory`: actual byte usage of optimizer state arrays (`{"total_bytes", "total_mb", "by_parameter"}`), empty before the first optimizer step.
- `estimate_training_memory`: returns `parameter_bytes`, `trainable_parameter_bytes`, `buffer_bytes`, `gradient_bytes`, `optimizer_state_bytes`, `optimizer_bytes_source`, `total_bytes`, `total_mb`, `notes`. Optimizer state uses actual allocated bytes if present; otherwise `trainable_parameter_bytes * slots`, where `slots` comes from the optimizer's `state_slots` property (plain SGD = 0, SGD with momentum = 1, Adam/AdamW = 2, Adam with `amsgrad=True` = 3, RMSProp = 1 + centered + momentum) unless an explicit `optimizer_slots=` override is passed. If no optimizer is attached the fallback is 2. **Excludes activations, temporaries and Python overhead.**
- `MemoryTracker()` takes **no constructor arguments** (the `enabled` attribute defaults to `True` and can be set to `False` on an instance). It is a `tracemalloc` context manager; after exit, attributes `before_bytes`, `current_bytes`, `peak_bytes`, `delta_bytes`, `delta_peak_bytes` hold byte counts, and `to_dict()` additionally provides `delta_mb`, `delta_peak_mb`. If tracing was already active, it resets peak instead of starting/stopping tracemalloc; nested contexts behave accordingly.

```python
from neuralpy.profiling import (
    MemoryTracker, estimate_training_memory, parameter_memory,
)

print(parameter_memory(model)["total_bytes"])
print(estimate_training_memory(model)["total_bytes"])          # uses optimizer.state_slots
print(estimate_training_memory(model, optimizer_slots=2)["total_bytes"])

with MemoryTracker() as tracker:
    _ = model.predict(X_test)
print(tracker.delta_peak_bytes, tracker.peak_bytes, tracker.to_dict()["delta_peak_mb"])
```

### 16.3 `Profiler` and per-layer profiles

```python
Profiler(model)
```

| Method | Defaults | Returns |
| --- | --- | --- |
| `profile_forward(x, training=False, repeats=10, warmup=1)` | `training=False` | `TimingResult` |
| `profile_inference(x, batch_size=None, repeats=10, warmup=1)` | | `TimingResult` |
| `profile_backward(x, y=None, repeats=5, warmup=1)` | | `TimingResult` |
| `profile_training_step(x, y=None, repeats=5, warmup=1)` | | `TimingResult` |
| `profile_layers(x, training=False, repeats=5, warmup=1)` | | `list[LayerProfile]` |
| `report(x, y=None, repeats=5, warmup=1, batch_size=None, include_layers=False, include_training=True)` | | `dict` |

- `profile_layers` requires `model.layers` to be a top-level `ModuleList` (e.g. `Sequential`, `MLP`, CNN classifiers); otherwise it raises `ValueError`. It probes one forward pass to capture per-layer input/output shapes, times each layer on its captured input (excluding the intervening Python loop), restores model buffers afterwards, and reports direct parameter counts per layer. Layer timing does not necessarily sum to end-to-end forward time.
- `LayerProfile(name, layer_type, output_shape, params, timing)` is a dataclass with `.to_dict()` → `{"name", "layer_type", "output_shape", "params", "mean_ms", "min_ms", "max_ms", "std_ms"}`. `format_layer_profiles(profiles)` renders a text table.
- `report` returns `model`, `params`, `trainable_params`, `parameter_memory`, `estimated_training_memory`, `forward`, `inference`; if `include_training=True` and `y` is given and the model is compiled it adds `forward_backward` and `training_step`; if `include_layers=True` it adds `layers` (list of LayerProfile dicts) or, when per-layer profiling is unsupported, `{"layers": {"error": "..."}}` instead of raising.

```python
from neuralpy.profiling import Profiler, format_layer_profiles

profiler = Profiler(model)
report = profiler.report(X_test, y_test, repeats=3, warmup=1, batch_size=64, include_layers=True)
print(report["params"], report["estimated_training_memory"]["total_bytes"])
if isinstance(report.get("layers"), list):
    print(report["layers"][0]["mean_ms"])

if isinstance(getattr(model, "layers", None), __import__("neuralpy").ModuleList):
    profiles = profiler.profile_layers(X_test[:32], repeats=3, warmup=1)
    print(format_layer_profiles(profiles))
```

---

## 17. Utilities: validation, RNG and logging

### 17.1 Validation helpers (`neuralpy.utils.validation`)

```python
check_array(x, name="input", ndim=None, dtype=float) -> np.ndarray
check_finite(x, name="array") -> None
check_int(value, name) -> int
check_positive_int(value, name, allow_zero=False) -> int
check_probability(value, name, allow_one=True) -> float
check_same_shape(a, b, name_a="a", name_b="b") -> None
```

- `check_array`: converts to an ndarray of `dtype`, rejects object/non-numeric data where appropriate, optionally validates exact `ndim`, and respects the supplied name in errors.
- `check_finite`: raises `FloatingPointError` if any element is NaN/inf.
- `check_int`: rejects booleans/floats, returns `int`. `check_positive_int` enforces `> 0`, or `>= 0` with `allow_zero=True`.
- `check_probability`: enforces `[0, 1]` (or `[0, 1)` with `allow_one=False`), rejects non-finite values.
- `check_same_shape`: raises `ValueError` with both names when shapes differ.

### 17.2 Random number helpers (`neuralpy.utils.random`)

```python
get_global_rng() -> np.random.Generator
get_rng(seed=None) -> np.random.Generator
set_seed(seed=None) -> np.random.Generator
```

- `get_global_rng()` returns NeuralPy's shared `Generator` used as the default when modules/initializers/augmentations receive neither `rng` nor `seed`.
- `get_rng(seed=None)` always returns a **new** `np.random.default_rng(seed)` generator (`seed=None` gives a fresh unseeded generator; it does not return the global RNG).
- `set_seed(seed=None)` replaces/seeds the global RNG and returns it.
- Layers/constructors that accept both `rng=` and `seed=` create a private generator from `seed` when given (or use `rng` directly); otherwise they consult the global RNG.

### 17.3 Logging (`neuralpy.utils.logging`)

```python
logger                         # NeuralPy's module-level logging.Logger
get_logger(name=None) -> logging.Logger
set_log_level(level) -> None
```

- `get_logger(name)` returns the NeuralPy logger (or a child logger under it when `name` is supplied); `set_log_level(level)` sets the logger's level (accepts standard `logging` levels/strings such as `"DEBUG"`, `"INFO"`, `"WARNING"`). `logger` is the package logger object. Logging is opt-in; the library does not spam the root logger by default.

### 17.4 Inspection helpers

- `model.named_parameters()`, `model.named_buffers()`, `model.named_modules()`.
- `model.count_params(trainable_only=True)`; `module.count_params(...)`.
- `getattr(module, "extra_repr")()` / `repr(module)` for concise config.
- `model.state_dict()` and `model.get_config()` for in-memory inspection and round-tripping.

---

## 18. Reproducibility

- **Weight initialisation:** pass `seed=` (or an explicit `rng=` `Generator`) to model/layer/architecture constructors. Each module owns a private RNG stream. For a whole model, `model.seed(seed)` reseeds every module's RNG and returns the model. `neuralpy.set_seed(seed)` resets only the global RNG helper used when no explicit RNG is supplied.
- **Shuffling and splits:** `fit(..., seed=...)` seeds the trainer's batch-shuffling/validation-split RNG; `ArrayDataset.split(..., seed=...)`, `train_test_split(..., seed=...)` and `DataLoader(..., seed=...)` seed their respective shuffles/splits. Augmentations accept `rng=` (or use the global RNG).
- **Stochastic layers:** `Dropout`, `DenoisingAutoencoder`, `VariationalAutoencoder` and `MultiHeadAttention` dropout consume their module RNG streams. Create one model per experiment or reseed with `model.seed(...)` before repeating a run.
- **Checkpoints:** training checkpoints store the trainer RNG state and restore it when loaded with the trainer's RNG (via `Trainer`/`load_training_checkpoint(..., rng=...)`), along with model/optimizer/scheduler state and callback scalar state, enabling exact resume for deterministic single-process runs. RNG streams are not stored in model weight archives (`save_model`); store your seed separately for reproducible re-creation.
- **Parallelism:** thread/process parallel training can introduce scheduling-dependent nondeterminism, especially with shared/global RNG use or stochastic layers on replicas; use sequential execution when bitwise reproducibility is required.

```python
import numpy as np
import neuralpy as nf
from neuralpy import MLP

nf.set_seed(0)                      # global RNG used by unseeded helpers
rng = np.random.default_rng(0)
X = rng.normal(size=(64, 8))
y = (X[:, 0] > 0).astype(int)
model = MLP(8, 2, hidden_dims=(16,), loss="cross_entropy", optimizer="adam", seed=42)
model.seed(42)                      # reseed all module RNG streams
history = model.fit(X, y, epochs=5, batch_size=16, seed=123)
```

## 19. Legacy compatibility

The original single-file implementation and its fixtures live untouched in `legacy/`:

| File | Purpose |
| --- | --- |
| `legacy/neural_network.py` | Original single-file NumPy neural network (layers, losses, optimizers, training loop). |
| `legacy/main.py` | Original Iris training script. Requires the external HuggingFace `datasets` package and network access; writes checkpoints into the current working directory. Raw Iris data is not shipped. |
| `legacy/iris_model.npz` | Original trained Iris weights (no metadata; legacy key layout). |
| `legacy/iris_preprocessing.npz` | Arrays `mean`, `std`, `class_names` for Iris preprocessing. |

`legacy/` is not part of the installed wheel; use a repository checkout or the source distribution. `examples/iris_legacy.py` verifies exact parity with `legacy/neural_network.py`.

### Loading the legacy Iris checkpoint

Build the matching legacy architecture as a `NeuralNetwork` and call `model.load(path)` (or `load_model_weights(model, path)`):

```python
import numpy as np
from neuralpy import Adam, CrossEntropy, Dense, Dropout, NeuralNetwork, ReLU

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
model.load("legacy/iris_model.npz")                 # maps legacy 0_W / 0_b / ... keys

prep = np.load("legacy/iris_preprocessing.npz")    # mean, std, class_names
X_normalized = (X_raw - prep["mean"]) / prep["std"]
logits = model.predict(X_normalized)                # raw logits, shape (N, 3)
labels = prep["class_names"][logits.argmax(axis=1)]
```

Key points:

- `NeuralNetwork(layers, loss=...)` defaults to `Adam()` when no optimizer is given; `NeuralNetwork(layers)` without a loss stays uncompiled. `predict` returns raw logits, never softmax.
- Legacy archives use keys `0_W`, `0_b`, `0_gamma`, `0_beta`, `0_mean`, `0_var` (layer-indexed). `load_model_weights`/`model.load` map them to the corresponding module parameters/buffers (e.g. `layers.<idx>.<name>`). Shape mismatches and unexpected keys raise clear errors.
- `load_model("legacy/iris_model.npz")` raises `ValueError`: legacy archives have no `__meta__` metadata/config, so the class cannot be reconstructed. Use `model.load(...)` / `load_model_weights(...)`.
- `examples/iris_legacy.py` compares NeuralPy against `legacy/neural_network.py` and reports `max |neuralpy - legacy| logits = 0.000e+00`.
- Legacy `Adam(weight_decay=...)` applied decoupled decay only to parameters named `"W"`. NeuralPy `Adam` applies L2 decay through gradients to all `decay=True` parameters; use `AdamW` when you want decoupled decay for a migrated model.

### Differences and bug fixes in the new implementation

The legacy files were intentionally left unchanged. NeuralPy fixes these issues:

| Original behaviour | Issue | NeuralPy |
| --- | --- | --- |
| One module-global RNG for initialisers and dropout | Model creation order changes weights; no independent seeding | Per-module RNGs, explicit `seed=`/`rng=`, `set_seed` helper |
| Gradients overwritten on backward; no zeroing step | No accumulation; stale gradients linger | `Parameter.grad` accumulates; `zero_grad()`; trainer handles it |
| Optimizer state keyed by `(layer_index, name)` | Breaks when modules move; not serialisable | State keyed by parameter name, saved in checkpoints |
| `Adam(weight_decay=...)` decoupled only on `"W"` arrays | Misleading semantics; other weights never decay | `Adam` uses L2 on `decay=True` params; `AdamW` is decoupled |
| BatchNorm replaced running-stat arrays without validation | Buffers could detach; bad shapes silently propagated | Validated in-place buffer updates |
| `Dropout(p)` accepted invalid `p` including `1` | NaN/inf at runtime | `p` validated to `[0, 1)` |
| Minimal loss/target validation | Cryptic errors or wrong normalisation | Validated logits/targets, soft targets, label smoothing, class weights, `ignore_index` |
| Training loop without validation/callbacks/etc. | Hard to reproduce or extend | Full `Trainer` with seeded shuffling, validation, callbacks, schedulers, early stopping, clipping, L1/L2, gradient accumulation |
| Raw `.npz` weights without metadata | Not self-describing; silent wrong loads | Metadata + legacy key mapping + shape checks |
| Dense layers and basic losses only | Limited scope | CNN, attention/transformer layers, AE/VAE, MoE, pruning, simulated quantization, profiling, parallel helpers |

---

## 20. Runnable examples

Eight scripts in `examples/` each define `main()` and can be run from the repository root:

```bash
.venv/bin/python examples/iris_legacy.py
# or, after installing the package:
python examples/iris_legacy.py
```

| Script | Demonstrates | Reference output in this repository |
| --- | --- | --- |
| `iris_legacy.py` | Loading `legacy/iris_model.npz` and `legacy/iris_preprocessing.npz`; exact comparison with `legacy/neural_network.py`. | `Max |neuralpy - legacy| logits: 0.000e+00` |
| `regression_mlp.py` | `MLP` regression with validation, `EarlyStopping`, `StepLR`, `CSVLogger`, save/load round-trip. | Validation RMSE 0.0839; reloaded predictions match. |
| `classification_mlp.py` | `Sequential` Dense/BatchNorm/Dropout classifier, stratified split, confusion matrix and macro metrics. | Test accuracy 1.0000. |
| `cnn_demo.py` | `CNNClassifier` on synthetic channels-last brightness-pattern images. | Test accuracy 1.0000 after 8 epochs. |
| `autoencoder_vae.py` | `Autoencoder`, `DenoisingAutoencoder`, `VariationalAutoencoder` on a synthetic manifold. | AE MSE 0.00362; VAE ELBO 0.17337; samples shape `(4, 8)`. |
| `moe_demo.py` | `SparseMoE` training, routing stats/visualisation data, standalone `MoELayer`. | Test accuracy 1.0000; expert counts `[70, 86, 30, 54]`. |
| `parallel_training.py` | `DataParallelRunner` across sequential/thread/process and `InferenceParallel` parity checks. | `max|dW| <= 2.22e-16`; inference `max|dPred| = 0`. |
| `pruning_quantization_profiling.py` | 50% pruning, mask persistence, size estimate, fake quantization, benchmark and `Profiler` report. | 8-bit estimated compression 6.29x; benchmark and per-layer profile printed. |

All examples use small synthetic data (or the saved Iris checkpoint) and finish quickly offline.

---

## 21. Known limitations

1. **No automatic differentiation.** Every module writes its own backward pass; custom modules must cache forward state and implement `backward`.
2. **No mixed precision.** No fp16/bf16 autocast, loss scaling or low-precision kernels; computation uses NumPy floating dtypes, primarily `float64`.
3. **Fake, weight-only, evaluation-oriented quantization.** `quantize_model`/`fake_quantize_parameter` overwrite float weights with dequantized approximations; arrays stay float, kernels stay float, and there is no speed or memory benefit. `estimate_quantized_size` is analytical, not archive size.
4. **Mask-based pruning.** Weights are zeroed and stay zero, but dense storage/shapes/kernels are unchanged; no sparse storage, memory saving or speedup. `clear_parameter_mask` does not restore zeroed values.
5. **MoE does not reduce parameter storage.** Sparse dispatch saves compute only; all expert parameters are allocated and saved.
6. **`DataParallelRunner` scope.** Targets sample-decomposable deterministic objectives (verified for deterministic MLPs with MSE/cross-entropy, with/without L1/L2). BatchNorm running-stat updates, dropout/VAE randomness and MoE auxiliary losses on replicas are not aggregated back to the master. Thread replicas must be deep-copyable; process mode requires picklable models under spawn and adds startup/serialization overhead.
7. **`ExpertParallelExecutor` scope.** Sparse top-k MoE only; process mode allows one backward per forward cache and does not copy expert buffer updates back from workers.
8. **No training-set accuracy per epoch in `History`.** It records training losses, learning rate, time and validation metrics; use `evaluate`/`predict` for dataset-level training metrics.
9. **No GPU, sparse kernels, ONNX or TorchScript export.** `model.export` writes a metadata-and-weights `.npz` archive (optimizer omitted). Everything runs on CPU with NumPy/BLAS.
10. **No pickle serialization.** Archives are `.npz` with JSON metadata; non-`.npz` extensions and missing-parent directories are rejected by savers (except checkpoint functions, which create parent directories).
11. **Per-layer profiling requires a top-level `layers` `ModuleList`.** Other architectures yield an error entry in `Profiler.report(..., include_layers=True)`.
12. **Python support is verified on 3.9–3.14.** The full test suite and examples passed across that matrix; the legacy checkpoints remain supported as documented above.
13. **Legacy script caveats.** `legacy/main.py` needs HuggingFace `datasets` plus network access, writes checkpoints to the current working directory, and raw Iris data is not shipped. `legacy/` is not in the wheel.
14. **Benchmark scope.** Results are single-machine measurements with unpinned BLAS threads; PyTorch baseline numbers are absent when PyTorch is not installed.

Additional API-level caveats worth remembering:

- `fit`/`Trainer` accept only arrays, not `DataLoader`s; callbacks must be `Callback` instances (not classes or plain functions); use `LambdaCallback` to wrap functions.
- `Trainer.evaluate` always uses default metrics for the loss; use `model.evaluate(..., return_metrics=True)` for configured/custom model metrics.
- `Normalizer` has no `inverse_transform`; `MinMaxScaler` has no `state_dict`/`load_state_dict`; `StandardScaler` has both.
- `ModelCheckpoint` does not create parent directories (unlike `BestModelCheckpoint`, `CheckpointManager`, `CSVLogger` and `save_training_checkpoint`).
- `register_loss(name, factory)` has no `aliases` parameter (unlike `register_architecture`).
- `MemoryTracker()` takes no constructor args; `grad_check_model` defaults to `max_params=None`; `default_num_workers(None)` uses the CPU count.
- `ReduceLROnPlateau` requires validation data with `validation_freq=1` when used through `Trainer`/`fit`.

---

## 22. Troubleshooting and FAQ

**`ModuleNotFoundError: No module named 'neuralpy'` when running an example from another directory.**
Install the package (`pip install -e .` or `pip install .`) or run from the repository root. Repository example scripts insert the project root into `sys.path`.

**`TypeError: callbacks must be Callback instances, got type` (or similar).**  
Pass callback objects, not classes: `callbacks=[CSVLogger("log.csv"), ModelCheckpoint("best.npz")]`. For plain functions use `LambdaCallback(on_epoch_end=lambda trainer: ...)`.

**`TypeError: MemoryTracker() takes no arguments`.**  
`MemoryTracker` has no constructor options; create `tracker = MemoryTracker()` and optionally set `tracker.enabled = False`.

**`load_model("legacy/iris_model.npz")` fails with `ValueError`.**  
Legacy archives have no metadata. Build the matching `NeuralNetwork([...], loss=CrossEntropy(), optimizer=Adam(...))` and call `model.load("legacy/iris_model.npz")` or `load_model_weights(model, path)`.

**Training loss is not decreasing.**  
Check the learning rate (`lr=0.01` is a reasonable Adam starting point on small problems), ensure classification targets are zero-based integer labels for `CrossEntropy` with 2-D logits, normalize input features, and consider `clipnorm=1.0`. Use `grad_check_model` to rule out custom-layer gradient bugs. Remember losses expect raw logits, not softmax probabilities.

**`ValueError: y is required for training (this model is not self-supervised)`.**  
Pass targets, or use `Autoencoder`/`DenoisingAutoencoder`/`VariationalAutoencoder`, which set `self_supervised=True` and accept `fit(X)` / `evaluate(X)`.

**`fit` rejects my `DataLoader`.**  
`fit` and `Trainer` take NumPy arrays. Iterate the loader and call `model.train_step(xb, yb)` manually, or implement your own training loop with `loss_and_gradients` and `optimizer.step`.

**`RuntimeError: Model must be compiled before training`.**  
Call `model.compile(optimizer=..., loss=...)` or pass both `loss`/`optimizer` to the model constructor. `Sequential([...])` without those stays uncompiled; `NeuralNetwork(layers)` without a loss stays uncompiled.

**Dropout/validation results differ between runs.**  
Pass `seed=` to model/layer constructors and `fit(..., seed=...)`; pass seeds to `DataLoader`/splits/augmentations or explicit `rng=`. Avoid thread/process parallelism when bit-exact reproducibility matters. `model.seed(seed)` reseeds all module RNGs. Training benchmarks restore weights but not RNG streams, so profiling can advance dropout/VAE RNG state.

**Why does `model.predict` return logits instead of probabilities?**  
By design (and legacy compatibility). Apply `Softmax()(logits, training=False)` for class probabilities or `sigmoid(logits)` for binary probabilities; `predict_classes` on classifiers returns `argmax` labels directly.

**Why does `set_parameter_mask`/pruning not make my model faster or smaller?**  
Pruning is mask-based over dense arrays: weights are zeroed and kept zero, shapes stay the same. Likewise fake quantization keeps float arrays; use `quantize_tensor` if you need integer codes for offline analysis.

**Why does changing/adding a parameter inside a plain Python list not register it?**  
Parameters/modules register only when assigned directly as attributes. Use `ModuleList` for lists of child modules, `register_parameter`/`Parameter` attributes for parameters, or `register_buffer` for persistent arrays.

**Process backend hangs or fails to pickle my model.**  
`MultiprocessingBackend` uses the `spawn` start method: models/items must be picklable and worker functions module-level. Prefer the thread backend unless per-item work is heavy.

**`ValueError: Could not format checkpoint filepath` or `ModelCheckpoint` save failure.**  
`ModelCheckpoint` formats only the `{epoch}` and `{<monitor>}` placeholders (ordinary Python format specs such as `{epoch:03d}` and `{val_loss:.4f}` work, but other brace expressions raise `ValueError`), and it requires the parent directory to already exist. Create it with `os.makedirs(..., exist_ok=True)` or use `BestModelCheckpoint`/`CheckpointManager`/`CSVLogger`, which create directories.

**`ValueError: ModelCheckpoint monitor 'val_loss' not found` / `EarlyStopping` monitor error.**  
Validation keys only exist when validation data or `validation_split` is used. For training-only runs monitor `"loss"`. With `validation_freq > 1`, validation keys are absent before the first validation epoch and `NaN` on skipped epochs; `EarlyStopping`/`ModelCheckpoint`/`BestModelCheckpoint` ignore `NaN` values and wait for the first finite validation result. A custom callback reading `val_loss` directly should check for `NaN`.

**`ValueError: ReduceLROnPlateau requires validation data` or `validation_freq=1`.**  
Pass `val=(X_val, y_val)`/`validation_data=` or `validation_split`, and keep `validation_freq=1` (the trainer passes `val_loss` to the scheduler).

**`AttributeError: 'Normalizer' object has no attribute 'inverse_transform'`.**  
`Normalizer` supports only `fit`, `transform`, `fit_transform`. Keep the original row norms if you need to undo normalization.

**`AttributeError: 'MinMaxScaler' object has no attribute 'state_dict'`.**  
Use `StandardScaler.state_dict()`/`load_state_dict()`, or persist `MinMaxScaler.data_min_`/`data_max_`/`feature_range` manually and restore/refit as needed.

**`TypeError: register_loss() got an unexpected keyword argument 'aliases'`.**  
`register_loss(name, factory)` has no aliases argument; call it once per name you want to expose. `register_architecture(name, cls=None, *, aliases=())` does support aliases.

**Why do `model.evaluate(..., return_metrics=True)` and validation metrics differ from `model.metrics`?**  
`model.evaluate` uses configured `model.metrics` (or the `metrics=` argument). `Trainer` validation and `Trainer.evaluate` use `evaluate_predictions` with default metrics for the loss (e.g. `Accuracy` for `CrossEntropy`, `BinaryAccuracy` for `BinaryCrossEntropy`, none for regression). Pass metrics through `model.evaluate` if you need custom ones at evaluation time.

**Why is validation `loss` larger/smaller than my training `loss`?**  
Training epoch loss averages data, auxiliary and regularization losses; validation `loss = data_loss + aux_loss` (no `reg_loss`), computed in eval mode (dropout off, BatchNorm running stats). In `Model.evaluate`, `loss` also excludes `reg_loss`. Auxiliary losses appear only when nonzero.

**`model.summary(input_shape=...)` shows no shape probing.**  
Shape probing runs only when the model has a top-level `ModuleList` named `layers` (e.g. `Sequential`, `MLP`, CNN classifiers). For other models, summary still lists modules and parameter counts.

**`DataLoader` yields a single array instead of `(x, y)`.**  
The dataset had no targets (`ArrayDataset(X)`/plain ndarray). Use `DataLoader((X, y), ...)` or `ArrayDataset(X, y)`.

**`ValueError: CrossEntropy requires 2-D logits` / labels out of range.**  
The model output must be `(N, C)` raw logits and labels integer in `[0, C)` (or soft targets `(N, C)` with rows summing to 1). Check the final `Dense` output size and do not include `Softmax` before the loss.

**Where are training checkpoints vs model archives?**  
`Model.save`/`save_model`/`ModelCheckpoint` save **model archives** (metadata config + weights + masks + optional optimizer) that `load_model` can reconstruct. `Trainer.save_checkpoint`, `save_training_checkpoint`, `CheckpointManager`, `BestModelCheckpoint` save **training checkpoints** (also epoch, history, scheduler, callback scalars, RNG and `format="neuralpy.checkpoint"`). Use `load_training_checkpoint`/`Trainer.resume_from` for the latter.

---

## 23. Complete public API index (273 exports)

`neuralpy.__all__` contains 273 names: `__version__` plus 272 names re-exported from the sub-packages below. Every name listed is available both from its sub-package and at the top level (`import neuralpy as nf; nf.<name>`).

### `neuralpy.core` — 42 names

`Module`, `Layer`, `ModuleList`, `Model`, `Sequential`, `NeuralNetwork`, `Parameter`, `save_model`, `load_model`, `load_model_weights`, `grad_check_layer`, `grad_check_model`, `numerical_gradient`, `format_grad_check`, `layer_to_config`, `layer_from_config`, `layers_from_config`, `KNOWN_INITS`, `initialize_weights`, `compute_fans`, `resolve_init_name`, `xavier_normal`, `xavier_uniform`, `he_normal`, `he_uniform`, `lecun_normal`, `lecun_uniform`, `orthogonal`, `zeros`, `ones`, `constant`, `normal`, `uniform`, `sigmoid`, `softmax`, `log_softmax`, `one_hot`, `im2col`, `col2im`, `conv_output_size`, `conv2d_forward`, `conv2d_backward`.

### `neuralpy.layers` — 23 names

`Dense`, `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `Softmax`, `GELU`, `Identity`, `get_activation`, `Dropout`, `BatchNorm`, `LayerNorm`, `Flatten`, `Conv2D`, `MaxPool2D`, `AvgPool2D`, `GlobalAveragePooling2D`, `Embedding`, `MultiHeadAttention`, `TransformerBlock`, `Residual`, `ResidualMLPBlock`, `resolve_norm`.

### `neuralpy.losses` — 15 names

`Loss`, `MSE`, `MAE`, `Huber`, `CrossEntropy`, `BinaryCrossEntropy`, `L1Regularizer`, `L2Regularizer`, `WeightDecay`, `register_loss`, `list_losses`, `get_loss`, `resolve_loss`, `l1_penalty`, `l2_penalty`.

### `neuralpy.optimizers` — 12 names

`Optimizer`, `SGD`, `RMSProp`, `Adam`, `AdamW`, `clip_grad_norm_`, `clip_grad_value_`, `compute_grad_norm`, `register_optimizer`, `list_optimizers`, `get_optimizer`, `resolve_optimizer`.

### `neuralpy.architectures` — 26 names

`Architecture`, `MLP`, `DeepMLP`, `WideMLP`, `ResidualMLP`, `FullyConnectedClassifier`, `FullyConnectedRegressor`, `BasicCNN`, `DeepCNN`, `ResNetCNN`, `CNNClassifier`, `ResidualConvBlock`, `Autoencoder`, `DenoisingAutoencoder`, `VariationalAutoencoder`, `DenseMoE`, `SparseMoE`, `Top1MoE`, `Top2MoE`, `ResidualMoE`, `HierarchicalMoE`, `CNNMoE`, `register_architecture`, `get_architecture`, `list_architectures`, `create_architecture`.

### `neuralpy.moe` — 29 names

`Router`, `Expert`, `build_expert_factory`, `MoELayer`, `group_assignments`, `sparse_dispatch_forward`, `sparse_dispatch_backward`, `dense_dispatch_forward`, `dense_dispatch_backward`, `assignment_counts`, `load_balancing_loss`, `load_balancing_grad`, `router_entropy`, `router_confidence`, `top_k_routing`, `top1_routing`, `top2_routing`, `normalize_gates`, `gate_grad_to_raw_grad`, `soft_routing`, `route`, `expert_load`, `expert_utilization`, `load_imbalance`, `normalized_mutual_information`, `expert_specialization`, `routing_statistics`, `token_specialization_split`, `routing_visualization_data`.

### `neuralpy.training` — 31 names

`Trainer`, `History`, `Callback`, `LambdaCallback`, `ModelCheckpoint`, `CSVLogger`, `BatchProgressCallback`, `CheckpointManager`, `BestModelCheckpoint`, `save_training_checkpoint`, `load_training_checkpoint`, `EarlyStopping`, `LRScheduler`, `StepLR`, `ExponentialLR`, `CosineAnnealingLR`, `ReduceLROnPlateau`, `WarmupLR`, `Metric`, `Accuracy`, `BinaryAccuracy`, `MeanSquaredError`, `MeanAbsoluteError`, `R2Score`, `accuracy_score`, `confusion_matrix`, `precision_recall_f1`, `get_metric`, `default_metrics_for_loss`, `compute_metrics`, `evaluate_predictions`.

### `neuralpy.parallel` — 10 names

`Backend`, `SequentialBackend`, `ThreadBackend`, `MultiprocessingBackend`, `make_backend`, `default_num_workers`, `DataParallelRunner`, `InferenceParallel`, `ExpertParallelExecutor`, `shard_indices`.

### `neuralpy.backends` — 24 names

`ExecutionBackend`, `ExecutionConfig`, `NumPyBackend`, `NativeCPUBackend`, `CudaBackend`, `HybridBackend`, `AutoBackend`, `CudaSequentialExecutor`, `HybridSequentialExecutor`, `BackendError`, `BackendUnavailableError`, `DeviceUnavailableError`, `NativeExtensionError`, `UnsupportedOperationError`, `OutOfMemoryError`, `MemoryInfo`, `MemoryManager`, `BufferPool`, `VALID_DEVICES`, `available_devices`, `backend_context`, `clear_cuda_cache`, `clear_native_cache`, `cuda_available`, `cuda_extension`, `cuda_memory_info`, `cuda_status`, `current_backend`, `default_cpu_threads`, `device_capabilities`, `estimate_layer_bytes`, `get_backend`, `get_default_backend`, `host_memory_info`, `list_devices`, `memory_manager`, `native_available`, `native_status`, `normalize_device`, `plan_placement`, `resolve_backend`, `select_backend`, `use_backend`.

### `neuralpy.data` — 18 names

`Dataset`, `ArrayDataset`, `Subset`, `CSVDataset`, `load_csv`, `DataLoader`, `StandardScaler`, `MinMaxScaler`, `LabelEncoder`, `OneHotEncoder`, `Normalizer`, `compute_class_weights`, `train_test_split`, `random_horizontal_flip`, `random_translate`, `gaussian_noise`, `mixup`, `augment_batch`.

### `neuralpy.profiling` — 18 names

`TimingResult`, `time_function`, `benchmark_forward`, `benchmark_inference`, `benchmark_forward_backward`, `benchmark_training_step`, `benchmark_model`, `parameter_memory`, `buffer_memory`, `gradient_memory`, `optimizer_state_memory`, `estimate_training_memory`, `MemoryTracker`, `Profiler`, `LayerProfile`, `format_layer_profiles`, `snapshot_model_state`, `restore_model_state`.

### `neuralpy.utils` — 24 names

`get_global_rng`, `get_rng`, `set_seed`, `get_logger`, `compute_mask`, `set_parameter_mask`, `clear_parameter_mask`, `prune_parameter`, `apply_pruning`, `prune_model`, `pruning_statistics`, `quantize_tensor`, `dequantize`, `fake_quantize_parameter`, `quantize_model`, `estimate_quantized_size`, `check_array`, `check_finite`, `check_int`, `check_positive_int`, `check_probability`, `check_same_shape`, `logger`, `set_log_level`.

### Totals

| Component | Count |
| --- | ---: |
| `neuralpy.core` | 42 |
| `neuralpy.layers` | 23 |
| `neuralpy.losses` | 15 |
| `neuralpy.optimizers` | 12 |
| `neuralpy.architectures` | 26 |
| `neuralpy.moe` | 29 |
| `neuralpy.training` | 31 |
| `neuralpy.parallel` | 10 |
| `neuralpy.backends` | 24 |
| `neuralpy.data` | 18 |
| `neuralpy.profiling` | 18 |
| `neuralpy.utils` | 24 |
| `__version__` | 1 |
| **Total `neuralpy.__all__`** | **273** |

---

## 24. Companion documentation

- `README.md` — project overview, features, quick start, benchmark summary.
- `docs/architecture.md` — design, core object model, serialization, MoE/parallel internals, pruning/quantization, extension notes, legacy bug-fix table.
- `docs/api_reference.md` — concise signature reference (where it differs from this guide or the source, prefer the source/this guide).
- `docs/guides.md` — practical workflow recipes.
- `docs/benchmarks.md` — full benchmark tables and observations.
- `DEVELOPMENT_STATUS.md` — phase status, bugs fixed during development, test/benchmark/packaging verification, future work.
- `examples/` — the eight runnable scripts described in §20.
- `tests/` — pytest suite (core, layers, losses/optimizers, training, architectures, MoE, data, parallel, utils, profiling, packaging); run with `.venv/bin/python -m pytest tests -q`.
- `benchmarks/` — reproducible benchmark scripts (`run_all.py`, `bench_parallel.py`, `bench_moe.py`, `bench_pytorch_baseline.py`).

For any conflict between this guide, `README.md`, `docs/`, and the package source, the source in `neuralpy/` is authoritative; this guide was written to match it.






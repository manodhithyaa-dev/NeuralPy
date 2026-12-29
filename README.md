# NeuralPy

**A lightweight, modular neural-network framework built on NumPy alone.**

NeuralPy turns a single-file NumPy neural network
(`legacy/neural_network.py`) into a structured, installable Python package
with explicit forward/backward layers,
a full training loop, dense/CNN/autoencoder/VAE/Mixture-of-Experts
architectures, parallel execution backends, pruning, simulated quantization,
profiling and data utilities.

NumPy is the **only runtime dependency**. PyTorch and TensorFlow are not used
anywhere in the library. An optional benchmark script compares against
PyTorch and simply skips if PyTorch is not installed.

- **Version:** 1.0.1
- **Distribution:** `neuralpy-framework` (import name: `neuralpy`)
- **Python:** >= 3.9 (tested on 3.9–3.14)
- **NumPy:** >= 1.24 (tested with 1.24.0–2.6.0 across the compatibility matrix)
- **License:** MIT

> **Design honesty:** NeuralPy does not hide what it is. There is no
> automatic-differentiation engine, no mixed precision, quantization is
> *fake* (simulated), pruning is mask-based (weights are zeroed but dense
> kernels are unchanged), and MoE saves compute, not parameter storage. See
> [Known limitations](#known-limitations) before choosing it for a project.

---

## Table of contents

1. [Why NeuralPy?](#why-neuralpy)
2. [Installation](#installation)
3. [Quick start](#quick-start)
4. [Core concepts](#core-concepts)
5. [Using NeuralPy](#using-neuralpy)
   - [Building models with `Sequential`](#1-building-models-with-sequential)
   - [Built-in architectures](#2-built-in-architectures)
   - [Layers](#3-layers)
   - [Losses and optimizers](#4-losses-and-optimizers)
   - [Training: callbacks, schedules, early stopping, checkpoints](#5-training-callbacks-schedules-early-stopping-checkpoints)
   - [Data loading, preprocessing and augmentation](#6-data-loading-preprocessing-and-augmentation)
   - [Saving and loading models](#7-saving-and-loading-models)
   - [Mixture of Experts](#8-mixture-of-experts)
   - [Parallel training and inference](#9-parallel-training-and-inference)
   - [Pruning, quantization and profiling](#10-pruning-quantization-and-profiling)
   - [Custom layers and gradient checking](#11-custom-layers-and-gradient-checking)
   - [Reproducibility](#12-reproducibility)
6. [Legacy compatibility](#legacy-compatibility)
7. [Examples](#examples)
8. [Project structure](#project-structure)
9. [Testing and benchmarks](#testing-and-benchmarks)
10. [Known limitations](#known-limitations)
11. [Troubleshooting and FAQ](#troubleshooting-and-faq)
12. [Documentation and development status](#documentation-and-development-status)
13. [License](#license)

---

## Why NeuralPy?

- **Small and transparent.** Every layer implements `forward` and `backward`
  in plain NumPy; gradients are verified against numerical gradients in the
  test-suite. You can read and modify any part of the stack.
- **One dependency.** Installing the package pulls in NumPy only.
- **Complete workflow.** Data loading, preprocessing, models, training with
  validation, callbacks, schedulers, early stopping, checkpoint/resume,
  metrics, save/load, benchmarks and profiling are included.
- **Beyond MLPs.** Dense, BatchNorm/LayerNorm, convolutions, pooling,
  attention/Transformer blocks, embeddings, residual blocks, autoencoders,
  VAEs and several Mixture-of-Experts configurations.
- **Parallel execution.** Sequential, thread and process backends for
  data-parallel training, parallel inference and expert-parallel MoE.
- **Backwards compatible.** The original `legacy/neural_network.py` API and
  its saved Iris checkpoint still load, and NeuralPy reproduces the original
  logits exactly. Several bugs in the original implementation were fixed and
  are documented.

---

## Installation

### From the repository (recommended for development)

```bash
git clone https://github.com/manodhithyaa-dev/NeuralPy.git neuralpy
cd neuralpy

python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate

pip install -e ".[dev]"                # editable install + pytest
```

`pip install -e .` alone is enough if you do not need pytest. Editable installs
make changes to the source tree immediately visible to Python, and the package
can then be imported from any working directory.

### Regular install

```bash
pip install .
```

### From PyPI (after the first release)

```bash
pip install neuralpy-framework
```

The PyPI distribution name is `neuralpy-framework` because `neuralpy` on PyPI
is an unrelated project. The Python import name is always `neuralpy`:

```python
import neuralpy
```

### Optional extras

| Extra | Installs | Purpose |
| --- | --- | --- |
| `dev` | `pytest>=7.0` (`tomli>=2.0` on Python < 3.11) | Run the test-suite. |
| `build` | `build>=1.0`, `twine>=5.0`, `wheel`, `setuptools>=77` | Build and check wheels and source distributions. |

```bash
pip install ".[dev,build]"
```

### Build a wheel and source distribution

```bash
python -m build
python -m twine check dist/*
# -> dist/neuralpy_framework-1.0.1-py3-none-any.whl
# -> dist/neuralpy_framework-1.0.1.tar.gz
```

Alternative without the `build` package:

```bash
pip wheel . --no-deps -w dist
```

The wheel is pure Python (`py3-none-any`) and includes `neuralpy/py.typed`
plus the license in its metadata. Install the wheel with:

```bash
pip install dist/neuralpy_framework-1.0.1-py3-none-any.whl
```

### Verify the installation

```python
import neuralpy as nf
from neuralpy import NeuralNetwork
from neuralpy.layers import Dense, ReLU
from neuralpy.optimizers import Adam
from neuralpy.losses import CrossEntropy
from neuralpy.architectures import MLP, SparseMoE

print(nf.__version__)   # 1.0.1
```

If you use the repository's pre-existing virtual environment, replace
`python`/`pip` with `.venv/bin/python` and `.venv/bin/pip`.

> The package supports Python 3.9–3.14; the test-suite and examples are
> verified across that matrix in CI and locally via Python 3.9–3.14
> containers. See [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md) for the exact
> tested versions.

---

## Quick start

Train a small classifier end to end:

```python
import numpy as np
from neuralpy import MLP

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
    val=(X[200:], y[200:]),
    log_every=10, verbose=1, seed=0,
)

logits = model.predict(X[200:])                         # raw logits, shape (56, 2)
accuracy = (logits.argmax(axis=1) == y[200:]).mean()
print(f"test loss={model.evaluate(X[200:], y[200:]):.4f} accuracy={accuracy:.3f}")
print(model.evaluate(X[200:], y[200:], return_metrics=True))
model.summary()
```

`evaluate(..., return_metrics=True)` returns a dictionary such as:

```python
{"loss": 0.31, "data_loss": 0.31, "aux_loss": 0.0, "accuracy": 0.93}
```

`loss` includes auxiliary losses (for MoE/VAE) and regularization, `data_loss`
is the loss on predictions alone, and metrics are computed from the model's
`metrics` configuration (or the `metrics=` argument of `evaluate`).

The same public API is available from sub-packages:

```python
from neuralpy.layers import Dense, ReLU
from neuralpy.losses import CrossEntropy
from neuralpy.optimizers import Adam
from neuralpy.architectures import MLP, SparseMoE
```

---

## Core concepts

NeuralPy uses an explicit forward/backward design. There is no computation
graph or autograd; each module computes its own gradients during `backward`
and accumulates them into its `Parameter` objects.

| Concept | What it is |
| --- | --- |
| `Parameter` | A float NumPy array with `.data`, accumulating `.grad`, `requires_grad`, `decay` (whether weight decay applies), `name`, optional pruning `mask`, `zero_grad()`, `apply_mask()`, `copy()`. |
| `Module` | Base class for anything with `forward`/`backward`. Assigning a `Parameter` or `Module` attribute registers it automatically; buffers are registered with `register_buffer`. Provides traversal (`named_parameters`, `named_buffers`, `named_modules`), `state_dict`/`load_state_dict`, `train()`/`eval()`, per-module RNGs, `count_params()` and `auxiliary_loss()`. |
| `Layer(Module)` | Legacy-compatible base that also exposes `params`/`grads` dictionary views. |
| `Sequential` | A linear stack of layers. Uncompiled until you call `compile(...)` (or pass `loss=`/`optimizer=` to the constructor). |
| `NeuralNetwork` | The legacy-compatible list-of-layers model (`NeuralNetwork(layers, loss=..., optimizer=...)`). It subclasses `Sequential`; when `loss` is given without an optimizer it defaults to `Adam`, matching the original API. |
| `Model` | `Module` plus training orchestration: `compile`, `fit`, `train_step`, `predict`, `evaluate`, `summary`, `save`/`load`, `prune`, `get_config`/`from_config`. |

Key conventions:

- **Forward signature:** `forward(self, x, training=None, ...)`. Composite
  modules resolve their training flag and pass an explicit boolean to
  children. Calling a module (`layer(x)`) routes through `__call__`.
- **Modes:** modules start in **eval** mode. `fit`/`train_step` switch to
  training mode explicitly; `predict`/`evaluate` run in eval mode and restore
  the previous modes afterwards.
- **Gradients accumulate:** `backward` adds (`+=`) into `param.grad`. Call
  `model.zero_grad()` before a manual backward pass; `train_step` and `Trainer`
  do this for you.
- **Dropout and BatchNorm behave differently by mode:** dropout is inverted
  dropout in training mode and identity in eval mode; BatchNorm uses batch
  statistics during training and running statistics during evaluation.
- **Losses return `(float_loss, grad_pred)`:** `compute_loss(pred, y)` returns
  the data loss and its gradient with respect to predictions.
- **Classification losses take raw logits.** Do not put `Softmax` or `Sigmoid`
  before `CrossEntropy` / `BinaryCrossEntropy`.

---

## Using NeuralPy

### 1. Building models with `Sequential`

```python
import numpy as np
from neuralpy import (
    BatchNorm, CrossEntropy, Dense, Dropout, ReLU, Sequential, Softmax,
)

model = Sequential([
    Dense(8, 64),
    BatchNorm(64),
    ReLU(),
    Dropout(0.1),
    Dense(64, 32),
    ReLU(),
    Dense(32, 3),
])
model.compile(
    optimizer="adam",              # or Adam(lr=1e-3)
    loss=CrossEntropy(),           # or "cross_entropy"
    metrics=["accuracy"],
    l1=0.0,
    l2=1e-4,
)

history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    val=(X_val, y_val),            # or validation_split=0.1
    shuffle=True,
    log_every=10,
    seed=0,
    verbose=1,
)

metrics = model.evaluate(X_test, y_test, batch_size=64, return_metrics=True)
logits = model.predict(X_test, batch_size=64)       # raw logits
probabilities = Softmax()(logits, training=False)
predictions = logits.argmax(axis=1)
```

`compile` accepts instances, classes or string aliases:

```python
model.compile(optimizer="adamw", loss="cross_entropy", metrics=["accuracy"])
model.compile(optimizer="sgd", loss="mse", metrics=["mse", "mae", "r2"])
```

#### `Model.fit` parameters

| Parameter | Meaning |
| --- | --- |
| `X`, `y` | NumPy arrays. Self-supervised models (`Autoencoder`, `DenoisingAutoencoder`, `VariationalAutoencoder`) can be called as `fit(X)` with `y=None`; targets default to `X`. `fit` does **not** accept a `DataLoader`. |
| `epochs=100`, `batch_size=32`, `shuffle=True`, `seed=None` | Loop controls; `seed` seeds batch shuffling. |
| `val=(X_val, y_val)` | Explicit validation data. `validation_split=0.1` instead holds out a fraction of the training data. |
| `validation_freq=1` | Compute validation metrics every N epochs. |
| `log_every=10`, `verbose=1` | Logging cadence/output. `verbose=0` is quiet. |
| `callbacks=[...]` | Callback objects or classes (see [Training](#5-training-callbacks-schedules-early-stopping-checkpoints)). |
| `scheduler=...` | Learning-rate scheduler instance. |
| `early_stopping=...` | `EarlyStopping` instance. |
| `clipnorm=...`, `clipvalue=...` | Global gradient-norm or per-element gradient-value clipping. |
| `gradient_accumulation_steps=1` | Accumulate gradients over this many batches per optimizer step. |
| `restore_best_weights=True` | Restore the best validation weights at the end when validation is used, unless a callback changed/restored model weights during `on_train_end` or an `EarlyStopping` callback owns restoration (callbacks win). |
| `parallel=runner` | A `DataParallelRunner` wrapping the same model instance. |

`fit` returns a `History` object that behaves like a list of per-epoch training
losses (legacy compatibility) and also has:

- `history.history` — dictionary of per-epoch lists. Training keys include
  `loss`, `data_loss`, `reg_loss`, `lr` and `time` (plus `aux_loss` for models
  with auxiliary losses); validation adds `val_loss`, `val_data_loss`,
  `val_aux_loss` and metric keys such as `val_accuracy`. Every list has the
  same length as `history.epoch`; epochs where validation did not run (when
  `validation_freq > 1`) are padded with `NaN`.
- `history.epoch` — epoch indices.
- `history.best`, `history.best_epoch`, `history.stopped_epoch`.

Callbacks that monitor a validation key (`EarlyStopping`, `ModelCheckpoint`,
`BestModelCheckpoint`) ignore epochs with non-finite values, so they will not
advance or fail on epochs skipped by `validation_freq` and wait until the
first validation result before acting.

Training-set accuracy/metrics are not computed per epoch; use `evaluate` on
the training data if you need them.

#### Manual training loop with `DataLoader`

```python
from neuralpy.data import ArrayDataset, DataLoader

loader = DataLoader(ArrayDataset(X_train, y_train), batch_size=32, shuffle=True, seed=0)
for epoch in range(10):
    epoch_loss = 0.0
    batches = 0
    for xb, yb in loader:
        epoch_loss += model.train_step(xb, yb)   # zero_grad -> forward -> backward -> optimizer step
        batches += 1
    print(epoch, epoch_loss / batches)
```

### 2. Built-in architectures

All architectures live in `neuralpy.architectures` (also re-exported from
the top level). They accept `loss`, `optimizer`, `lr`, `l1`, `l2`, `metrics`,
`seed` and `name`; most compile themselves with a sensible default loss.
`model.get_config()` returns a JSON-serialisable description and
`type(model).from_config(config)` rebuilds the architecture.

#### Fully connected (MLP) family

| Class | Description |
| --- | --- |
| `MLP(input_dim, output_dim=None, hidden_dims=(128,), activation="relu", output_activation=None, dropout=0.0, norm=None, init="he", ...)` | General multilayer perceptron. `norm` can be `None`, `"batch"` or `"layer"`. |
| `DeepMLP` | Deeper default stack built on `MLP`. |
| `WideMLP` | Wider default stack built on `MLP`. |
| `ResidualMLP` | MLP with residual blocks (`ResidualMLPBlock`). |
| `FullyConnectedClassifier` | Classifier with softmax-free logits output (use with cross-entropy). |
| `FullyConnectedRegressor` | Regressor with linear output. |

```python
from neuralpy import MLP

model = MLP(
    input_dim=4, output_dim=3, hidden_dims=(64, 32),
    activation="relu", dropout=0.1, norm="batchnorm",
    loss="cross_entropy", optimizer="adam", lr=1e-3,
    l2=1e-4, metrics=["accuracy"], seed=0,
)
model.fit(X_train, y_train, epochs=30, batch_size=32, val=(X_val, y_val), verbose=1)
```

#### CNN and ResNet family

Inputs are **channels-last** `(N, H, W, C)`. `Conv2D` weights have shape
`(kh, kw, in_channels // groups, out_channels)`.

| Class | Description |
| --- | --- |
| `BasicCNN` | Small convolutional stack + dense head. Defaults to MSE loss; pass `loss="cross_entropy"` for labels. |
| `DeepCNN` | Deeper convolutional stack. Defaults to MSE loss. |
| `ResNetCNN` | CNN with residual convolutional blocks. Defaults to MSE loss. |
| `CNNClassifier` | Channels-last image classifier; defaults to cross-entropy. |
| `ResidualConvBlock` | Reusable residual conv block with `Conv2D`/`BatchNorm`/skip connection. |

```python
from neuralpy import CNNClassifier

model = CNNClassifier(
    input_shape=(8, 8, 1),       # (H, W, C)
    num_classes=2,
    conv_channels=(8, 16),
    kernel_size=3,
    pool_size=2,
    hidden_dims=(16,),
    activation="relu",
    dropout=0.0,
    use_batchnorm=False,
    loss="cross_entropy", optimizer="adam", lr=0.01, seed=0,
)
model.fit(X_train, y_train, epochs=8, batch_size=16, val=(X_test, y_test), seed=0)
```

#### Autoencoders and VAEs

| Class | Description |
| --- | --- |
| `Autoencoder(input_dim, encoder_dims=(128, 64), latent_dim=16, decoder_dims=None, ...)` | Symmetric encoder/decoder trained self-supervised (call `fit(X)`); `encode(X)`, `decode(Z)`, `reconstruct(X)`. |
| `DenoisingAutoencoder(..., noise_type="gaussian", noise_std=0.1, mask_prob=0.2)` | Adds noise/masking to inputs during training and reconstructs the clean input. |
| `VariationalAutoencoder(..., beta=1.0)` | Reparameterised VAE with KL term scaled by `beta`. Methods: `encode_distribution(X)` → `(mu, logvar)`, `reparameterize(mu, logvar)`, `sample(n)`, `encode`, `decode`; `last_losses` records reconstruction/KL components. |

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

#### Mixture-of-Experts architectures

| Class | Routing | Dispatch |
| --- | --- | --- |
| `SparseMoE(..., top_k=2)` | Top-k | Sparse (inactive experts are not computed) |
| `Top1MoE` / `Top2MoE` | Top-1 / Top-2 | Sparse |
| `DenseMoE` | Soft (all experts) | Dense, zero routing auxiliary loss |
| `ResidualMoE` | Top-k expert branch added to a linear shortcut | Sparse |
| `HierarchicalMoE` | Two-level routing | Sparse |
| `CNNMoE` | MoE applied after convolutional features | Sparse |

See [Mixture of Experts](#8-mixture-of-experts) for details.

#### Architecture registry

```python
from neuralpy.architectures import create_architecture, list_architectures

print(list_architectures())        # includes "mlp", "basic_cnn", "resnet_cnn",
                                   # "autoencoder", "variational_autoencoder",
                                   # "sparse_moe", "dense_moe", "cnn_moe", ...
model = create_architecture("mlp", 4, 2, hidden_dims=(32, 16), seed=0)
```

### 3. Layers

All layers live in `neuralpy.layers` and are re-exported at the top level.

| Layer | Constructor | Notes |
| --- | --- | --- |
| `Dense` | `Dense(n_in, n_out, init="he", bias=True, rng=None, seed=None, gain=1.0, init_scale=None, init_value=None)` | `y = x @ W + b`, `W` shape `(n_in, n_out)`. |
| `ReLU` | `ReLU()` | |
| `LeakyReLU` | `LeakyReLU(alpha=0.01)` | |
| `Sigmoid`, `Tanh`, `Identity` | no required arguments | |
| `Softmax` | `Softmax(axis=-1)` | Numerically stable; normally use only for probabilities/output, not before cross-entropy. |
| `GELU` | `GELU()` | Tanh approximation. |
| `Dropout` | `Dropout(p=0.5, rng=None, seed=None)` | Inverted dropout; `p` in `[0, 1)`; identity in eval mode. |
| `BatchNorm` | `BatchNorm(num_features, momentum=0.9, eps=1e-5, affine=True, track_running_stats=True)` | Last axis is features; uses biased batch variance during training, running stats in eval. |
| `LayerNorm` | `LayerNorm(normalized_shape, eps=1e-5, elementwise_affine=True)` | Normalises over the last `normalized_shape` axes. |
| `Flatten` | `Flatten(start_dim=1)` | Flattens everything from `start_dim` (keeps batch axis 0 by default). |
| `Conv2D` | `Conv2D(in_channels, out_channels, kernel_size=3, stride=1, padding=0, dilation=1, groups=1, use_bias=True, init="he", rng=None, seed=None)` | Channels-last `(N, H, W, C)`; supports stride/padding/dilation/groups. |
| `MaxPool2D`, `AvgPool2D` | `(pool_size=2, stride=None, padding=0)` | Channels-last. |
| `GlobalAveragePooling2D` | no arguments | Pools spatial axes to `(N, C)`. |
| `Embedding` | `Embedding(num_embeddings, embedding_dim, init="normal", init_scale=0.01, rng=None, seed=None)` | Integer indices → dense vectors; `decay=False` by default. |
| `MultiHeadAttention` | `MultiHeadAttention(embed_dim, num_heads, dropout=0.0, bias=True, causal=False, rng=None, seed=None)` | Self-attention over `(N, T, E)`; `causal=True` applies a causal mask. |
| `TransformerBlock` | `TransformerBlock(embed_dim, num_heads, mlp_dim=None, dropout=0.0, activation="gelu", causal=False, rng=None, seed=None)` | Pre-norm Transformer block with attention + MLP. |
| `Residual` | `Residual(block, shortcut=None)` | Wraps any module with a skip connection. |
| `ResidualMLPBlock` | `ResidualMLPBlock(dim, hidden_dim=None, activation="relu", dropout=0.0, norm="layernorm", init="he", rng=None, seed=None)` | Pre-norm MLP residual block. |

Helpers: `get_activation(name)` (`"relu"`, `"leaky_relu"`, `"sigmoid"`,
`"tanh"`, `"softmax"`, `"gelu"`, `"linear"`/`"identity"`/`"none"`, or an
already-constructed activation layer; `None` gives no activation) and
`resolve_norm(norm, num_features)` (`None`, `"batch"`/`"batchnorm"`,
`"layer"`/`"layernorm"`).

Weight initialisers live in `neuralpy.core.initialization` and accept
`"he"`/`"kaiming"`, `"xavier"`/`"glorot"`, `"lecun"`, `"orthogonal"`,
`"zeros"`, `"ones"`, `"constant"`, `"normal"` and `"uniform"`.

### 4. Losses and optimizers

#### Losses (`neuralpy.losses`)

Every loss is callable as `loss(pred, target) -> (float_loss, grad_pred)`.

| Loss | Constructor | Notes |
| --- | --- | --- |
| `MSE` | `MSE()` | Mean squared error; aligns `(N,)` with `(N, 1)`. |
| `MAE` | `MAE()` | Mean absolute error. |
| `Huber` | `Huber(delta=1.0)` | Smooth L1-style loss. |
| `CrossEntropy` | `CrossEntropy(label_smoothing=0.0, class_weights=None, ignore_index=None)` | Raw logits; integer labels or `(N, C)` soft targets (rows sum to 1); label smoothing, class weights, ignored index. |
| `BinaryCrossEntropy` | `BinaryCrossEntropy()` | Raw logits; targets in `[0, 1]`; aligns `(N, 1)` predictions with `(N,)` targets. |
| `L1Regularizer`, `L2Regularizer`, `WeightDecay` | `(strength=0.01, decay_only=True)` | Regularization objects; helpers `l1_penalty(parameters, strength=1.0)`, `l2_penalty(parameters, strength=1.0)`. |

Loss registry:

```python
from neuralpy.losses import get_loss, register_loss, resolve_loss

loss = get_loss("cross_entropy")
# register_loss("my_loss", MyLoss)
```

Built-in aliases include `"mse"`, `"mae"`, `"huber"`, `"cross_entropy"`,
`"binary_cross_entropy"` and `"bce"`.

#### Optimizers (`neuralpy.optimizers`)

| Optimizer | Constructor | Notes |
| --- | --- | --- |
| `SGD` | `SGD(lr=0.1, momentum=0.0, weight_decay=0.0, dampening=0.0, nesterov=False)` | Coupled L2 weight decay on `decay=True` parameters. |
| `RMSProp` | `RMSProp(lr=0.01, alpha=0.99, eps=1e-8, weight_decay=0.0, momentum=0.0, centered=False)` | |
| `Adam` | `Adam(lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, amsgrad=False)` | L2 weight decay through gradients. |
| `AdamW` | `AdamW(lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, amsgrad=False)` | Decoupled weight decay. |

- Optimizer state is keyed by parameter name and saved in checkpoints.
- `Parameter.decay` controls whether weight decay applies (weights default to
  `True`; biases, norm scales and embeddings are configured appropriately).
- Clipping helpers: `clip_grad_norm_`, `clip_grad_value_`, `compute_grad_norm`.
  `fit`/`Trainer` expose them as `clipnorm`/`clipvalue`.
- String aliases: `"sgd"`, `"rmsprop"`/`"rms_prop"`, `"adam"`, `"adamw"`.
- **Migration note:** the legacy `Adam(weight_decay=...)` applied decoupled
  decay only to parameters named `"W"`. NeuralPy `Adam` applies L2 decay to
  all `decay=True` parameters; use `AdamW` when you want decoupled decay.

### 5. Training: callbacks, schedules, early stopping, checkpoints

Everything in this section lives in `neuralpy.training` (and most names are
re-exported at the top level).

#### Callbacks

| Callback | Purpose |
| --- | --- |
| `LambdaCallback(on_train_begin=..., on_epoch_begin=..., on_batch_end=..., on_epoch_end=..., on_train_end=...)` | Create callbacks from plain functions. |
| `CSVLogger(filename, separator=",", append=False)` | Write one row per epoch with the history keys as columns. |
| `ModelCheckpoint(filepath, monitor="val_loss", mode="auto", save_best_only=True, min_delta=0.0, verbose=0)` | Save the model when the monitored metric improves. `filepath` may contain `{epoch}` and `{<monitor>}` placeholders. The parent directory must already exist. |
| `BatchProgressCallback` | Batch-level progress reporting. |
| `CheckpointManager(directory, every=1, max_to_keep=3, prefix="checkpoint")` | Periodically save resumable training checkpoints and prune old ones. |
| `BestModelCheckpoint` | Save the best model to a fixed path. |
| `EarlyStopping` | Stop when a monitored metric stops improving (see below). |

Custom callbacks subclass `Callback` and override any of the hooks
`on_train_begin`, `on_epoch_begin`, `on_batch_end(trainer, logs)`,
`on_epoch_end`, `on_train_end`.

#### Learning-rate schedulers

| Scheduler | Constructor |
| --- | --- |
| `StepLR` | `StepLR(optimizer, step_size, gamma=0.1)` |
| `ExponentialLR` | `ExponentialLR(optimizer, gamma, ...)` |
| `CosineAnnealingLR` | `CosineAnnealingLR(optimizer, T_max, eta_min=0.0)` |
| `ReduceLROnPlateau` | `ReduceLROnPlateau(optimizer, factor=0.1, patience=10, ..., mode="min")` — requires validation data. |
| `WarmupLR` | `WarmupLR(optimizer, warmup_epochs, start_factor=0.0, after=None)` |

Schedulers are stepped once per epoch after validation metrics are recorded.

#### Early stopping and checkpoint/resume

```python
import os
from neuralpy import CSVLogger, EarlyStopping, ModelCheckpoint, StepLR

os.makedirs("checkpoints", exist_ok=True)
callbacks = [
    CSVLogger("history.csv"),
    ModelCheckpoint("checkpoints/best-{epoch:03d}.npz",
                    monitor="val_loss", save_best_only=True),
]
history = model.fit(
    X_train, y_train,
    epochs=100, batch_size=32, val=(X_val, y_val),
    callbacks=callbacks,
    scheduler=StepLR(model.optimizer, step_size=10, gamma=0.5),
    early_stopping=EarlyStopping(monitor="val_loss", patience=8,
                                 restore_best_weights=True),
    seed=0, verbose=1,
)
```

End-of-training restoration precedence: `on_train_end` callbacks run in
registration order. If a callback changes model parameters or buffers during
`on_train_end` (for example restoring a snapshot or mutating weights), the
state left by the callbacks wins and the Trainer skips its own
`restore_best_weights` restore; with multiple callbacks the last writer wins.
An `EarlyStopping` callback with `restore_best_weights=True` and captured best
weights also owns restoration (preserving its `min_delta`-aware best). Without
validation or a captured best state the Trainer does not restore, and if an
`on_train_end` callback raises the exception propagates without a Trainer
restore. Set `restore_best_weights=False` to opt out explicitly. See
[docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md).

For explicit resume control, use `Trainer` directly. `save_training_checkpoint`
/ `load_training_checkpoint` (and `Trainer.save_checkpoint` /
`Trainer.load_checkpoint`) store model, optimizer, scheduler, callbacks,
history, epoch and RNG state:

```python
from neuralpy import Trainer

trainer = Trainer(
    model, epochs=50, batch_size=32,
    validation_data=(X_val, y_val),
    checkpoint_dir="checkpoints", checkpoint_every=5,
    verbose=1, seed=0,
)
history = trainer.train(X_train, y_train)
# Later, resume from a saved checkpoint:
resumed = Trainer(
    model, epochs=50, batch_size=32,
    validation_data=(X_val, y_val),
    checkpoint_dir="checkpoints",
    resume_from="checkpoints/checkpoint-0050.npz",
)
resumed.train(X_train, y_train)
```

`CheckpointManager` creates `checkpoint-<epoch:04d>.npz` files inside
`checkpoint_dir` and keeps at most `max_to_keep` of them.

#### Gradient accumulation and clipping

```python
history = model.fit(
    X_train, y_train,
    epochs=20, batch_size=16,
    gradient_accumulation_steps=4,   # effective batch size = 16 * 4 = 64
    clipnorm=1.0,                    # or clipvalue=0.5
    seed=0,
)
```

#### Metrics

`Model.fit` records validation metrics and `Model.evaluate(...,
return_metrics=True)` returns them. Metric classes live in
`neuralpy.training.metrics`: `Accuracy`, `BinaryAccuracy`,
`MeanSquaredError`, `MeanAbsoluteError`, `R2Score` and the base `Metric`.
String names such as `"accuracy"`, `"binary_accuracy"` (binary cross-entropy
models), `"mse"`, `"mae"` and `"r2"` can be passed in `metrics=[...]`.

```python
from neuralpy import confusion_matrix, precision_recall_f1

pred_labels = model.predict(X_test).argmax(axis=1)
cm = confusion_matrix(y_test, pred_labels, num_classes=3)
precision, recall, f1 = precision_recall_f1(y_test, pred_labels, average="macro")
```

### 6. Data loading, preprocessing and augmentation

`neuralpy.data` provides:

| Component | Summary |
| --- | --- |
| `ArrayDataset(X, y=None)` | In-memory dataset; `.split(test_size=0.2, val_size=None, shuffle=True, stratify=None, seed=None)` returns `(train, test)` or `(train, val, test)` as new `ArrayDataset`s. |
| `Subset(dataset, indices)` | Index subset of any dataset. |
| `Dataset` | Base class implementing `__len__` and `__getitem__`. |
| `CSVDataset(path, target_column=-1, feature_columns=None, delimiter=",", has_header=True, categorical_target=None)` | CSV-backed dataset. |
| `load_csv(path, target_column=-1, ...)` | Returns `(X, y, feature_names, target_classes)`. Handles numeric and categorical targets, custom delimiters/headers, and rejects malformed files clearly. |
| `DataLoader(dataset, batch_size=32, shuffle=False, drop_last=False, seed=None, collate_fn=None)` | Iterable of batches. Works with datasets, `(X, y)` tuples and plain arrays; shuffling uses a seeded per-loader RNG. Batch shape is `(x_batch, y_batch)` for labelled data or just `x_batch` otherwise. |
| `train_test_split(*arrays, test_size=0.2, val_size=None, shuffle=True, stratify=None, seed=None)` | Splits NumPy arrays into train / (validation) / test subsets with optional stratification. |
| `StandardScaler`, `MinMaxScaler`, `Normalizer` | Feature scaling with `fit`, `transform`, `fit_transform`, `inverse_transform` and stored statistics. |
| `LabelEncoder`, `OneHotEncoder` | Label encoding/one-hot encoding with `fit`/`transform`/`inverse_transform`. |
| `compute_class_weights(y, num_classes=None, normalize=True)` | Inverse-frequency class weights for imbalanced data. |
| Augmentations | `random_horizontal_flip`, `random_translate`, `gaussian_noise`, `mixup`, `augment_batch` for channels-last image batches. |

```python
import numpy as np
from neuralpy.data import (
    ArrayDataset, DataLoader, StandardScaler, train_test_split, augment_batch,
)

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 6))
y = rng.integers(0, 3, size=200)

# Stratified train/test split of raw arrays:
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, seed=0)

# Fit the scaler on training data only, then transform every split:
scaler = StandardScaler().fit(X_tr)
X_train_s = scaler.transform(X_tr)
X_test_s = scaler.transform(X_te)

dataset = ArrayDataset(X_train_s, y_tr)
loader = DataLoader(dataset, batch_size=32, shuffle=True, seed=0)
for xb, yb in loader:
    ...  # e.g. loss = compiled_model.train_step(xb, yb)

# Image augmentations for NHWC batches:
images = rng.normal(size=(16, 8, 8, 3))
labels = rng.integers(0, 2, size=16)
X_aug, y_aug = augment_batch(
    images, labels, horizontal_flip=0.5, max_shift=2, noise_std=0.02, rng=rng,
)
```

CSV example:

```python
from neuralpy.data import CSVDataset, DataLoader, load_csv

X, y, feature_names, target_classes = load_csv("data.csv", target_column=-1)
dataset = CSVDataset("data.csv", target_column=-1, categorical_target=True)

# Or a tuple/array source directly:
loader = DataLoader((X, y), batch_size=32, shuffle=True, seed=0)
```

Remember: `Model.fit` takes arrays directly; use `DataLoader` in a manual loop
with `model.train_step(xb, yb)` when you need custom batching, weighted
samplers or augmentation pipelines.

### 7. Saving and loading models

NeuralPy uses `.npz` archives (no pickle):

| Key | Content |
| --- | --- |
| `__meta__` | JSON metadata: format version, model class/config, compile settings, optimizer config. |
| `state/<name>` | Parameter and buffer arrays (dotted module path, e.g. `layers.0.W`). |
| `mask/<name>` | Boolean pruning masks (authoritative on load). |
| `opt/<name>/<field>` | Optimizer state (moments, step counters). |

```python
import numpy as np
from neuralpy import load_model, load_model_weights, save_model

model.save("model.npz")                    # metadata + weights + masks + optimizer state
restored = load_model("model.npz")         # reconstructs class/config and loads weights
assert np.allclose(restored.predict(X_test), model.predict(X_test))

model.export("weights_only.npz")           # alias of save(..., include_optimizer=False)
rebuilt = type(model).from_config(model.get_config())
load_model_weights(rebuilt, "model.npz")   # load into an existing instance
rebuilt.load("model.npz", load_optimizer=False)
```

- `save_model(model, path, include_optimizer=True)` is the functional form and
  returns the written path. A missing extension gets `.npz`; other extensions
  are rejected.
- `load_model(path)` requires `__meta__` metadata.
- `load_model_weights(model, path)` / `model.load(path)` also accept legacy
  archives (see [Legacy compatibility](#legacy-compatibility)).
- Pruning masks are stored in `mask/<name>` and survive save/load and further
  optimizer steps.
- `model.state_dict()` / `model.load_state_dict(state, strict=True)` give
  in-memory, name-keyed views of parameter/buffer arrays (strict by default);
  use `{k: v.copy() for k, v in state_dict().items()}` for an independent
  snapshot.
- `model.summary()` returns (and prints) a layer/parameter table.

### 8. Mixture of Experts

The MoE engine in `neuralpy.moe` separates routing, dispatch, balancing and
metrics. High-level models (`SparseMoE`, `Top1MoE`, `Top2MoE`, `DenseMoE`,
`ResidualMoE`, `HierarchicalMoE`, `CNNMoE`) build on it.

#### Training a `SparseMoE`

```python
from neuralpy import SparseMoE

model = SparseMoE(
    input_dim=8, output_dim=4, num_experts=4,
    hidden_dims=(32,), top_k=2, model_dim=16,
    aux_loss_weight=0.01,
    loss="cross_entropy", optimizer="adam", lr=0.01,
    metrics=["accuracy"], seed=0,
)
history = model.fit(
    X_train, y_train, epochs=15, batch_size=32,
    val=(X_test, y_test), log_every=5, seed=1, verbose=1,
)

metrics = model.evaluate(X_test, y_test, return_metrics=True)  # includes aux_loss
_ = model.predict(X_test)                # runs a forward pass and records routing
stats = model.routing_stats()
print(stats["expert_counts"])            # tokens per expert
print(stats["imbalance"], stats["entropy"], stats["confidence"])

viz = model.moe.visualization_data(num_bins=5)
print(viz["top1_expert"][:12])

spec = model.moe.specialization(y_test)
print(spec["nmi"], spec["expert_dominance"])   # routing/class specialisation metrics
```

`SparseMoE` uses top-k routing with sparse dispatch: only the selected experts
are evaluated for each token. Routing decisions are cached per forward pass
for the backward pass. `DenseMoE` uses soft routing over all experts and has a
zero routing auxiliary loss by design. Routing statistics are available via
`routing_stats()`, `specialization(labels)` and `visualization_data(num_bins)`
after at least one forward pass (they raise `RuntimeError` before).

#### Using `MoELayer` directly

```python
import numpy as np
from neuralpy.moe import MoELayer

layer = MoELayer(
    input_dim=8, output_dim=8, num_experts=4,
    hidden_dims=(16,), top_k=2, strategy="topk", dispatch="sparse",
    aux_loss_weight=0.01, seed=0,
)
x = np.random.default_rng(0).normal(size=(32, 8))
out = layer(x, training=False)
loss = layer.auxiliary_loss()
stats = layer.routing_stats()
```

- Inputs may be 2-D `(tokens, features)` or 3-D `(batch, tokens, features)`.
- Strategies: `"topk"` (top-`top_k` experts, sparse or dense dispatch) and
  `"soft"` (dense path, gates = all router probabilities, zero aux loss).
  `normalize_gates` defaults to `True` for `top_k > 1` and `False` for
  top-1.
- Default experts are `Expert` modules (Dense → activation → Dropout → Dense);
  supply `expert_factory=` or a custom `MoELayer` expert list for other expert
  shapes.
- Low-level building blocks in `neuralpy.moe`: `Router`, `Expert`,
  `top_k_routing`, `top1_routing`, `top2_routing`, `soft_routing`,
  `normalize_gates`, `route`, `group_assignments`, `sparse_dispatch_forward`/
  `sparse_dispatch_backward`, `dense_dispatch_forward`/`dense_dispatch_backward`,
  `load_balancing_loss`, `load_balancing_grad`, `router_entropy`,
  `router_confidence`, `expert_load`, `expert_utilization`, `load_imbalance`,
  `normalized_mutual_information`, `expert_specialization`,
  `token_specialization_split`, `routing_statistics`,
  `routing_visualization_data`.
- **Sparse dispatch saves compute, not memory.** All expert parameters are
  always stored; inactive experts are simply not executed for a given token.
  Sparse and dense dispatch with identical routing produce identical outputs.

#### Expert-parallel MoE

Pass an `ExpertParallelExecutor` to `MoELayer`/`SparseMoE` to execute experts
across a backend. Only tokens assigned to each expert are sent:

```python
from neuralpy import SparseMoE
from neuralpy.parallel import ExpertParallelExecutor

with ExpertParallelExecutor(num_workers=2, backend="thread") as executor:
    model = SparseMoE(
        8, 4, num_experts=4, top_k=2, hidden_dims=(32,),
        expert_parallel=executor,
        loss="cross_entropy", optimizer="adam", lr=0.01, seed=0,
    )
    model.fit(X_train, y_train, epochs=5, batch_size=32, verbose=0, seed=0)
```

### 9. Parallel training and inference

`neuralpy.parallel` provides three execution backends and three parallel
facades. All backends preserve item order and support context-manager use;
using a closed pool raises `RuntimeError`.

| Backend | Constructor / alias | Behaviour |
| --- | --- | --- |
| Sequential | `SequentialBackend(num_workers)` / `"sequential"` | Runs inline; `num_workers` is informational. |
| Thread | `ThreadBackend(num_workers)` / `"thread"` | Persistent thread pool; effective for NumPy kernels that release the GIL. |
| Process | `MultiprocessingBackend(num_workers)` / `"process"` / `"multiprocessing"` | Spawn-context process pool; module-level worker functions are spawn-safe. |

`make_backend("thread", num_workers=2)` constructs a backend;
`default_num_workers(None)` resolves a sensible worker count.

#### Data-parallel training

`DataParallelRunner(model, num_workers=None, backend="thread")` splits each
batch into shards, runs forward/backward on replicas, and accumulates scaled
gradients into the master model:

```python
from neuralpy import MLP
from neuralpy.parallel import DataParallelRunner

model = MLP(16, 3, hidden_dims=(48, 24), loss="mse", optimizer="adam", lr=0.005, seed=0)

runner = DataParallelRunner(model, num_workers=2, backend="thread")
try:
    history = runner.fit(
        X_train, y_train, epochs=10, batch_size=64,
        validation_data=(X_val, y_val), seed=0, verbose=1,
    )
finally:
    runner.close()

# Or let Model.fit drive a fresh runner that wraps the same model instance:
with DataParallelRunner(model, num_workers=2, backend="thread") as runner:
    history = model.fit(
        X_train, y_train, epochs=10, batch_size=64,
        validation_data=(X_val, y_val), parallel=runner,
        seed=0, verbose=1,
    )
```

Lower-level methods: `runner.compute_gradients(x, y=None)`,
`runner.train_step(x, y=None, clip_norm=None, clip_value=None)` and
`runner.accumulate_gradients(x, y=None, scale=1.0)`. The last method preserves
pre-existing master gradients so accumulating multiple micro-batches matches
single-process accumulation.

**Parity caveats.** Data-parallel training is exact for deterministic
per-sample losses (tests and benchmarks verify MSE and cross-entropy MLPs,
with and without L1/L2, against sequential training). BatchNorm running-stat
updates, dropout/VAE randomness and MoE auxiliary losses on replica models are
not synchronised back to the master, so models relying on them can differ from
single-process training. Thread replicas must be `copy.deepcopy`-able; process
replicas must be picklable. Process pools add startup and per-batch
serialization cost.

#### Parallel inference

`InferenceParallel(model, num_workers=None, backend="thread")` shards
`predict`/`__call__` calls in eval mode, preserves sample order, and syncs the
master weights to workers before every call:

```python
from neuralpy.parallel import InferenceParallel

with InferenceParallel(model, num_workers=2, backend="thread") as parallel:
    predictions = parallel.predict(X_test, batch_size=128)
```

Outputs are bit-identical to plain `model.predict` in the tests and benchmarks.

#### When should you use which backend?

Measured on this repository's benchmark machine (see
[docs/benchmarks.md](docs/benchmarks.md) for full tables):

- **Threads** have negligible startup cost and helped data-parallel training
  (2 threads: 72.0k samples/s vs 56.9k sequential) and expert-parallel MoE
  (2.87 ms vs 3.49 ms). For small inference models they added overhead.
- **Processes** cost ~0.2–0.3 s to start and serialise models/batches/results
  on every call; they were slower than sequential for the small models
  benchmarked. They only pay off for heavier per-item computation.
- **Single-process batching** is the simplest and often fastest lever for
  inference: going from batch 1 to batch 128 improved throughput from 30.3k to
  268k samples/s.

### 10. Pruning, quantization and profiling

#### Magnitude pruning

```python
from neuralpy import MLP
from neuralpy.utils import pruning_statistics, clear_parameter_mask

model = MLP(12, 2, hidden_dims=(64, 32), loss="mse", optimizer="adam", seed=0)
model.fit(X_train, y_train, epochs=12, batch_size=32, verbose=0)

stats = model.prune(0.5)               # magnitude pruning of decay=True weights
print(stats["mask_sparsity"])          # masked fraction among masked tensors
print(stats["parameter_sparsity"])     # zero fraction over all parameters
print(stats["pruned_parameters"])

model.prune(0.25, dim=-1)              # structured: remove 25% of slices along last axis
model.prune(0.2, include_bias=True)    # also allow biases (excluded by default)

print(pruning_statistics(model))
```

- `compute_mask(values, amount, dim=None, method="magnitude")` builds a boolean
  mask; `dim=None` is unstructured (per-element), an integer `dim` removes
  whole slices along that axis scored by L2 norm. `amount` is in `[0, 1)`;
  the count is `round(amount * count)`.
- `set_parameter_mask(param, mask, accumulate=True)` intersects with existing
  masks (or replaces with `accumulate=False`), zeros masked weights and stores
  the mask. `clear_parameter_mask(param)` removes a mask without restoring
  zeroed values.
- `apply_pruning` / `prune_model` / `model.prune` return statistics; masks are
  re-applied after every optimizer step and preserved by save/load.
- **No storage or speed benefit:** masked entries are kept as zeros inside
  dense arrays; kernels and matrix shapes are unchanged.

#### Fake quantization (evaluation only)

```python
from neuralpy.utils import (
    dequantize, estimate_quantized_size, fake_quantize_parameter,
    quantize_model, quantize_tensor,
)

# Analytical packed-size estimate without modifying the model:
est = estimate_quantized_size(model, bits=8, per_channel=True, symmetric=False)
print(est["estimated_total_bytes"], est["estimated_compression_ratio"])

# Simulated quantization: quantize then dequantize weights in place (float dtype kept):
report = quantize_model(model, bits=8, per_channel=True, symmetric=False)
print(report["quantized_parameters"], report["max_abs_error"],
      report["rmse"], report["estimated_compression_ratio"])

# Real integer codes for one tensor:
values = model.layers[0].W.data
dequantized, meta = quantize_tensor(values, bits=8, axis=0, symmetric=True)
restored = dequantize(meta["q"], meta["scale"], meta["zero_point"])
```

- `quantize_tensor(values, bits=8, axis=None, symmetric=False)` supports 2–16
  bits, per-tensor (`axis=None`) and per-channel (`axis=int`) modes, symmetric
  and asymmetric ranges. It returns `(dequantized_values, meta)` where `meta`
  contains `q`, `scale`, `zero_point`, `bits`, `axis`, `symmetric`, `qmin`,
  `qmax` and error statistics (`max_abs_error`, `mean_abs_error`, `rmse`).
- `quantize_model` fake-quantizes trainable weight tensors (ndim ≥ 2 by default,
  or all trainable parameters with `include_bias=True`) and stores a summary
  on the model. Per-channel mode quantizes along the last axis.
- **Quantization is fake (simulated) and evaluation-only.** Weights remain
  float arrays, compute uses ordinary float kernels, and there is no integer
  storage, speedup or memory reduction. `estimate_quantized_size` is an
  analytical estimate, not the size of the saved `.npz` archive.

#### Profiling and memory

```python
from neuralpy.profiling import (
    MemoryTracker, Profiler, benchmark_model, estimate_training_memory,
    format_layer_profiles, parameter_memory,
)

bench = benchmark_model(model, X_test, y_test, repeats=5, warmup=1, batch_size=64)
print(bench["forward"]["mean_ms"], bench["forward_backward"]["mean_ms"],
      bench["training_step"]["mean_ms"])

report = Profiler(model).report(
    X_test, y_test, repeats=3, warmup=1, batch_size=64, include_layers=True,
)
print(report["params"], parameter_memory(model)["total_bytes"],
      estimate_training_memory(model)["total_bytes"])

if hasattr(model, "layers"):
    profiles = Profiler(model).profile_layers(X_test[:32], repeats=3, warmup=1)
    print(format_layer_profiles(profiles))

with MemoryTracker() as tracker:
    _ = model.predict(X_test)
print(tracker.delta_peak_bytes, tracker.delta_mb)
```

- Timing helpers: `time_function(fn, repeats=5, warmup=1, name=..., samples=None)`
  returns a `TimingResult`; `benchmark_forward`, `benchmark_inference`,
  `benchmark_forward_backward`, `benchmark_training_step`, `benchmark_model`
  snapshot and restore model parameters, buffers and optimizer state around
  measurements (RNG state is not restored).
- Memory helpers: `parameter_memory`, `buffer_memory`, `gradient_memory`,
  `optimizer_state_memory`, `estimate_training_memory` and `MemoryTracker`
  (a `tracemalloc`-based context manager). `estimate_training_memory` reads
  the optimizer's `state_slots` count (plain SGD = 0, momentum SGD = 1,
  Adam/AdamW/RMSProp = 2 by default); pass `optimizer_slots=` to override.
- Per-layer profiling requires a top-level `layers` `ModuleList`
  (`Sequential`, `MLP`, CNN classifiers). Other models return an error entry
  in `Profiler.report(..., include_layers=True)` instead of failing.

### 11. Custom layers and gradient checking

Subclass `Module`, assign `Parameter`/`Module` attributes so they register
automatically, implement `forward` and `backward`, and verify your backward
pass numerically:

```python
import numpy as np
from neuralpy import Module, Parameter, Sequential, Dense, ReLU, grad_check_layer, grad_check_model
from neuralpy.utils.random import get_rng

class Scale(Module):
    """Element-wise learnable scale."""

    def __init__(self, features, seed=0):
        super().__init__()
        rng = get_rng(seed)
        self.gamma = Parameter(rng.normal(loc=1.0, scale=0.01, size=features), name="gamma")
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

x = np.random.default_rng(0).normal(size=(4, 3))

report = grad_check_layer(Scale(3), x)
assert report["passed"], report

model = Sequential([
    Dense(3, 8, seed=0), ReLU(), Scale(8, seed=1), Dense(8, 1, seed=2),
])
model.compile(optimizer="adam", loss="mse", l2=1e-3)
report = grad_check_model(model, x, np.ones((4, 1)))
assert report["passed"], report
```

`grad_check_layer` and `grad_check_model` use central finite differences and
return a report dictionary (`passed`, `max_abs_error`, `max_rel_error`,
`num_checked`, `non_smooth`, `failures`); `format_grad_check(report)` renders a
readable summary. Non-smooth points such as ReLU kinks are detected from the
disagreement between forward and backward difference estimates and are counted
in `non_smooth` instead of being reported as gradient failures. They restore
RNG/buffer state and clear gradients on exit. New losses,
optimizers and architectures can be registered with `register_loss`,
`register_optimizer` and `register_architecture` so string aliases and config
round-tripping work.

### 12. Reproducibility

- Model/layer constructors accept `seed=` (or an explicit `rng=`). Each module
  owns its own RNG stream, so creating one model does not silently alter
  another.
- `model.seed(seed)` reseeds all module RNGs; `neuralpy.set_seed(seed)`
  resets NeuralPy's global RNG helper (used when no explicit RNG is given).
- `fit(..., seed=...)` controls batch shuffling; `DataLoader(..., seed=...)`
  controls loader shuffling; augmentation helpers accept an explicit `rng=`.
- `EarlyStopping` and `ModelCheckpoint` restore state consistently, and
  training checkpoints store RNG state for resume.
- Exact reproducibility is guaranteed for sequential/fixed-seed single-process
  runs. Thread/process execution can introduce scheduling-dependent
  nondeterminism when stochastic layers draw from shared or per-replica RNGs.

---

## Legacy compatibility

The [`legacy/`](legacy/) directory contains the original single-file
implementation and compatibility fixtures exactly as they were:
`legacy/neural_network.py`, `legacy/main.py`, `legacy/iris_model.npz` and
`legacy/iris_preprocessing.npz`. They are kept untouched for reference,
legacy checkpoint loading and compatibility tests; the installable library
itself lives entirely under `neuralpy/`.
`neuralpy.NeuralNetwork` preserves the legacy layer-list API and can load
the legacy Iris checkpoint, reproducing the original logits exactly
(`max diff 0.0`):

```python
import numpy as np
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
model.load("legacy/iris_model.npz")             # maps legacy 0_W / 0_b / ... keys

prep = np.load("legacy/iris_preprocessing.npz") # mean, std, class_names
X_normalized = (X_raw - prep["mean"]) / prep["std"]
logits = model.predict(X_normalized)            # raw logits, shape (N, 3)
labels = prep["class_names"][logits.argmax(axis=1)]
```

- `NeuralNetwork(layers, loss=...)` defaults to `Adam` when no optimizer is
  supplied, matching the original API. `NeuralNetwork(layers)` without a loss
  remains uncompiled.
- Legacy archives (`<idx>_W`, `<idx>_b`, `<idx>_gamma`, `<idx>_beta`,
  `<idx>_mean`, `<idx>_var`) are mapped onto the new module tree by
  `model.load(...)` / `load_model_weights(...)`. Shape mismatches and
  unexpected keys raise clear errors.
- `neuralpy.load_model("legacy/iris_model.npz")` intentionally raises
  `ValueError` because legacy files contain no architecture metadata. Build
  the matching model and call `.load(path)` instead.
- The legacy `NeuralNetwork.predict` returned raw logits; NeuralPy keeps
  that behaviour and never applies softmax implicitly.
- `examples/iris_legacy.py` performs the full comparison against the original
  implementation in `legacy/neural_network.py`.

### Bugs fixed relative to the original `legacy/neural_network.py`

The original files were intentionally not modified; NeuralPy fixes these
issues in the new implementation (full discussion in
[docs/architecture.md](docs/architecture.md#legacy-compatibility-and-fixes)):

| Original behaviour | Problem | NeuralPy |
| --- | --- | --- |
| One module-global RNG shared by weight initialisers and dropout | Model creation order changes weights; no independent seeding | Per-module RNGs, explicit `seed=`/`rng=`, `set_seed` helper |
| Gradients overwritten on each backward; no zeroing step | No gradient accumulation; stale gradients linger | `Parameter.grad` accumulates; `zero_grad()` resets; trainer handles it |
| Optimizer state keyed by `(layer_index, name)` | Breaks when modules move; not serialisable | State keyed by parameter name, saved in checkpoints |
| `Adam(weight_decay=...)` applied decoupled decay only to arrays named `"W"` | Misleading semantics; norm/embedding weights never decayed | `Adam` applies L2 to `decay=True` parameters; `AdamW` provides decoupled decay |
| `BatchNorm` replaced running-stat arrays and lacked validation | Buffers could detach; bad shapes silently propagated | In-place buffer updates with validation |
| `Dropout(p)` accepted invalid `p` (including `p=1`) | NaN/inf at runtime | `p` validated to `[0, 1)` |
| Minimal loss/target validation | Cryptic errors or wrong normalisation for bad/empty targets | Validated logits/targets, soft targets, label smoothing, class weights, `ignore_index` |
| Training loop lacked validation, callbacks, schedulers, early stopping, clipping, L1/L2, gradient accumulation | Hard to reproduce or extend | Full `Trainer` with seeded shuffling and all of the above |
| Raw `.npz` weights without metadata | Not self-describing; silent wrong loads possible | Metadata + explicit legacy key mapping + shape checks |
| Only dense layers and basic losses | No CNN/AE/VAE/MoE, pruning, quantization, profiling, parallel | Added as tested sub-packages |

Note: legacy `Adam(weight_decay=...)` behaved like decoupled decay on `W`.
If you need the same decay semantics for a migrated model, use `AdamW`.

---

## Examples

Eight runnable scripts live in [`examples/`](examples/). Each defines
`main()` and can be run from the repository root:

```bash
.venv/bin/python examples/iris_legacy.py
# or, with the package installed:
python examples/iris_legacy.py
```

| Script | Demonstrates | Result when run in this repository |
| --- | --- | --- |
| `iris_legacy.py` | Loading `legacy/iris_model.npz` / `legacy/iris_preprocessing.npz` and matching `legacy/neural_network.py`. | `Max \|neuralpy - legacy\| logits: 0.000e+00`. |
| `regression_mlp.py` | `MLP` regression with validation, `EarlyStopping`, `StepLR`, `CSVLogger`, save/load round-trip. | Validation RMSE 0.0839; reloaded predictions match. |
| `classification_mlp.py` | `Sequential` Dense/BatchNorm/Dropout classifier, stratified split, confusion matrix and macro metrics. | Test accuracy 1.0000. |
| `cnn_demo.py` | `CNNClassifier` on synthetic channels-last brightness-pattern images. | Test accuracy 1.0000 after 8 epochs. |
| `autoencoder_vae.py` | `Autoencoder`, `DenoisingAutoencoder` and `VariationalAutoencoder` on a synthetic manifold. | AE reconstruction MSE 0.00362; VAE ELBO 0.17337; samples shape `(4, 8)`. |
| `moe_demo.py` | `SparseMoE` training, routing statistics, visualisation data, standalone `MoELayer`. | Test accuracy 1.0000; expert counts `[70, 86, 30, 54]`. |
| `parallel_training.py` | `DataParallelRunner` (sequential/thread/process) and `InferenceParallel` parity checks. | `max\|dW\| ≤ 2.22e-16`; inference `max\|dPred\| = 0`. |
| `pruning_quantization_profiling.py` | 50% pruning, mask persistence, size estimate, fake quantization, benchmark and `Profiler` report. | Estimated 8-bit compression 6.29×; benchmark and per-layer profile printed. |

The scripts use small synthetic data (or the saved Iris checkpoint) so they
finish quickly without network access. `legacy/main.py` is the original
training script and still requires the HuggingFace `datasets` package and
network access to fetch Iris. The four legacy files live together in
[`legacy/`](legacy/) and are not part of the installed `neuralpy` package.

---

## Project structure

```text
.
├── README.md                     # this file
├── USAGE_GUIDE.md                # comprehensive standalone usage guide and API coverage
├── LICENSE                       # MIT license
├── DEVELOPMENT_STATUS.md         # completed/remaining work, bugs, test & benchmark status
├── pyproject.toml                # package metadata and tool configuration
├── MANIFEST.in                   # files shipped in the source distribution
├── .gitignore                    # caches, virtualenvs and build outputs
├── docs/
│   ├── architecture.md           # design, core objects, legacy fixes, MoE/parallel internals
│   ├── api_reference.md          # public API reference
│   ├── guides.md                 # practical workflow guides
│   └── benchmarks.md             # full benchmark tables and observations
├── neuralpy/                   # the library
│   ├── __init__.py               # top-level re-exports (249 public names)
│   ├── py.typed                  # PEP 561 marker
│   ├── core/                     # Module, Parameter, Model, operations, init, gradients, serialization
│   ├── layers/                   # Dense, activations, dropout, norm, conv/pool, embedding, attention, residual
│   ├── losses/                   # regression/classification losses + regularizers + registry
│   ├── optimizers/               # SGD, RMSProp, Adam, AdamW, clipping, registry
│   ├── architectures/            # MLP family, CNN/ResNet, AE/DAE/VAE, MoE architectures, registry
│   ├── moe/                      # Router, Expert, routing, dispatch, balancing, metrics, MoELayer
│   ├── training/                 # Trainer, History, callbacks, schedulers, early stopping, checkpoints, metrics
│   ├── parallel/                 # backends, data/inference/expert parallel, spawn-safe workers
│   ├── data/                     # datasets, DataLoader, preprocessing, augmentations
│   ├── profiling/                # timing benchmarks, memory accounting, layer profiler
│   └── utils/                    # validation, RNG, logging, pruning, fake quantization
├── examples/                     # 8 runnable example scripts
├── tests/                        # pytest suite
├── benchmarks/                   # reproducible benchmark scripts + results JSON
└── legacy/                       # original implementation + compatibility fixtures (untouched)
    ├── neural_network.py         # original single-file NumPy neural network
    ├── main.py                   # original Iris training script
    ├── iris_model.npz            # legacy trained Iris weights
    └── iris_preprocessing.npz    # legacy Iris mean/std/class names
```

Public API surfaces: `neuralpy` re-exports all 249 public names defined by
the sub-packages; each sub-package also defines its own `__all__`.

---

## Testing and benchmarks

### Running the tests

```bash
.venv/bin/python -m pytest tests -q          # or: python -m pytest tests -q
```

Current result: **830 passed in ~6 s** (Python 3.14.4, NumPy 2.5.5). The same
suite and all 8 examples also passed in local Python 3.9–3.14 containers across
9 Python/NumPy combinations (NumPy 1.24.0–2.6.0; the 1.24.0 floor is exercised
where NumPy supports that interpreter). `.github/workflows/ci.yml` runs that
same 9-combination matrix in GitHub Actions; remote CI results are not
available in this checkout.
The suite covers core modules and serialization, every layer (including
numerical gradient checks), losses/optimizers, training callbacks and
checkpoint resume, all architectures, the MoE engine, data utilities,
parallel parity across sequential/thread/process backends, pruning/quantization
and profiling, legacy Iris loading, packaging/metadata consistency, and the
audit/remediation regression and integration suites.

Test files: `test_core.py`, `test_layers.py`, `test_losses_optimizers.py`,
`test_training.py`, `test_architectures.py`, `test_moe.py`, `test_data.py`,
`test_parallel.py`, `test_utils.py`, `test_profiling.py`,
`test_packaging.py`, `test_rebranding.py` (5 rename and legacy-format
compatibility checks), `test_audit_regressions.py`,
`test_remediation_regressions.py` (47 tests for the nine remediation fixes)
and `test_integration_remediation.py` (20 cross-component, concurrency and
process-pool robustness tests).

### Running the benchmarks

```bash
.venv/bin/python benchmarks/run_all.py                    # ~11 s on the reference machine
.venv/bin/python benchmarks/bench_parallel.py             # parallel training/inference only
.venv/bin/python benchmarks/bench_moe.py                  # MoE dispatch/expert-parallel/convergence
.venv/bin/python benchmarks/bench_pytorch_baseline.py     # optional; skips without PyTorch
```

Results are written to `benchmarks/results/`. The reference run (2026-12-28,
Python 3.14.4, NumPy 2.5.5, Linux x86_64, 16 logical CPUs, OpenBLAS) produced:

**Data-parallel MLP training** — model 32→256→128→2 (41,602 params), 4,096
samples, batch size 64, 4 epochs, shuffle disabled:

| Backend (workers) | Epoch time | Samples/s | Max \|dW\| vs sequential |
| --- | ---: | ---: | ---: |
| sequential (1) | 0.072 s | 56,863 | 0 |
| thread (2) | 0.057 s | 72,038 | 6.9e-16 |
| thread (4) | 0.085 s | 48,114 | 2.7e-16 |
| process (2) | 0.114 s | 35,834 | 6.9e-16 |
| process (4) | 0.249 s | 16,442 | 2.7e-16 |

All reached the same test MSE (0.08998); process pools paid ~0.2–0.3 s of
startup overhead.

**Parallel inference** — model 64→512→256→10 (167,178 params), 2,048 samples,
batch size 128:

| Backend (workers) | Mean time | Throughput | Max \|dPred\| |
| --- | ---: | ---: | ---: |
| sequential (1) | 5.98 ms | 342,630 samples/s | 0 |
| thread (2 / 4) | 8.84 / 15.98 ms | ~232,000 / ~128,000 samples/s | 0 |
| process (2 / 4) | 405.80 / 568.83 ms | ~5,050 / ~3,600 samples/s | 0 |

Single-process batch-size sweep on the same model: batch 1 → 67.7 ms, batch 16
→ 10.57 ms, batch 128 → 7.63 ms, batch 2048 → 9.04 ms.

**MoE dispatch** — one `MoELayer`, 8 experts each 64→128→128→64 (265,224
parameters stored in every configuration), 256 tokens:

| Config | Forward | Forward+backward | Tokens/s | Aux loss |
| --- | ---: | ---: | ---: | ---: |
| sparse top-1 | 0.66 ms | 1.92 ms | 133,232 | 0.0103 |
| sparse top-2 | 1.19 ms | 3.26 ms | 78,482 | 0.0102 |
| dense top-1 | 2.24 ms | 10.68 ms | 23,964 | 0.0103 |
| dense top-2 | 2.14 ms | 9.81 ms | 26,098 | 0.0102 |
| soft (all experts) | 3.89 ms | 8.59 ms | 29,796 | 0.0000 |

Sparse vs dense speedups (forward+backward): **5.56×** (top-1), **3.01×**
(top-2), **4.47×** (sparse top-1 vs soft). Sparse and dense outputs matched
exactly (max difference 0.0). Parameter memory was identical across all rows
(2,121,792 bytes of float64 parameters).

**Expert-parallel MoE** (top-2, 8 experts, 256 tokens, 4 workers): plain
3.49 ms, sequential executor 4.07 ms, thread executor 2.87 ms (~1.22× faster),
process executor 15.02 ms; outputs and gradients matched plain execution
(max difference 0).

**MoE convergence** (8→24→4, 3,367 params, 4-class synthetic clusters, 20
epochs, batch 32): sparse top-1, sparse top-2 and dense-soft all reached test
accuracy 1.0000 with test losses 0.0120, 0.0093 and 0.0003 respectively.

**PyTorch baseline:** not installed in the reference environment, so
`bench_pytorch_baseline.py` skipped cleanly and no PyTorch numbers are
reported. No PyTorch code is imported by NeuralPy.

These numbers are single-machine measurements with unpinned BLAS threads;
see [docs/benchmarks.md](docs/benchmarks.md) for the full tables, router
statistics and caveats.

---

## Known limitations

These boundaries are intentional and documented rather than hidden:

1. **No automatic differentiation engine.** Backward passes are written
   explicitly per module and checked numerically. Custom modules must
   implement `backward` and cache their own forward state.
2. **No mixed precision.** fp16/bf16 autocast, loss scaling and low-precision
   kernels are not implemented; computation uses NumPy floating dtypes,
   primarily float64.
3. **Quantization is fake (simulated) and evaluation-oriented.**
   `quantize_model` / `fake_quantize_parameter` overwrite weights with
   dequantized float values; arrays stay float, kernels are ordinary float
   matmuls, and there is no memory or speed benefit. `estimate_quantized_size`
   and reported compression ratios are analytical estimates, not archive size
   measurements.
4. **Pruning is mask-based.** Masked weights are zeroed and kept zero, but
   dense matrix storage and kernels are unchanged, so there is no sparse
   storage, memory saving or speedup. `clear_parameter_mask` does not restore
   zeroed values.
5. **MoE does not reduce parameter storage.** Sparse dispatch skips computation
   for inactive experts (measured speedups above), but every expert's
   parameters remain allocated and are saved in checkpoints.
6. **`DataParallelRunner` limitations.** It targets losses that decompose over
   samples; exact parity is verified for deterministic MLPs (MSE and
   cross-entropy, with or without L1/L2). BatchNorm running-stat updates,
   dropout/VAE randomness and MoE auxiliary losses on replicas are not
   aggregated back to the master. Thread replicas require `copy.deepcopy`-able
   models; process mode requires picklable models under the `spawn` start
   method. Process pools have startup/serialization overhead.
7. **`ExpertParallelExecutor` limitations.** Supports sparse top-k MoE only;
   process mode allows one backward per forward cache and does not copy expert
   buffer updates (such as BatchNorm running stats) back from workers.
8. **`Model.fit` history lacks training-set accuracy per epoch.** It records
   training losses, learning rate and time, plus validation metrics when
   validation data is supplied; use `evaluate`/`predict` for dataset-level
   training metrics.
9. **No GPU, sparse kernels or ONNX/TorchScript export.** `model.export` is an
   alias of `model.save(..., include_optimizer=False)` producing a
   metadata-and-weights `.npz` archive. Everything runs on CPU with
   NumPy/BLAS.
10. **No pickle-based serialization.** Checkpoints are `.npz` archives with
    JSON `__meta__`; non-`.npz` extensions are rejected.
11. **Per-layer profiling requires a top-level `layers` `ModuleList`**
    (`Sequential`, `MLP`, CNN classifiers). Other architectures return an
    error entry in `Profiler.report(..., include_layers=True)`.
12. **Python 3.9–3.14 is verified.** The full 830-test suite, all 8 examples
    and the compatibility smoke checks pass in local containers across the
    9-combination matrix (NumPy 1.24.0–2.6.0). NumPy 1.24.0 is exercised on
    Python 3.9–3.11; NumPy 1.24.x does not support Python 3.12–3.14, so those
    combinations use the latest compatible NumPy release. Intermediate NumPy
    releases are not individually pinned in the matrix; see
    [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md).
13. **Legacy main script (`legacy/main.py`)** still requires the HuggingFace
    `datasets` package and network access for Iris.
    `legacy/iris_preprocessing.npz` stores only `mean`, `std` and
    `class_names`; raw Iris data is not shipped. Running `legacy/main.py`
    writes checkpoints into the current working directory (unchanged original
    behaviour). The `legacy/` directory itself is not part of the installed
    wheel or the minimal sdist; use a repository checkout.
14. **Benchmark scope.** Results are from one machine with unpinned BLAS
    threads, and no PyTorch comparison numbers are available (PyTorch not
    installed).

---

## Troubleshooting and FAQ

**`ModuleNotFoundError: No module named 'neuralpy'` when running an
example from another directory.** Install the package (`pip install -e .` or
`pip install .`) or run scripts from the repository root. The repository's
example scripts insert the project root into `sys.path`, so they also work
when invoked directly from the root.

**Why does `load_model("legacy/iris_model.npz")` fail?** Legacy files have no
metadata. Build the matching `NeuralNetwork([...], loss=CrossEntropy(),
optimizer=Adam(...))` and call `model.load("legacy/iris_model.npz")` (or
`load_model_weights(model, "legacy/iris_model.npz")`). See
[Legacy compatibility](#legacy-compatibility).

**Why is my training loss not decreasing?** Check the learning rate first
(`lr=0.01` is a reasonable starting point for Adam on small problems), make
sure classification targets are integer labels starting at 0 when using
`CrossEntropy` with a 2-D logits output, normalise input features, and
consider `clipnorm=1.0`. `grad_check_model` can rule out custom-layer gradient
bugs.

**Why does `fit` reject my `DataLoader`?** `fit` expects NumPy arrays. Use a
manual loop with `model.train_step(xb, yb)` for `DataLoader` batches.

**Why are dropout/validation results different between runs?** Pass `seed=`
to constructors and `fit(..., seed=...)`, and avoid thread/process
parallelism when bit-exact reproducibility is required. `DataLoader` and
augmentation helpers also take explicit seeds/RNGs.

**Why does `model.predict` return logits instead of probabilities?** This
matches NeuralPy's documented convention (and legacy behaviour). Apply
`Softmax()(logits, training=False)` for class probabilities.

**Can I use `fit` with an autoencoder?** Yes: call `model.fit(X, epochs=...)`
without `y`; self-supervised models default targets to `X` and `evaluate(X)`
works the same way. `validation_data=(X_val, None)` is also accepted.

**Why does `set_parameter_mask` / pruning not make my model faster or
smaller?** Pruning is mask-based over dense NumPy arrays. It zeroes weights
and prevents regrowth, but matrix shapes remain dense. Likewise, fake
quantization keeps float arrays; use `quantize_tensor` if you want actual
integer codes for offline analysis.

**Why does changing or adding a parameter inside a plain Python list not
register it?** Parameters and modules register automatically when assigned
directly as attributes of a `Module`. Use `ModuleList` for lists of child
modules, or `register_buffer` for persistent arrays.

**Process backend hangs or fails to pickle my model.** Process pools use the
`spawn` start method, so models must be picklable and worker functions must be
module-level (the bundled parallel helpers already are). Thread replicas only
need `copy.deepcopy` support. Prefer the thread backend unless work per item
is heavy.

---

## Documentation and development status

- [GETTING_STARTED.md](GETTING_STARTED.md) — install, first model, first
  training run, and next steps.
- [USAGE_GUIDE.md](USAGE_GUIDE.md) — comprehensive standalone usage guide:
  installation, core concepts, every public module/class/method/parameter,
  workflows, examples, legacy compatibility, limitations, troubleshooting and
  complete public API coverage.
- [API_REFERENCE.md](API_REFERENCE.md) — complete public API reference
  (root-level overview plus links to the detailed [docs/api_reference.md](docs/api_reference.md)).
- [ARCHITECTURE.md](ARCHITECTURE.md) — design overview and links to
  [docs/architecture.md](docs/architecture.md).
- [FEATURES.md](FEATURES.md) — feature catalogue with implementation status
  and limitations.
- [docs/](docs/) — deep-dive guides: mathematics, layers, activations, losses,
  optimizers, backpropagation, initialization, regularization, MoE, attention
  and transformers, CNNs, VAEs, training, checkpoints and serialization, data
  pipeline, parallel processing, profiling/benchmarking, numerical stability,
  gradient validation, reproducibility, thread safety, known limitations,
  compatibility, test coverage, project structure, coding standards, testing,
  adding layers/optimizers, debugging, release, packaging, migration and FAQ.
- [docs/api_reference.md](docs/api_reference.md) — signatures and summaries
  of the public API across all sub-packages.
- [docs/architecture.md](docs/architecture.md) — design, core object model,
  serialization format, MoE/parallel internals, pruning/quantization details,
  extension guide and the legacy bug-fix table.
- [docs/guides.md](docs/guides.md) — practical workflow guides and code
  recipes.
- [docs/benchmarks.md](docs/benchmarks.md) — full benchmark tables,
  environment details and observations.
- [CONTRIBUTING.md](CONTRIBUTING.md), [DEVELOPMENT_SETUP.md](DEVELOPMENT_SETUP.md),
  [SECURITY.md](SECURITY.md), [CHANGELOG.md](CHANGELOG.md),
  [ROADMAP.md](ROADMAP.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
- [DEVELOPMENT_STATUS.md](DEVELOPMENT_STATUS.md) — phase-by-phase completed
  work, bugs found/fixed during testing, test and benchmark results,
  packaging verification, known limitations and remaining/future work.
- [audit/](audit/) — the original audit reports and the remediation reports
  (`REMEDIATION_PLAN.md`, `REMEDIATION_REPORT.md`,
  `POST_REMEDIATION_TEST_REPORT.md`, `DOCUMENTATION_REPORT.md`,
  `RELEASE_READINESS_REPORT.md`, `REMEDIATION_EXECUTION_LOG.md`).
- [examples/](examples/) — runnable end-to-end scripts.

Current development status: **Phase 13 complete** — implemented, tested,
benchmarked, documented and packaged as version 1.0.1. Remaining items are
future enhancements listed in [DEVELOPMENT_STATUS.md](DEVELOPMENT_STATUS.md),
not unfinished core features.

---

## License

MIT License — see [LICENSE](LICENSE). Copyright (c) 2026 NeuralPy
Contributors.

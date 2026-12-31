# Tutorials

Six complete, self-contained tutorials take you from synthetic data to a
trained model and its outputs. Each code block is runnable as-is with NeuralPy
2.0.0rc2 and NumPy; the expected-output comments were recorded in a clean
reference environment (Python 3.14.4, NumPy 2.5.5). Small floating-point and
accuracy values can vary slightly across machines and library versions.

New to NeuralPy? Read [Getting Started](../GETTING_STARTED.md) and
[Core Concepts](CORE_CONCEPTS.md) first, or install the package using
[Installation](INSTALLATION.md).

> **Conventions used below**
>
> - `predict` returns raw model outputs (logits for classifiers), not
>   probabilities.
> - `fit` takes NumPy arrays directly, not a `DataLoader`.
> - `verbose=0` keeps tutorial output short; pass `verbose=1` to watch epochs.
> - All models are seeded so the examples are repeatable on a single process.

---

## Tutorial 1 — Regression with `MLP`

**Goal:** learn a continuous target from three input features and evaluate test
MSE/RMSE.

```python
import numpy as np
import neuralpy as nf

rng = np.random.default_rng(0)
X = rng.normal(size=(240, 3))
y = (1.5 * X[:, :1] - 2.0 * X[:, 1:2] + X[:, 2:3]
     + 0.1 * rng.normal(size=(240, 1)))

X_train, y_train = X[:180], y[:180]
X_val, y_val = X[180:210], y[180:210]
X_test, y_test = X[210:], y[210:]

model = nf.MLP(
    input_dim=3,
    output_dim=1,
    hidden_dims=(32, 16),
    activation="relu",
    loss="mse",
    optimizer="adam",
    lr=0.01,
    metrics=["mse"],
    seed=0,
)
history = model.fit(
    X_train, y_train,
    epochs=60, batch_size=32,
    val=(X_val, y_val),
    verbose=0, seed=0,
)

test_mse = model.evaluate(X_test, y_test)
metrics = model.evaluate(X_test, y_test, return_metrics=True)
predictions = model.predict(X_test)
print(len(history), round(test_mse, 4),
      round(float(np.sqrt(test_mse)), 4), predictions.shape)
```

Observed output:

```text
60 0.0153 0.1236 (30, 1)
```

What happened:

- `X` has shape `(240, 3)` and the target `y` has shape `(240, 1)`, matching
  a single regression output.
- `MLP` compiles itself from the `loss` and `optimizer` arguments; `metrics`
  adds MSE reporting during evaluation.
- `fit` holds out the validation arrays and returns a `History` object.
  `len(history)` is the number of epochs run.
- `predict` returns raw values with shape `(N, 1)`.

Try changing `hidden_dims`, `lr`, or add `dropout=0.1` and compare test RMSE.
For a lower-level version with early stopping, scheduling, CSV logging, and
save/load, run [`examples/regression_mlp.py`](../examples/regression_mlp.py).

---

## Tutorial 2 — Classification with `Sequential`

**Goal:** build a three-class tabular classifier with preprocessing, a
validation split, raw-logit cross-entropy training, probabilities, and
classification metrics.

```python
import numpy as np
import neuralpy as nf
from neuralpy.data import StandardScaler, train_test_split

rng = np.random.default_rng(1)
centers = rng.normal(scale=2.0, size=(3, 8))
labels = rng.integers(0, 3, size=360)
X = centers[labels] + rng.normal(scale=0.9, size=(360, 8))

X_train, X_tmp, y_train, y_tmp = train_test_split(
    X, labels, test_size=0.3, stratify=labels, seed=0
)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, seed=0
)

scaler = StandardScaler().fit(X_train)
X_train = scaler.transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

model = nf.Sequential([
    nf.Dense(8, 32, seed=0), nf.ReLU(),
    nf.Dropout(0.1, seed=1),
    nf.Dense(32, 16, seed=2), nf.ReLU(),
    nf.Dense(16, 3, seed=3),
])
model.compile(
    optimizer="adam",
    loss=nf.CrossEntropy(),
    metrics=["accuracy"],
    l2=1e-4,
)
history = model.fit(
    X_train, y_train,
    epochs=20, batch_size=32,
    val=(X_val, y_val),
    verbose=0, seed=0,
)

metrics = model.evaluate(X_test, y_test, return_metrics=True)
logits = model.predict(X_test)
probabilities = nf.Softmax()(logits, training=False)
predictions = logits.argmax(axis=1)

cm = nf.confusion_matrix(y_test, predictions, num_classes=3)
precision, recall, f1 = nf.precision_recall_f1(
    y_test, predictions, average="macro"
)
print(len(history), round(metrics["loss"], 4),
      round(metrics["accuracy"], 4), cm.shape,
      round(float(probabilities.sum(axis=1).min()), 6),
      round(precision, 4), round(recall, 4), round(f1, 4))
```

Observed output:

```text
20 0.1133 0.9815 (3, 3) 1.0 0.9804 0.9815 0.9804
```

What happened:

- `train_test_split` created stratified train/validation/test splits. The
  scaler was fitted on training data only to avoid validation/test leakage.
- `Sequential` stays uncompiled until `model.compile(...)`. `CrossEntropy`
  expects raw logits, so the final `Dense` layer has no softmax activation.
- `Dropout` is active in training mode and inert in eval mode (`predict` and
  `evaluate` switch modes automatically).
- `evaluate(..., return_metrics=True)` returns the total loss (including
  regularization), data loss, auxiliary loss, and configured metrics.
- `Softmax()(logits, training=False)` converts logits into probabilities whose
  rows sum to 1. `predict_classes` is also available on classifier
  architectures such as `FullyConnectedClassifier` and `CNNClassifier`.
- `confusion_matrix` returns a `(3, 3)` integer array;
  `precision_recall_f1(..., average="macro")` returns macro-averaged metrics.

The full example with logging and a learning-rate schedule is
[`examples/classification_mlp.py`](../examples/classification_mlp.py). See
[Layers](LAYERS.md) and [Loss Functions](LOSS_FUNCTIONS.md) for details.

---

## Tutorial 3 — Image classification with a CNN

**Goal:** classify synthetic 8×8 grayscale images (horizontal vs. vertical
brightness patterns) using channels-last inputs.

```python
import numpy as np
import neuralpy as nf

rng = np.random.default_rng(2)
n, size = 240, 8
X = np.zeros((n, size, size, 1))
y = np.zeros(n, dtype=np.int64)
for i in range(n):
    cls = int(rng.integers(0, 2))
    pattern = np.linspace(0.0, 1.0, size)
    img = (np.tile(pattern, (size, 1)) if cls == 0
           else np.tile(pattern[:, None], (1, size)))
    img = ((img if rng.random() < 0.5 else 1.0 - img)
           + 0.15 * rng.normal(size=img.shape))
    X[i, :, :, 0] = img
    y[i] = cls

X_train, y_train = X[:180], y[:180]
X_val, y_val = X[180:210], y[180:210]
X_test, y_test = X[210:], y[210:]

model = nf.CNNClassifier(
    input_shape=(8, 8, 1),
    num_classes=2,
    conv_channels=(8, 16),
    kernel_size=3,
    pool_size=2,
    hidden_dims=(16,),
    activation="relu",
    use_batchnorm=False,
    loss="cross_entropy",
    optimizer="adam",
    lr=0.01,
    metrics=["accuracy"],
    seed=0,
)
history = model.fit(
    X_train, y_train,
    epochs=6, batch_size=16,
    val=(X_val, y_val),
    verbose=0, seed=0,
)
metrics = model.evaluate(X_test, y_test, return_metrics=True)
labels = model.predict_classes(X_test[:5])
print(len(history), round(metrics["loss"], 4),
      round(metrics["accuracy"], 4), labels.tolist())
```

Observed output:

```text
6 0.0001 1.0 [0, 1, 1, 1, 0]
```

What happened:

- NeuralPy CNNs use **channels-last** layout: `(N, H, W, C)`. `input_shape`
  excludes the batch dimension and is `(H, W, C) = (8, 8, 1)`.
- `CNNClassifier` builds a convolutional trunk, pooling, flattening, and a
  dense head, and defaults to cross-entropy loss. `use_batchnorm=False` keeps
  this small tutorial simple; switching it on is a useful experiment.
- `predict_classes` returns `argmax` labels; `predict` returns raw logits.

For low-level `Conv2D`, pooling, residual blocks, and `ResNetCNN`, see
[CNN Guide](CNN_GUIDE.md). The larger runnable example is
[`examples/cnn_demo.py`](../examples/cnn_demo.py).

---

## Tutorial 4 — Representation learning with an `Autoencoder`

**Goal:** compress a six-dimensional nonlinear manifold to a two-dimensional
latent code and reconstruct it. Autoencoders are self-supervised: call
`fit(X)` without `y`.

```python
import numpy as np
import neuralpy as nf

rng = np.random.default_rng(3)
t = rng.uniform(-1.5, 1.5, size=(240, 1))
s = rng.uniform(-1.0, 1.0, size=(240, 1))
X = np.concatenate([
    np.sin(t), np.cos(t), t * s, s, 0.5 * t**2, np.sin(2 * s)
], axis=1)
X = X + 0.02 * rng.normal(size=X.shape)

model = nf.Autoencoder(
    input_dim=6,
    encoder_dims=(16, 8),
    latent_dim=2,
    decoder_dims=(8, 16),
    loss="mse",
    optimizer="adam",
    lr=0.01,
    seed=0,
)
history = model.fit(
    X[:200], epochs=30, batch_size=32, verbose=0, seed=0
)
codes = model.encode(X[200:])
recon = model.reconstruct(X[200:])
mse = float(np.mean((recon - X[200:]) ** 2))
print(len(history), codes.shape, recon.shape, round(mse, 5))
```

Observed output:

```text
30 (40, 2) (40, 6) 0.01287
```

What happened:

- `encoder_dims=(16, 8)` are the hidden widths of the encoder trunk;
  `latent_dim=2` sets the bottleneck size. `decoder_dims` mirrors the encoder
  unless supplied.
- `fit(X)` treats `X` as both input and reconstruction target.
  `evaluate(X)` works the same way.
- `encode(X)` returns latent codes `(N, 2)`; `reconstruct(X)` returns
  reconstructions `(N, 6)`.

To make the autoencoder robust to corrupted inputs, use
`DenoisingAutoencoder(noise_type="gaussian", noise_std=0.1)` or
`noise_type="mask"` with `mask_prob`. The full version with all three
autoencoder variants is [`examples/autoencoder_vae.py`](../examples/autoencoder_vae.py);
conceptual details are in [Neural Networks](NEURAL_NETWORKS.md).

---

## Tutorial 5 — Generative modelling with a `VariationalAutoencoder`

**Goal:** train a VAE with a beta-weighted ELBO, inspect the Gaussian
posterior, draw prior samples, and evaluate reconstruction/ELBO loss.

```python
import numpy as np
import neuralpy as nf

rng = np.random.default_rng(4)
t = rng.uniform(-1.5, 1.5, size=(240, 1))
s = rng.uniform(-1.0, 1.0, size=(240, 1))
X = np.concatenate([
    np.sin(t), np.cos(t), t * s, s, 0.5 * t**2, np.sin(2 * s)
], axis=1)
X = X + 0.02 * rng.normal(size=X.shape)

vae = nf.VariationalAutoencoder(
    input_dim=6,
    encoder_dims=(16, 8),
    latent_dim=2,
    decoder_dims=(8, 16),
    beta=0.1,
    loss="mse",
    optimizer="adam",
    lr=0.01,
    seed=0,
)
history = vae.fit(
    X[:200], epochs=30, batch_size=32, verbose=0, seed=0
)
mu, logvar = vae.encode_distribution(X[200:])
samples = vae.sample(4, rng=np.random.default_rng(5))
elbo = vae.evaluate(X[200:])
print(len(history), mu.shape, logvar.shape,
      samples.shape, round(float(elbo), 4), sorted(vae.last_losses))
```

Observed output:

```text
30 (40, 2) (40, 2) (4, 6) 0.206 ['kl_loss', 'loss', 'recon_loss']
```

What happened:

- The VAE objective is a reconstruction loss plus `beta * KL(q(z|x) || N(0, I))`.
  Here `beta=0.1` gives the reconstruction term more weight; the standard VAE
  uses `beta=1.0`.
- `encode_distribution` returns posterior means and log-variances, each with
  shape `(N, latent_dim)`.
- During training, latent codes are sampled with the reparameterization trick.
  During evaluation, `forward` uses `z = mu` for deterministic reconstruction.
- `sample(4, rng=...)` draws four latent codes from the prior and decodes them,
  returning shape `(4, 6)`.
- `last_losses` records the most recent `recon_loss`, `kl_loss`, and combined
  `loss`. `evaluate(X)` returns the mean ELBO loss.

See [VAE Guide](VAE_GUIDE.md) for the objective, methods, and limitations, and
[`examples/autoencoder_vae.py`](../examples/autoencoder_vae.py) for the full
script.

---

## Tutorial 6 — Sparse Mixture of Experts with `SparseMoE`

**Goal:** train a top-2 sparse MoE classifier, check auxiliary load-balancing
loss, and inspect routing statistics after a forward pass.

```python
import numpy as np
import neuralpy as nf

rng = np.random.default_rng(5)
num_classes, features = 4, 6
centers = rng.normal(scale=2.0, size=(num_classes, features))
labels = rng.integers(0, num_classes, size=320)
X = centers[labels] + rng.normal(scale=0.8, size=(320, features))

X_train, y_train = X[:240], labels[:240]
X_val, y_val = X[240:280], labels[240:280]
X_test, y_test = X[280:], labels[280:]

model = nf.SparseMoE(
    input_dim=features,
    output_dim=num_classes,
    num_experts=3,
    hidden_dims=(24,),
    top_k=2,
    model_dim=16,
    aux_loss_weight=0.01,
    loss="cross_entropy",
    optimizer="adam",
    lr=0.01,
    metrics=["accuracy"],
    seed=0,
)
history = model.fit(
    X_train, y_train,
    epochs=18, batch_size=32,
    val=(X_val, y_val),
    verbose=0, seed=0,
)
metrics = model.evaluate(X_test, y_test, return_metrics=True)
_ = model.predict(X_test)
stats = model.routing_stats()
print(len(history), round(metrics["loss"], 4),
      round(metrics["accuracy"], 4), stats["expert_counts"].tolist(),
      int(stats["expert_counts"].sum()), len(X_test) * 2,
      round(stats["confidence"], 3))
```

Observed output:

```text
18 0.0413 1.0 [28, 30, 22] 80 80 0.794
```

What happened:

- `SparseMoE` routes each token to its `top_k=2` experts out of three and
  dispatches only the selected experts during the forward pass.
- `metrics["loss"]` includes the data loss and the routing auxiliary loss
  (`aux_loss` is also available separately in the metrics dictionary).
- Calling `predict` runs a forward pass and records routing information;
  `routing_stats()` then returns `expert_counts`, `expert_fractions`,
  `entropy`, `confidence`, `imbalance`, and other diagnostics.
- The expert counts sum to `num_tokens * top_k` because each token is assigned
  to two experts.

Sparse dispatch saves compute, **not parameter storage**: all experts remain
allocated. For dense/soft routing use `DenseMoE`; for standalone layers use
`neuralpy.moe.MoELayer`. See [MoE Guide](MOE_GUIDE.md),
[MoE Advanced Features](ADVANCED_FEATURES.md#2-mixture-of-experts-models), and
[`examples/moe_demo.py`](../examples/moe_demo.py).

---

## Where to go next

| I want to… | Read |
| --- | --- |
| Control callbacks, schedulers, early stopping, and checkpoint resume | [Training Guide](TRAINING_GUIDE.md) |
| Use datasets, `DataLoader`, scalers, and image augmentation | [Data Pipeline](DATA_PIPELINE.md) |
| Build CNNs, ResNet blocks, attention, or transformer blocks | [CNN Guide](CNN_GUIDE.md), [Attention and Transformers](ATTENTION_AND_TRANSFORMERS.md) |
| Explore parallel training/inference, pruning, quantization, profiling | [Advanced Features](ADVANCED_FEATURES.md) |
| Run and compare all repository examples | [Examples Guide](EXAMPLES_GUIDE.md) |
| Look up an exact signature or default | [API Reference](../API_REFERENCE.md) |

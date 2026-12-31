# Getting Started with NeuralPy

NeuralPy is a lightweight, modular neural-network framework built on NumPy.
It has no deep-learning backend dependency (no PyTorch, TensorFlow or JAX), an
explicit forward/backward design (no autograd engine), and a small pure-Python
package that installs from wheel or source.

This guide takes you from installation to a trained model in a few minutes.
Start with the [Introduction](docs/INTRODUCTION.md) for scope and design
choices, follow the [Tutorials](docs/TUTORIALS.md) for complete worked models,
and use the [README](README.md) as the documentation hub. For exhaustive
details, see [USAGE_GUIDE.md](USAGE_GUIDE.md) and
[docs/api_reference.md](docs/api_reference.md).

---

## 1. Requirements

- Python **>= 3.9** (the package supports 3.9–3.14 and is tested across that
  matrix; see [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md)).
- NumPy **>= 1.24**.

No other runtime dependency is required. `pytest` is optional (dev extra) and
`build`/`wheel` are optional (build extra). PyTorch is not required; an
optional benchmark script uses it only if present.

---

## 2. Installation

### From a checkout (editable, recommended for development)

```bash
python -m venv .venv
. .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

If the repository already ships a pre-built virtual environment (`.venv/`),
you can use it directly:

```bash
.venv/bin/python -c "import neuralpy; print(neuralpy.__version__)"
# 2.0.0rc2
```

### From TestPyPI (current 2.0.0rc2 release candidate)

NeuralPy `2.0.0rc2` is published on TestPyPI. Production PyPI publication is
disabled, so pin the version and resolve NumPy from production PyPI:

```bash
python -m pip install \
  --index-url https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple/ \
  neuralpy-framework==2.0.0rc2
```

The distribution name is `neuralpy-framework`; the import name remains
`neuralpy`. See [docs/INSTALLATION.md](docs/INSTALLATION.md) for full setup and
troubleshooting.

### From a local build

```bash
python -m pip install ".[build]"
python -m build
pip install dist/neuralpy_framework-2.0.0rc2-py3-none-any.whl
```

The wheel is pure Python (`py3-none-any`) and includes `py.typed` and the MIT
`LICENSE`. See [docs/PACKAGING_AND_DISTRIBUTION.md](docs/PACKAGING_AND_DISTRIBUTION.md).

### Verify the installation

```python
import numpy as np
import neuralpy as nf

print(nf.__version__)   # 2.0.0rc2
print(len(nf.__all__))  # 292 public names
```

---

## 3. Your first model (classification)

```python
import numpy as np
from neuralpy import MLP

rng = np.random.default_rng(0)
X = rng.normal(size=(256, 4))
y = (X[:, 0] + X[:, 1] > 0).astype(int)          # labels 0 / 1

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
    epochs=20,
    batch_size=32,
    val=(X[200:], y[200:]),
    verbose=0,
    seed=0,
)

logits = model.predict(X[200:])                  # raw logits, shape (56, 2)
accuracy = (logits.argmax(axis=1) == y[200:]).mean()
print("val loss:", model.evaluate(X[200:], y[200:]))
print("val metrics:", model.evaluate(X[200:], y[200:], return_metrics=True))
```

Key facts:

- **`predict` returns raw logits**, not probabilities. `CrossEntropy` and
  `BinaryCrossEntropy` take raw logits for numerical stability. Apply
  `Softmax()` for class probabilities if you need them.
- `evaluate(..., return_metrics=True)` returns `loss`, `data_loss`, `aux_loss`
  (plus regularization, so `loss == data_loss + aux_loss + reg_loss` when
  regularization is active), and configured metric values.
- `fit` takes **NumPy arrays**, not `DataLoader`s; use `DataLoader` for manual
  training loops.
- `history` is a list-like of per-epoch losses plus `history.history`
  (dict of aligned per-epoch lists), `history.epoch`, `history.best`,
  `history.best_epoch` and `history.stopped_epoch`.

---

## 4. Your first model (regression)

```python
import numpy as np
from neuralpy import MLP

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 3))
y = (2.0 * X[:, 0] - X[:, 1] + 0.1 * rng.normal(size=200)).reshape(-1, 1)

model = MLP(3, 1, hidden_dims=(32,), loss="mse", optimizer="adam", lr=0.01, seed=0)
history = model.fit(X, y, epochs=50, batch_size=32, verbose=0, seed=0)
print("final mse:", model.evaluate(X, y))
```

---

## 5. Save, load and continue training

Model files are `.npz` archives with JSON metadata — **no pickle** is used.

```python
model.save("checkpoint.npz")               # weights, buffers, config, optimizer
restored = __import__("neuralpy").load_model("checkpoint.npz")

model.save("weights_only.npz", include_optimizer=False)
```

For training resume (including trainer/optimizer/scheduler history), use
`Trainer.save_checkpoint(path)` / `Trainer.load_checkpoint(path)` or the
callbacks in [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md) and
[docs/CHECKPOINTS_AND_SERIALIZATION.md](docs/CHECKPOINTS_AND_SERIALIZATION.md).

---

## 6. Custom layers and gradient checking

Custom modules subclass `Module`, assign `Parameter` attributes (registered
automatically), and implement `forward`/`backward`. Verify the backward pass
with finite differences:

```python
import numpy as np
import neuralpy as nf
from neuralpy import Module, Parameter, Sequential, Dense, ReLU

class Scale(Module):
    def __init__(self, features, seed=0):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.gamma = Parameter(rng.normal(1.0, 0.01, size=features), name="gamma")
        self._x = None

    def forward(self, x, training=None):
        self._x = np.asarray(x, dtype=np.float64)
        return self._x * self.gamma.data

    def backward(self, grad):
        self.gamma.grad += np.sum(grad * self._x, axis=0)
        dx = grad * self.gamma.data
        self._x = None
        return dx

x = np.random.default_rng(0).normal(size=(4, 3))
report = nf.grad_check_layer(Scale(3), x)
assert report["passed"], nf.format_grad_check(report)
print(report["num_checked"], report["non_smooth"])

model = Sequential([Dense(3, 8, seed=0), ReLU(), Dense(8, 1, seed=1)])
model.compile(optimizer="adam", loss="mse")
print(nf.grad_check_model(model, x, np.ones((4, 1)))["passed"])
```

`grad_check_*` uses central finite differences and detects non-smooth points
(such as ReLU kinks), reporting them in `non_smooth` rather than as failures.
See [docs/GRADIENT_VALIDATION.md](docs/GRADIENT_VALIDATION.md).

---

## 7. Reproducibility

- Constructors accept `seed=` (or `rng=`); each module owns its own NumPy
  `Generator`, so models do not disturb each other's RNG streams.
- `fit(..., seed=...)` controls batch shuffling; `DataLoader(..., seed=...)`
  controls loader shuffling.
- `Expert`/`MoELayer` dropout uses the seeded generator (fixed in this
  release).
- `set_seed(seed)` resets the global default RNG used by initialization
  helpers when no explicit `rng` is passed.

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for details and caveats.

---

## 8. Where to go next

| I want to… | Read |
| --- | --- |
| Understand the core objects and conventions | [docs/CORE_CONCEPTS.md](docs/CORE_CONCEPTS.md) |
| Follow complete tutorials | [docs/TUTORIALS.md](docs/TUTORIALS.md) |
| Explore advanced features and extension points | [docs/ADVANCED_FEATURES.md](docs/ADVANCED_FEATURES.md) |
| Run the repository examples | [docs/EXAMPLES_GUIDE.md](docs/EXAMPLES_GUIDE.md) |
| Diagnose an error | [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md), [docs/FAQ.md](docs/FAQ.md) |
| Understand how backprop works here | [docs/MATHEMATICAL_FOUNDATIONS.md](docs/MATHEMATICAL_FOUNDATIONS.md), [docs/BACKPROPAGATION.md](docs/BACKPROPAGATION.md) |
| Use every layer, loss and optimizer | [docs/LAYERS.md](docs/LAYERS.md), [docs/LOSS_FUNCTIONS.md](docs/LOSS_FUNCTIONS.md), [docs/OPTIMIZERS.md](docs/OPTIMIZERS.md) |
| Train with callbacks, scheduling and early stopping | [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md) |
| Build CNNs, attention blocks or VAEs | [docs/CNN_GUIDE.md](docs/CNN_GUIDE.md), [docs/ATTENTION_AND_TRANSFORMERS.md](docs/ATTENTION_AND_TRANSFORMERS.md), [docs/VAE_GUIDE.md](docs/VAE_GUIDE.md) |
| Use mixture-of-experts | [docs/MOE_GUIDE.md](docs/MOE_GUIDE.md) |
| Run training or inference in parallel | [docs/PARALLEL_PROCESSING.md](docs/PARALLEL_PROCESSING.md), [docs/THREAD_SAFETY.md](docs/THREAD_SAFETY.md) |
| Profile and benchmark | [docs/PROFILING_AND_BENCHMARKING.md](docs/PROFILING_AND_BENCHMARKING.md) |
| Develop or extend NeuralPy | [CONTRIBUTING.md](CONTRIBUTING.md), [DEVELOPMENT_SETUP.md](DEVELOPMENT_SETUP.md), [docs/ADDING_NEW_LAYERS.md](docs/ADDING_NEW_LAYERS.md), [docs/ADDING_NEW_OPTIMIZERS.md](docs/ADDING_NEW_OPTIMIZERS.md) |
| Know the boundaries | [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md), [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md) |
| Run the examples | [examples/](examples/) and [USAGE_GUIDE.md](USAGE_GUIDE.md) |
| Check release status | [CHANGELOG.md](CHANGELOG.md), [audit/RELEASE_READINESS_REPORT.md](audit/RELEASE_READINESS_REPORT.md) |

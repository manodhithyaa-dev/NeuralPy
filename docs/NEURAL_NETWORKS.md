# Neural Networks in NumPyForge

NumPyForge builds neural networks from explicit `Module` objects that each
implement a NumPy `forward` and a hand-written `backward`. There is **no
automatic differentiation engine**: gradients are derived analytically per
layer and verified against finite differences in the test-suite. This page
describes the object model and the end-to-end training workflow.

See also: [Mathematical Foundations](MATHEMATICAL_FOUNDATIONS.md),
[Layers](LAYERS.md), [Backpropagation](BACKPROPAGATION.md),
[Loss Functions](LOSS_FUNCTIONS.md), [Optimizers](OPTIMIZERS.md),
[Regularization](REGULARIZATION.md).

## The object model

A `Module` (`numpyforge/core/layer.py`) is a container of:

- **parameters** — `Parameter` objects assigned as attributes; registering is
  automatic. Names follow the attribute path, e.g. `layers.0.W`.
- **buffers** — non-trainable arrays registered with `register_buffer`
  (BatchNorm running statistics).
- **child modules** — other `Module` instances assigned as attributes.

`Module.__call__(*args, training=None)` forwards to `forward`. Composite
modules pass the resolved `training` flag down to their children, so
`model(x, training=True)` works even when the model flag is `eval`.

`Model` (`numpyforge/core/model.py`) extends `Module` with a loss, an
optimizer, metrics and L1/L2 strengths, configured through `compile`.

`Sequential(layers=None, loss=None, optimizer=None, name=None)` is a linear
stack; `NeuralNetwork(layers, loss=None, optimizer=None, name=None)` is the
legacy-compatible variant that defaults to `Adam` when a loss is given
without an optimizer.

## Parameters, gradients and accumulation

`Parameter(data, name="", requires_grad=True, decay=True)` stores values in
`.data` and gradients in `.grad`. **Layers accumulate gradients with `+=`**,
so you must zero them before a new backward pass. `zero_grad()` fills the
gradient with zeros; models, optimizers and the trainer call it for you.

`decay=True` marks a parameter as eligible for weight decay and L2
regularization. Weights are created with `decay=True`; biases, normalization
scales and embeddings use `decay=False`.

```python
import numpy as np
import numpyforge as nf

layer = nf.Dense(4, 3)
x = np.ones((2, 4))
y = layer(x)                       # shape (2, 3)
layer.backward(np.ones((2, 3)))    # W.grad and b.grad now populated
print(layer.W.grad.shape)          # (4, 3)
print(layer.b.grad.shape)          # (3,)
```

## Building and compiling a model

```python
import numpy as np
import numpyforge as nf

model = nf.Sequential([
    nf.Dense(4, 16, init="he"),
    nf.ReLU(),
    nf.Dense(16, 3, init="he"),
])
model.compile(optimizer=nf.Adam(lr=1e-3), loss=nf.CrossEntropy())
```

`compile(optimizer=None, loss=None, metrics=None, l1=0.0, l2=0.0)` accepts
optimizer/loss instances or registered names (`"adam"`, `"cross_entropy"`,
`"mse"`, ...). `l1` and `l2` are regularization strengths applied to
parameters with `decay=True` (see [Regularization](REGULARIZATION.md)).

## Forward, backward and training

`loss_and_gradients(x, y, training=True)` zeroes gradients, runs a forward
pass, computes the data loss and its gradient, back-propagates, then adds
auxiliary (MoE) and regularization losses:

```python
stats = model.loss_and_gradients(x, y)
print(stats["loss"], stats["data_loss"], stats["reg_loss"])
```

`train_step(x, y)` does the same and then calls `optimizer.step(self)`,
returning the scalar loss. `fit(...)` delegates to `Trainer`, which handles
mini-batching, shuffling, validation, callbacks and gradient accumulation:

```python
history = model.fit(X, y, epochs=20, batch_size=16, val=(X_val, y_val))
```

`fit` returns a `History` object that behaves like a list of per-epoch
training losses.

## Inference

`predict(x, batch_size=None)` runs in eval mode (dropout off, BatchNorm uses
running statistics) and returns raw outputs/logits. It saves and restores the
training modes of every module. `evaluate(x, y, ...)` returns the mean loss,
or a dictionary including metrics when `return_metrics=True`.

```python
probs = nf.softmax(model.predict(X_test), axis=-1)
```

## Training vs. eval mode

`train()` / `eval()` set the mode recursively; `training` reports it.
Dropout and BatchNorm read this flag. `Model.predict` temporarily switches to
eval and restores the previous modes afterwards.

## Shape conventions

- Dense and element-wise activations operate on the last axis and preserve
  leading axes.
- Images are channels-last: `(N, H, W, C)`.
- `Flatten(start_dim=1)` collapses everything after the batch axis.
- `Embedding` maps integer indices to vectors; `MultiHeadAttention` and
  `TransformerBlock` expect `(batch, seq, embed_dim)`.

## Honest limitations

- **No autograd.** Every layer implements `backward` by hand; unsupported
  operations cannot be differentiated automatically.
- **Gradients accumulate.** Call `zero_grad()` before each backward pass
  (the trainer and `loss_and_gradients` do this).
- **Classification losses take raw logits.** Do not place `Softmax` before
  `CrossEntropy` or `Sigmoid` before `BinaryCrossEntropy`.
- **Convolution uses im2col**, materializing patches — exact but memory-heavy
  for large feature maps.
- **Fake quantization and mask-based pruning** do not change dense kernels.

## Where to go next

- [Layers](LAYERS.md) — every built-in layer and its shapes.
- [Backpropagation](BACKPROPAGATION.md) — how gradients are derived.
- [Loss Functions](LOSS_FUNCTIONS.md) and [Optimizers](OPTIMIZERS.md).
- [Initialization](INITIALIZATION.md) and [Regularization](REGULARIZATION.md).

# Backpropagation

NumPyForge has **no automatic differentiation engine**. Every layer
implements `backward(grad)` by hand, returning the gradient with respect to
its input and accumulating gradients into its parameters. This page explains
the mechanics and how to verify them.

See also: [Neural Networks](NEURAL_NETWORKS.md), [Layers](LAYERS.md),
[Mathematical Foundations](MATHEMATICAL_FOUNDATIONS.md),
[Loss Functions](LOSS_FUNCTIONS.md), [Optimizers](OPTIMIZERS.md).

## The contract

A layer's `backward(grad)` receives `grad = ∂L/∂output` (same shape as the
layer's output) and must:

1. accumulate parameter gradients with `+=` (e.g. `self.W.grad += ...`), and
2. return `∂L/∂input` (same shape as the layer's input).

`Sequential.backward` applies the layers in reverse:

```python
def backward(self, grad):
    for layer in reversed(self.layers):
        grad = layer.backward(grad)
    return grad
```

`Model.train_step` and `Model.loss_and_gradients` zero gradients, run the
forward pass, obtain `(loss, grad)` from the loss, and call `model.backward`.

## The chain rule

For a composition $a = f_k(f_{k-1}(\cdots f_1(x)))$,

$$ \frac{\partial L}{\partial x} = J_1^{\top} J_2^{\top} \cdots J_k^{\top} \frac{\partial L}{\partial a}. $$

Each layer computes one vector–Jacobian product. Because the Jacobians are
written by hand, only operations implemented in the layer can be
differentiated.

## Per-layer gradients

**Dense** (`y = xW + b`):

$$ \frac{\partial L}{\partial W} = x^{\top} g, \qquad
   \frac{\partial L}{\partial b} = \sum_n g_n, \qquad
   \frac{\partial L}{\partial x} = g W^{\top}. $$

**Element-wise activation** $a = f(z)$: `grad * f'(z)` (see
[Activations](ACTIVATIONS.md)).

**Softmax**: $p \odot (g - \sum_j g_j p_j)$.

**Conv2D**: `conv2d_backward` returns `(dx, dweight, dbias)` by reversing the
im2col matrix multiply with `col2im` (a scatter-add) and
`dweight = cols.T @ grad`.

**BatchNorm**: with $\hat{x}$ and $\text{std} = \sqrt{\sigma^2+\epsilon}$,

$$ \frac{\partial L}{\partial x} = \frac{1}{\text{std}}\left( g_\gamma - \overline{g_\gamma} - \hat{x}\,\overline{g_\gamma \hat{x}} \right), $$

where the bars are means over the batch axis. In eval mode it simplifies to
`g / std`.

**LayerNorm**: the same form with means over the normalized axes and
`inv_std` instead of `1/std`.

**Embedding**: scatter-adds into `weight.grad` with `np.add.at` and returns
zeros for the integer input.

**MultiHeadAttention**: back-propagates through the output projection, the
value/attention product, the softmax Jacobian, and the Q/K/V projections,
summing the three input gradients.

## Gradient accumulation

Layers use `+=`, so gradients **accumulate across backward passes**. This is
deliberate: it enables gradient accumulation over micro-batches. You must
zero gradients before a fresh backward pass.

```python
import numpy as np, numpyforge as nf
layer = nf.Dense(3, 2)
x = np.ones((1, 3))
layer(x); layer.backward(np.ones((1, 2)))
layer(x); layer.backward(np.ones((1, 2)))
print(layer.W.grad)          # doubled: two backward passes accumulated
layer.zero_grad()
print(layer.W.grad.sum())    # 0.0
```

`Model.zero_grad()`, `Optimizer.zero_grad(target)` and `Module.zero_grad()`
all reset parameter gradients.

## Gradient accumulation in training

`Trainer` groups batches by `gradient_accumulation_steps`. Within a group it
calls `model.zero_grad()` once, back-propagates each micro-batch scaled by
`len(idx) / group_size`, adds regularization gradients, optionally clips, and
then takes a single `optimizer.step(model)`:

```python
history = model.fit(X, y, epochs=10, batch_size=8,
                    gradient_accumulation_steps=4,
                    clipnorm=1.0)
```

This yields an effective batch size of `batch_size * gradient_accumulation_steps`
while keeping peak memory at one micro-batch.

## Verifying gradients

Because the derivatives are manual, NumPyForge ships finite-difference
checkers (`numpyforge/core/gradients.py`):

```python
import numpy as np, numpyforge as nf
layer = nf.Dense(4, 3)
report = nf.grad_check_layer(layer, np.random.default_rng(0).standard_normal((5, 4)))
print(report["passed"], report["max_rel_error"])
```

- `numerical_gradient(func, x, eps=1e-6)` computes a central-difference
  gradient of a scalar function.
- `grad_check_layer(layer, x, grad_output=None, eps=1e-6, rtol=1e-5,
  atol=1e-7, training=True, seed=0)` checks input and parameter gradients.
  Integer inputs (e.g. Embedding indices) are not differentiated; only
  parameters are checked.
- `grad_check_model(model, x, y, max_params=None, ...)` checks all parameter
  gradients of a compiled model, including regularization and auxiliary
  losses.
- `format_grad_check(report)` renders a human-readable summary.

The checkers snapshot and restore RNG state and buffers, so stochastic layers
(Dropout, attention dropout) and batch-coupled layers (BatchNorm) are checked
deterministically. Non-smooth points (e.g. a ReLU kink) are detected via a
forward/backward difference disagreement and reported as skipped rather than
as failures.

## Honest limitations

- **No autograd.** Custom operations must implement `backward` themselves;
  there is no graph to differentiate automatically.
- **Gradients accumulate.** Forgetting `zero_grad()` silently doubles
  gradients.
- **Finite-difference checks cost `O(number of parameters)` forward passes**;
  they are intended for small networks.
- **Non-differentiable points** (ReLU at 0, MAE at 0, max-pool ties) are
  handled by a fixed convention, not by a true derivative.

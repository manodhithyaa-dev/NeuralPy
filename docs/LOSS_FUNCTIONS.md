# Loss Functions

A loss is a callable `loss(pred, y) -> (scalar_loss, grad_pred)` where
`grad_pred` has the same shape as `pred` and is the gradient of the **mean**
loss with respect to `pred` (`numpyforge/losses/base.py`). Losses are
resolved from names through the registry (`get_loss`, `resolve_loss`).

See also: [Neural Networks](NEURAL_NETWORKS.md), [Optimizers](OPTIMIZERS.md),
[Regularization](REGULARIZATION.md), [Mathematical Foundations](MATHEMATICAL_FOUNDATIONS.md),
[Backpropagation](BACKPROPAGATION.md).

## Regression losses

### MSE

```python
MSE()
```

$$ L = \frac{1}{M}\sum (p - t)^2, \qquad \frac{\partial L}{\partial p} = \frac{2(p-t)}{M}. $$

`M` is the number of elements (`diff.size`), so the gradient is scaled by
`1/M`. Predictions with a trailing singleton dimension (`(N, 1)`) accept
targets of shape `(N,)`, which are reshaped automatically.

### MAE

```python
MAE()
```

$$ L = \frac{1}{M}\sum |p - t|, \qquad \frac{\partial L}{\partial p} = \frac{\operatorname{sign}(p-t)}{M}. $$

The gradient is `np.sign(diff) / diff.size`; it is undefined at `p = t`
(NumPy's `sign(0) == 0`).

### Huber

```python
Huber(delta=1.0)
```

$$ \ell(d) = \begin{cases} \tfrac12 d^2 & |d| \le \delta \\ \delta(|d| - \tfrac12\delta) & |d| > \delta \end{cases}, \qquad
   \frac{\partial L}{\partial p} = \frac{1}{M}\begin{cases} d & |d| \le \delta \\ \delta\,\operatorname{sign}(d) & |d| > \delta \end{cases}. $$

`delta` must be positive and finite. Huber is quadratic near zero and linear
in the tails, combining MSE's smoothness with MAE's robustness.

```python
import numpy as np, numpyforge as nf
loss, grad = nf.Huber(delta=1.0)(np.array([0.0, 3.0]), np.array([0.0, 0.0]))
print(round(loss, 4))    # mean of [0.0, 2.5] -> 1.25
print(grad)              # [0.0, 0.5]
```

## Classification losses

Both classification losses operate on **raw logits** and apply the
sigmoid/softmax internally. Do not add a `Softmax`/`Sigmoid` layer before
them.

### CrossEntropy

```python
CrossEntropy(label_smoothing=0.0, class_weights=None, ignore_index=None)
```

Softmax cross-entropy. `pred` must be 2-D `(batch, num_classes)` logits.

$$ L = -\frac{1}{\sum_n w_n}\sum_n w_n \sum_c t_{n,c} \log p_{n,c}, \qquad
   p = \text{softmax}(z), \qquad \frac{\partial L}{\partial z} = \frac{(p - t)\, w}{ \sum_n w_n}. $$

Targets may be:

- integer labels of shape `(batch,)` in `[0, num_classes)`, or
- soft targets of shape `(batch, num_classes)` whose rows sum to 1.

Options:

- `label_smoothing` (`eps` in `[0, 1)`): targets become
  `(1-eps)*onehot + eps/num_classes`.
- `class_weights`: non-negative 1-D array of length `num_classes`; the loss
  is the weighted mean `sum_n w_n * loss_n / sum_n w_n`.
- `ignore_index`: integer label ignored in the loss (integer labels only).
  If every sample is ignored (or weights sum to zero) a `ValueError` is
  raised.

```python
import numpy as np, numpyforge as nf
z = np.array([[2.0, 1.0, 0.0]])       # logits
loss, grad = nf.CrossEntropy()(z, np.array([0]))
print(round(loss, 4))                 # ~0.4076
print(grad.shape)                     # (1, 3)
```

### BinaryCrossEntropy

```python
BinaryCrossEntropy()
```

$$ L = \frac{1}{M}\sum \log\!\left(1 + e^{z}\right) - t z, \qquad
   \frac{\partial L}{\partial z} = \frac{\sigma(z) - t}{M}. $$

Targets must be finite and in `[0, 1]` (hard labels or probabilities).
Inputs `(N, 1)` accept targets `(N,)`, reshaped automatically. The log-sum-exp
form is numerically stable for large `|z|`.

## Regularization penalties

These are separate from the data loss and are applied by
`Model.regularization_loss` when `l1`/`l2` are set in `compile`. They select
only parameters with `decay=True` (and `requires_grad=True`).

### L1Regularizer

```python
L1Regularizer(strength=0.01, decay_only=True)
```

$$ L_1 = \lambda \sum |w|, \qquad \frac{\partial L_1}{\partial w} = \lambda\,\operatorname{sign}(w). $$

### L2Regularizer / WeightDecay

```python
L2Regularizer(strength=0.01, decay_only=True)
WeightDecay = L2Regularizer
```

$$ L_2 = \tfrac12 \lambda \sum w^2, \qquad \frac{\partial L_2}{\partial w} = \lambda w. $$

`l1_penalty(parameters, strength=1.0)` and
`l2_penalty(parameters, strength=1.0)` are pure value helpers with no
gradient side effects. See [Regularization](REGULARIZATION.md) for how these
interact with optimizer weight decay.

## Registry

```python
get_loss("cross_entropy")      # -> CrossEntropy()
list_losses()                  # sorted registered names
register_loss("my_loss", MyLoss)
resolve_loss(spec)             # name, Loss instance or callable
```

Registered names include `mse`, `mean_squared_error`, `l2_loss`, `mae`,
`mean_absolute_error`, `l1_loss`, `huber`, `cross_entropy`,
`categorical_cross_entropy`, `ce`, `binary_cross_entropy`, `bce`,
`bce_with_logits`.

## Honest limitations

- MSE/MAE/Huber gradients are divided by the number of elements because the
  loss is a mean; if you sum losses across batches you must rescale.
- Classification losses require raw logits; feeding probabilities gives
  incorrect gradients.
- `CrossEntropy` requires 2-D logits `(batch, classes)`; it does not accept
  higher-rank tensors.
- MAE's gradient is undefined at zero and is taken as `0` by `np.sign`.

# Regularization

Regularization discourages overfitting by penalizing large weights, injecting
noise, or smoothing targets. NumPyForge exposes L1/L2 penalties through
`Model.compile`, optimizer weight decay, inverted dropout, normalization
layers and label smoothing.

See also: [Neural Networks](NEURAL_NETWORKS.md), [Layers](LAYERS.md),
[Loss Functions](LOSS_FUNCTIONS.md), [Optimizers](OPTIMIZERS.md),
[Initialization](INITIALIZATION.md).

## L1 / L2 penalties in `compile`

```python
model.compile(optimizer=..., loss=..., l1=0.0, l2=0.0)
```

`l1` and `l2` are non-negative strengths. During training,
`Model.regularization_loss(add_grads=...)` adds

$$ L_1 = \lambda_1 \sum |w|, \qquad L_2 = \tfrac12 \lambda_2 \sum w^2 $$

over parameters with `requires_grad=True` **and** `decay=True`, and (when
`add_grads=True`) accumulates their gradients:

$$ \frac{\partial L_1}{\partial w} = \lambda_1\,\operatorname{sign}(w), \qquad
   \frac{\partial L_2}{\partial w} = \lambda_2\, w. $$

The penalty is added to the reported loss by `train_step` and
`loss_and_gradients`.

```python
import numpy as np, numpyforge as nf
model = nf.Sequential([nf.Dense(4, 3)])
model.compile(optimizer=nf.SGD(lr=0.1), loss=nf.MSE(), l1=1e-4, l2=1e-3)
stats = model.loss_and_gradients(np.ones((2, 4)), np.zeros((2, 3)))
print(stats["reg_loss"] > 0.0)   # True
```

### Which parameters are decayed?

`Parameter(..., decay=True)` marks a parameter as eligible. Built-in layers
set `decay=True` for weight matrices (`W`, `weight`) and `decay=False` for
biases (`b`), normalization scales (`gamma`, `beta`) and embeddings. This is
why weight decay never touches biases or norm scales.

## Standalone regularizers

```python
L1Regularizer(strength=0.01, decay_only=True)
L2Regularizer(strength=0.01, decay_only=True)
WeightDecay = L2Regularizer
```

Each is callable on a `Parameter`, `Module` or iterable thereof. Calling it
adds gradients and returns the penalty value; `.loss(target)` computes the
value without side effects. With `decay_only=True` (default) only
`decay=True`, trainable parameters are selected. `l1_penalty(parameters,
strength=1.0)` and `l2_penalty(parameters, strength=1.0)` are pure value
helpers.

```python
import numpy as np, numpyforge as nf
p = nf.Parameter(np.array([1.0, -2.0]), name="W")
pen = nf.L2Regularizer(strength=0.1)
print(pen.loss(p))        # 0.5 * 0.1 * (1 + 4) = 0.25
pen(p)                    # adds 0.1 * w to p.grad
print(p.grad)             # [0.1, -0.2]
```

## Weight decay vs. L2 regularization

Optimizer `weight_decay` is applied to parameters with `decay=True`:

- **Coupled** (SGD, RMSProp, Adam): `g += weight_decay * w` before the
  update. This is equivalent to adding an L2 penalty to the loss.
- **Decoupled** (AdamW): `w *= (1 - lr * weight_decay)` before the adaptive
  step. Decoupled decay is *not* equivalent to L2 when the adaptive scaling
  is active.

```python
import numpyforge as nf
nf.SGD(lr=0.1, weight_decay=1e-4)      # coupled
nf.AdamW(lr=1e-3, weight_decay=0.01)   # decoupled
```

Note that `compile(l2=...)` and optimizer `weight_decay` are independent
knobs; enabling both applies both penalties.

## Dropout

`Dropout(p=0.5)` is **inverted dropout**: during training each element is
kept with probability `1 - p` and scaled by `1/(1-p)`; at inference it is the
identity. This is a stochastic regularizer that prevents co-adaptation of
features. `p` must be in `[0, 1)`. See [Layers](LAYERS.md).

## Normalization as implicit regularization

`BatchNorm` and `LayerNorm` re-center and re-scale activations, which
stabilizes training and has a regularizing effect. BatchNorm uses the biased
batch variance during training and exponential-moving-average running
statistics at inference; LayerNorm normalizes the trailing axes. Neither is
a penalty term — they change the forward computation. Their scale/shift
parameters are created with `decay=False`.

## Label smoothing

`CrossEntropy(label_smoothing=eps)` replaces hard one-hot targets with

$$ t' = (1-\epsilon)\,t + \frac{\epsilon}{C}, $$

which discourages over-confident predictions. `eps` must be in `[0, 1)`.
See [Loss Functions](LOSS_FUNCTIONS.md).

## Other knobs

- `Model.fit(..., early_stopping=...)` and `restore_best_weights=True` stop
  training when validation stops improving and restore the best checkpoint.
- `clipnorm` / `clipvalue` limit gradient magnitude, improving stability.
- Data augmentation helpers live in `numpyforge.data`.

## Honest limitations

- L1/L2 apply only to `decay=True` parameters; biases and norm scales are
  never regularized.
- Coupled weight decay and `compile(l2=...)` are separate mechanisms and can
  double-count if both are set.
- Dropout is inverted dropout; it is a no-op in eval mode, so forgetting
  `model.eval()` (or using `forward(x, training=True)`) changes results.
- Regularization is not applied during `predict`/`evaluate`; only training
  adds the penalty.

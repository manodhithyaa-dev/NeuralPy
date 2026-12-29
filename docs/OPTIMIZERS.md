# Optimizers

Optimizers update `Parameter.data` in place from accumulated gradients. All
optimizers derive from `Optimizer` (`numpyforge/optimizers/base.py`) and store
per-parameter state keyed by the parameter's qualified name, so
`state_dict()` / `load_state_dict()` can be checkpointed.

See also: [Neural Networks](NEURAL_NETWORKS.md), [Loss Functions](LOSS_FUNCTIONS.md),
[Regularization](REGULARIZATION.md), [Backpropagation](BACKPROPAGATION.md),
[Mathematical Foundations](MATHEMATICAL_FOUNDATIONS.md).

## The base class

```python
Optimizer(lr=1e-3, weight_decay=0.0)
```

- `step(target)` validates every gradient shape first, then applies the
  update to each trainable parameter reachable from `target` (a `Module`,
  `Parameter`, or iterable of them). Parameters with `requires_grad=False` or
  `grad is None` are skipped.
- `zero_grad(target)` zeroes the gradients of reachable parameters.
- `state_dict()` / `load_state_dict(state)` serialize and restore optimizer
  state (including `lr` and `weight_decay`).
- `state_slots` reports how many state arrays are allocated per parameter
  (used for memory estimation).
- `_coupled_weight_decay` is `True` for SGD/RMSProp/Adam and `False` for
  AdamW.

**Weight decay only applies to parameters with `decay=True`** (weights, not
biases or normalization scales). Coupled optimizers add
`weight_decay * p.data` to the gradient before the update; AdamW applies it
directly to the parameter (decoupled). See
[Regularization](REGULARIZATION.md).

## SGD

```python
SGD(lr=0.1, momentum=0.0, weight_decay=0.0, dampening=0.0, nesterov=False)
```

Plain SGD with optional momentum and Nesterov acceleration.

Without momentum: `p -= lr * g`.

With momentum, the buffer is initialized to the first gradient, then

$$ v \leftarrow m\,v + (1 - \text{dampening})\,g, \qquad p \leftarrow p - \eta\,v. $$

With `nesterov=True` the update uses the look-ahead gradient

$$ p \leftarrow p - \eta\,(g + m\,v). $$

Constraints: `dampening` in `[0, 1]`; Nesterov requires `momentum > 0` and
`dampening == 0`. `state_slots` is 1 when momentum is used, else 0.

```python
import numpy as np, numpyforge as nf
w = nf.Parameter(np.array([1.0, 2.0]), name="W")
w.grad = np.array([0.1, -0.2])
nf.SGD(lr=0.5, momentum=0.9).step(w)
print(w.data)   # [0.95, 2.1]
```

## RMSProp

```python
RMSProp(lr=0.01, alpha=0.99, eps=1e-8, weight_decay=0.0,
        momentum=0.0, centered=False)
```

$$ s \leftarrow \alpha s + (1-\alpha) g^2, \qquad
   \text{denom} = \sqrt{s} + \epsilon, \qquad p \leftarrow p - \eta\,\frac{g}{\text{denom}}. $$

With `centered=True` a running mean of the gradient is subtracted:

$$ \text{denom} = \sqrt{\max(s - \bar{g}^2,\,0)} + \epsilon, \qquad
   \bar{g} \leftarrow \alpha \bar{g} + (1-\alpha) g. $$

With `momentum > 0` a buffer accumulates the normalized update:
`buf = momentum*buf + g/denom`, then `p -= lr*buf`. `alpha` must be in
`[0, 1)`; `eps` must be positive. `state_slots` counts `square_avg`
(+ `grad_avg` when centered, + `momentum_buffer` when momentum is used).

## Adam

```python
Adam(lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, amsgrad=False)
```

$$ m_t \leftarrow \beta_1 m_{t-1} + (1-\beta_1) g, \qquad
   v_t \leftarrow \beta_2 v_{t-1} + (1-\beta_2) g^2, $$

$$ \hat{m} = \frac{m_t}{1-\beta_1^t}, \qquad \hat{v} = \frac{v_t}{1-\beta_2^t}, \qquad
   p \leftarrow p - \eta\,\frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}. $$

`betas` must be a pair of floats in `[0, 1)`. With `amsgrad=True` the
denominator uses the running maximum of `v`:

$$ \hat{v} \leftarrow \max(\hat{v}_{\text{prev}}, \hat{v}), \qquad
   p \leftarrow p - \eta\,\frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}. $$

Adam uses **coupled** L2 weight decay. `state_slots` is 2, or 3 with AMSGrad.

## AdamW

```python
AdamW(lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, amsgrad=False)
```

Adam with **decoupled** weight decay (Loshchilov & Hutter, 2019). Before the
adaptive step, decay-eligible parameters are shrunk by

$$ p \leftarrow p\,(1 - \eta\,\lambda), $$

and then the ordinary Adam update is applied. The default `weight_decay` is
`0.01`. `_coupled_weight_decay = False`.

## Gradient clipping

```python
compute_grad_norm(parameters, norm_type=2.0) -> float
clip_grad_norm_(parameters, max_norm, norm_type=2.0) -> float
clip_grad_value_(parameters, clip_value) -> None
```

- `compute_grad_norm` returns the p-norm over all gradients (`norm_type` may
  be `1`, `2`, `inf`, ...).
- `clip_grad_norm_` scales all gradients in place so their global norm is at
  most `max_norm` and returns the norm **before** clipping.
- `clip_grad_value_` clips every gradient element into
  `[-clip_value, clip_value]`.

These are wired into `Model.fit` via the `clipnorm` and `clipvalue`
arguments.

## Registry

```python
get_optimizer("adam")          # -> Adam()
list_optimizers()              # ['adam', 'adamw', 'rms_prop', 'rmsprop', 'sgd']
register_optimizer("name", factory)
resolve_optimizer(spec)        # name or Optimizer instance
```

`Model.compile(optimizer=...)` passes strings through `resolve_optimizer`, so
`compile(optimizer="adamw", loss="cross_entropy")` works.

## Honest limitations

- Optimizers read `p.grad`, which **accumulates**; zero gradients before each
  backward pass (the trainer does this per accumulation group).
- Coupled weight decay (SGD/RMSProp/Adam) is L2 regularization added to the
  gradient; it is *not* equivalent to decoupled decay (AdamW) when adaptive
  scaling is involved.
- Weight decay is skipped for parameters with `decay=False` (biases, norm
  scales, embeddings).

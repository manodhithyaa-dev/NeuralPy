# Gradient Validation

NumPyForge has **no autograd**: every backward pass is written by hand. To make
those hand-written gradients trustworthy, `numpyforge/core/gradients.py`
provides finite-difference checkers that compare the analytic gradients against
central differences.

## API

| Function | Purpose |
| --- | --- |
| `numerical_gradient(func, x, eps=1e-6)` | Central-difference gradient of a scalar function of an array. |
| `grad_check_layer(layer, x, grad_output=None, eps=1e-6, rtol=1e-5, atol=1e-7, training=True, seed=0)` | Check a single layer's input and parameter gradients. |
| `grad_check_model(model, x, y, eps=1e-6, rtol=1e-5, atol=1e-7, training=True, max_params=None)` | Check every trainable parameter of a compiled model. |
| `format_grad_check(report)` | Render a report dict as readable text. |

## Report fields

Both checkers return the same dictionary:

| Field | Meaning |
| --- | --- |
| `passed` | `True` iff there are no (non-excluded) failures. |
| `max_abs_error` | Maximum `abs(analytic - numeric)` over all checked values. |
| `max_rel_error` | Maximum relative error over all checked values. |
| `num_checked` | Number of values checked (input elements + trainable parameters). |
| `non_smooth` | Count of non-differentiable points that were detected and excluded. |
| `failures` | List of mismatch dicts (`name`, `index`, `analytic`, `numeric`, `abs_error`, `rel_error`). |

## Central differences and non-smooth points

`_central_difference` perturbs each element by `±eps` and computes the central
difference together with two one-sided differences:

```python
flat_g[i] = (f_plus - f_minus) / (2.0 * eps)
right = (f_plus - f_center) / eps
left  = (f_center - f_minus) / eps
flat_j[i] = abs(right - left)          # "jump"
flat_s[i] = max(abs(right), abs(left)) # "scale"
```

At a smooth point `jump` is `O(eps)` while `scale` is `O(1)`; at a kink (a ReLU
pre-activation crossing zero) `jump` is `O(scale)`. `_compare` marks a value as
a failure only when `abs_err > atol + rtol * |numeric|`; if
`jump > 1e-3 * scale + 1e-12`, the point is counted as `non_smooth` and
excluded instead of reported.

This is the fix for **BUG-007**: a correct ReLU network now passes
`grad_check_model`, while a deliberately wrong gradient still fails.

## Determinism and side-effect freedom

`_capture_state` snapshots every module's RNG `bit_generator.state` and copies
every buffer; `_restore_state` restores them before each finite-difference
evaluation and again at the end. Stochastic layers (Dropout, attention dropout)
therefore use identical masks for every perturbation, and the layer/model is
left unchanged apart from cleared gradient buffers.

## What is checked

* **`grad_check_layer`** — the input gradient (for floating-point inputs;
  integer inputs such as `Embedding` indices are not differentiable and are
  skipped) and every parameter with `requires_grad`. The scalar objective is
  `sum(out * g) + layer.auxiliary_loss()`, so MoE load-balancing gradients are
  included.
* **`grad_check_model`** — every trainable parameter. The objective is
  data loss + total auxiliary loss + regularization (the numeric side uses
  `regularization_loss(add_grads=False)`).

## Usage

```python
import numpy as np
import numpyforge as nf

model = nf.MLP(4, 3, hidden_dims=(8,), loss="cross_entropy", seed=0)
X = np.random.default_rng(0).normal(size=(16, 4))
y = np.random.default_rng(1).integers(0, 3, 16)

report = nf.grad_check_model(model, X, y)
assert report["passed"], nf.format_grad_check(report)
print(report["num_checked"], report["non_smooth"])
```

## Evidence

`audit/evidence/gradient_verification.txt` records 49/49 independent checks
passing — every loss, every layer, and every architecture — with maximum
absolute error ≤ ~9e-9.

## Limitations

* Cost is `O(number of parameters)` forward passes; use `max_params` to guard
  against accidental large runs.
* First-order derivatives only.
* `grad_check_model` requires a compiled model (a loss must be set).
* Non-smooth detection uses a fixed relative threshold (`1e-3 * scale`); a
  pathological point exactly at the boundary could be misclassified.
* `numerical_gradient` requires a floating-point array and rejects non-floats.

## See also

* [NUMERICAL_STABILITY.md](NUMERICAL_STABILITY.md)
* [TEST_COVERAGE.md](TEST_COVERAGE.md)
* [architecture.md](architecture.md)
* [api_reference.md](api_reference.md)

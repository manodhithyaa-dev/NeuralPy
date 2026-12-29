# Adding New Optimizers

Optimizers update `Parameter.data` in place using accumulated `Parameter.grad`.
All built-in optimizers derive from `Optimizer` in
`numpyforge/optimizers/base.py` and register string aliases so models can be
compiled with names like `"adam"` or `"sgd"`.

## 1. The `Optimizer` base class

`Optimizer(lr=1e-3, weight_decay=0.0)` owns `self.lr`, `self.weight_decay`
(validated as non-negative finite), `self.state` — per-parameter state **keyed
by the parameter's stable name** (e.g. `"layers.0.W"` for a `Sequential`'s first
`Dense` weight) — and `_coupled_weight_decay` (class flag, default `True`). When
true, `step()` adds `weight_decay * param.data` to gradients of parameters with
`decay=True` before `_update`; set it `False` (as `AdamW` does) when decay is
decoupled inside `_update`.

`step(target)` accepts a `Module`/`Model`, a single `Parameter`, or an iterable
of modules/parameters/dicts, then: (1) validates all gradient shapes **before
mutating anything** (`ValueError` on mismatch); (2) skips parameters with
`requires_grad=False` or `grad is None`; (3) gets/creates
`state = self.state.setdefault(name, {})` and calls
`self._update(name, param, grad, state)`; (4) re-applies a pruning mask
(`param.apply_mask()`). `zero_grad(target)` zeros reachable gradients.
`state_dict()` returns `{"lr", "weight_decay", "state"}` with copied arrays;
`load_state_dict()` validates types, parameter names, numeric values, scalar
`"step"` and array shapes before replacing `self.state`.

## 2. Implementing `_update(self, name, param, grad, state)`

Required method: update `param.data` in place using `grad` and `state`.
Guidelines from the built-in optimizers:

- **Store state under `state[...]`** with arrays shaped like `param.data`
  (moment buffers, variance estimates). `state` is already the per-parameter
  dict keyed by `name`; do not create extra name maps. Scalar counters like
  `"step"` may be ints; checkpoint validation treats scalar `"step"` specially.
- Initialize arrays lazily on first update (e.g.
  `buf = state.get("momentum_buffer"); if buf is None: ...`) so `state_dict()`
  is empty before the first step and memory accounting reports actual usage.
- Use `self.lr` (schedulers may change it) and respect `param.decay`.
- Validate hyperparameters in `__init__` using `numpyforge.utils.validation`
  (`check_nonnegative_finite`, `check_positive_finite`, etc.) or the base
  module's internal validators.
- Implement `get_config()` returning a JSON-serializable dict of all constructor
  hyperparameters: call `super().get_config()` first, then update with subclass
  fields (see `SGD.get_config()`, `Adam.get_config()`, `RMSProp.get_config()`).
  It is used for optimizer metadata.
- Override `state_slots` to report how many state **arrays** per parameter are
  allocated once training starts (default `0`, stateless like plain SGD);
  `estimate_training_memory` uses it before real state exists. Examples: SGD
  with momentum returns 1, Adam 2 (3 with AMSGrad), RMSProp 1 plus enabled
  options. Scalar counters are not counted as arrays.

## 3. Worked example: `SignSGD`

```python
import numpy as np

from numpyforge import Optimizer, register_optimizer
from numpyforge.utils.validation import check_nonnegative_finite


class SignSGD(Optimizer):
    """SGD using the sign of the (optionally momentum-smoothed) gradient."""

    def __init__(self, lr=1e-3, weight_decay=0.0, momentum=0.0):
        super().__init__(lr=lr, weight_decay=weight_decay)
        momentum = check_nonnegative_finite(momentum, "momentum")
        if momentum >= 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}")
        self.momentum = momentum

    def _update(self, name, param, grad, state):
        update = np.sign(grad)
        if self.momentum > 0.0:
            buf = state.get("momentum_buffer")
            if buf is None:
                buf = update
            else:
                buf = self.momentum * buf + (1.0 - self.momentum) * update
            state["momentum_buffer"] = buf
            update = buf
        param.data -= self.lr * update

    def get_config(self):
        return {**super().get_config(), "momentum": self.momentum}

    @property
    def state_slots(self) -> int:
        return 1 if self.momentum > 0.0 else 0


register_optimizer("sign_sgd", SignSGD)
```

Using and verifying it:

```python
import numpy as np
from numpyforge import Dense, Sequential, get_optimizer, list_optimizers

assert "sign_sgd" in list_optimizers()
opt = get_optimizer("sign_sgd", lr=0.1, momentum=0.9)

rng = np.random.default_rng(0)
X, y = rng.normal(size=(5, 3)), rng.normal(size=(5, 2))
model = Sequential([Dense(3, 2, seed=0)], loss="mse", optimizer=opt)
loss = model.train_step(X, y)
assert np.isfinite(loss)

# State is keyed by parameter name; one momentum array per parameter.
assert set(opt.state) == {"layers.0.W", "layers.0.b"}
assert opt.state["layers.0.W"]["momentum_buffer"].shape == (3, 2)
assert opt.state_slots == 1

snapshot = opt.state_dict()
assert set(snapshot) == {"lr", "weight_decay", "state"}
clone = SignSGD(lr=0.1, momentum=0.9)
clone.load_state_dict(snapshot)
assert np.allclose(clone.state["layers.0.W"]["momentum_buffer"],
                   opt.state["layers.0.W"]["momentum_buffer"])
```

Model parameter names come from `named_parameters()` (shared parameters are
yielded once; names are stable for a given structure). `register_optimizer`
stores the factory under the lowercased, stripped name; `get_optimizer`
normalizes lookups (strip, lowercase, hyphens/spaces to underscores) and raises
`ValueError` listing available names. `resolve_optimizer` accepts a registered
string or an `Optimizer` instance, and `Model.compile(optimizer="sign_sgd", ...)`
resolves the alias if registered before compiling.

## 4. Adding an optimizer to the package

1. Add `numpyforge/optimizers/<name>.py` with the class and module `__all__`.
2. Import it in `numpyforge/optimizers/__init__.py`, add it to `__all__`, and
   call `register_optimizer("<alias>", YourOptimizer)` there (built-ins register
   at import time: `sgd`, `rmsprop`, `rms_prop`, `adam`, `adamw`).
3. Re-export from `numpyforge/__init__.py` and add to top-level `__all__`;
   `tests/test_packaging.py` asserts every subpackage export is available at top
   level.
4. Add tests in `tests/test_losses_optimizers.py` for update math,
   `get_config()`, `state_slots`, `state_dict()`/`load_state_dict()`, registry
   lookup, validation errors and weight decay. Model checkpointing is covered by
   `tests/test_core.py`.

## 5. Serialization caveat for custom optimizers

`Model.save()`/`save_model` write optimizer state under
`opt/<param name>/<field>` and metadata under `__meta__`. The metadata tables in
`numpyforge/core/serialization.py` (`_optimizer_to_meta` /
`_optimizer_from_meta`) recognize only the four built-in classes `SGD`,
`RMSProp`, `Adam`, `AdamW` by class name. Registering a custom optimizer does
**not** extend those tables, so `load_model(path)` will not reconstruct it or
compile the returned model with it. Instead, rebuild/compile the model with your
optimizer and call `model.load(path)` or `load_model_weights(model, path)`,
which validates and restores optimizer state into the configured optimizer; or
extend the hard-coded metadata tables when adding an optimizer to the package
itself. Checkpoint restoration requires stored state keys to name model
parameters and non-`step` arrays to match parameter shapes, so keep state arrays
parameter-shaped and fields numeric. Omit optimizer state with
`include_optimizer=False` on save or `load_optimizer=False` on load.

## 6. Checklist

- [ ] Subclasses `Optimizer`; calls `super().__init__(lr=..., weight_decay=...)`
      and implements `_update(self, name, param, grad, state)` updating
      `param.data` in place.
- [ ] Stores per-parameter state in the provided `state` dict (keyed by
      parameter name) with arrays matching parameter shape.
- [ ] Handles coupled vs decoupled weight decay (`_coupled_weight_decay` /
      `param.decay`); implements `get_config()` and `state_slots`.
- [ ] Registers with `register_optimizer` (exports top-level if built-in); tests
      updates, validation, state save/load, model training.
- [ ] Documents any serialization limitations honestly.

See [CODING_STANDARDS.md](CODING_STANDARDS.md), [TESTING_GUIDE.md](TESTING_GUIDE.md),
[DEBUGGING_GUIDE.md](DEBUGGING_GUIDE.md), [OPTIMIZERS.md](OPTIMIZERS.md), and
[ADDING_NEW_LAYERS.md](ADDING_NEW_LAYERS.md).

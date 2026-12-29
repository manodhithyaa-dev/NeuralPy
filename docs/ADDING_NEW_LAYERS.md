# Adding New Layers

NumPyForge has no autodiff. A layer is a `Module` (or `Layer`, its subclass with
legacy `params`/`grads` views) implementing explicit `forward`/`backward`, owning
`Parameter`/buffers, and verified numerically like the README's `Scale` example.

## 1. The layer contract

- **Automatic registration:** assign `Parameter` objects and child `Module`s as
  attributes (`self.W = Parameter(...)`, `self.norm = LayerNorm(...)`).
  `Module.__setattr__` records them; attribute paths become parameter names such
  as `layers.0.W`. Plain Python lists/dicts do not register modules or
  parameters—use `ModuleList` for ordered children.
- **Buffers:** persistent non-trainable arrays (e.g. running statistics) use
  `self.register_buffer("name", array)`; they appear in `state_dict` and are
  restored by `load_state_dict`.
- **Forward:** `forward(self, x, training=None, **kwargs)`. `Module.__call__`
  passes `training` explicitly. Stochastic or composite layers resolve it via
  `training = self._resolve_training(training)` and pass the bool to children
  (see `Residual`, `TransformerBlock`).
- **Backward:** `backward(self, grad)` receives the loss gradient w.r.t. the
  output and returns the gradient w.r.t. the input. Accumulate parameter
  gradients with `+=` into `p.grad`; do not zero them inside the layer (callers
  zero at the right boundary). Validate shapes and match the input shape.
- **State lifecycle:** cache what `backward` needs during `forward` (e.g.
  `self._x` or `self._cache`), raise `RuntimeError` if `backward` is called
  before `forward`, and clear the cache after `backward` so stale state cannot
  be reused.
- **Validation:** validate constructor arguments and input rank/shape eagerly
  using `numpyforge.utils.validation` helpers (or explicit
  `TypeError`/`ValueError`). For example `Dense` checks the last dimension
  against `n_in`; `BatchNorm` checks the trailing feature axis.
- **RNG:** constructors needing randomness accept `rng=None, seed=None`, use
  `get_rng(seed)`, and store it on `self._rng` so `Module.seed()` can reseed it.

## 2. Worked example: `Scale`

The README (`§11. Custom layers and gradient checking`) defines an element-wise
learnable scale. Below is the same pattern as a `Layer` with a stored feature
count and `get_config()` so it can be serialized if registered:

```python
import numpy as np
from numpyforge import Layer, Parameter
from numpyforge.utils.random import get_rng
from numpyforge.utils.validation import check_positive_int


class Scale(Layer):
    """Element-wise learnable scale: y = x * gamma."""

    def __init__(self, features, seed=None):
        super().__init__()
        self.features = check_positive_int(features, "features")
        rng = get_rng(seed)
        # Assigning a Parameter attribute registers it automatically.
        self.gamma = Parameter(
            rng.normal(loc=1.0, scale=0.01, size=self.features),
            name="gamma", decay=True,
        )
        self._x = None

    def forward(self, x, training=None):
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim < 1 or arr.shape[-1] != self.features:
            raise ValueError(f"Scale expected trailing dim {self.features}, got {arr.shape}")
        self._x = arr
        return arr * self.gamma.data

    def backward(self, grad):
        if self._x is None:
            raise RuntimeError("Scale.backward called before forward")
        grad = np.asarray(grad, dtype=np.float64)
        if grad.shape != self._x.shape:
            raise ValueError(f"Scale grad shape {grad.shape} != {self._x.shape}")
        self.gamma.grad += np.sum(grad * self._x, axis=0)
        dx = grad * self.gamma.data
        self._x = None
        return dx

    def get_config(self):
        return {"features": self.features}
```

Notes:

- `gamma` has shape `(features,)`; the example assumes input `(..., features)`
  where `np.sum(..., axis=0)` matches `gamma`. For arbitrary leading dimensions
  reduce over `tuple(range(grad.ndim - 1))`.
- `Parameter` defaults are `requires_grad=True, decay=True`; pass `decay=False`
  for a normalization-style scale (compare `BatchNorm.gamma`).
- `get_config()` returns a JSON-serializable dict of constructor arguments (no
  seed/rng or arrays; weights live in `state_dict`). For child modules, include
  configs recursively with `layer_to_config` (see `Residual.get_config`).

## 3. Verify gradients before using the layer

Use `grad_check_layer` from `numpyforge` (or `numpyforge.core`):

```python
import numpy as np
from numpyforge import format_grad_check, grad_check_layer

x = np.random.default_rng(0).normal(size=(4, 3))
report = grad_check_layer(Scale(3, seed=0), x)
print(report["passed"], report["max_abs_error"], report["max_rel_error"])
assert report["passed"], format_grad_check(report)
```

`grad_check_layer` checks input and parameter gradients by default (integer
inputs like `Embedding` indices skip the input check). It uses a deterministic
random output gradient unless you pass `grad_output=`, restores RNG/buffer state
so stochastic layers reuse the same mask, and clears gradients on exit. Reports
contain `passed`, `max_abs_error`, `max_rel_error`, `num_checked`, `non_smooth`
and `failures`; ReLU-style kinks are counted in `non_smooth` and excluded from
failures—see [DEBUGGING_GUIDE.md](DEBUGGING_GUIDE.md).

Also verify in a compiled model:

```python
from numpyforge import Dense, ReLU, Sequential, grad_check_model

model = Sequential([
    Dense(3, 8, seed=0), ReLU(), Scale(8, seed=1), Dense(8, 1, seed=2),
])
model.compile(optimizer="adam", loss="mse", l2=1e-3)
report = grad_check_model(model, x, np.ones((4, 1)))
assert report["passed"], format_grad_check(report)
```

## 4. Make the layer serializable

`save_model`/`load_model` and `Sequential.get_config()` rely on layer configs. To
support a **built-in** layer:

1. **Put the class in `numpyforge/layers/`** (e.g. `numpyforge/layers/scale.py`)
   and import it in `numpyforge/layers/__init__.py`, adding it to `__all__`.
2. **Register its class name in `numpyforge/core/serialization.py`** inside
   `_layer_class_map()` by adding `"Scale"` to `names`; it resolves each name
   with `getattr(numpyforge.layers, name)`.
3. **Re-export it from `numpyforge/__init__.py`** and add it to top-level
   `__all__`. `tests/test_packaging.py` requires every subpackage export to be
   available at top level.
4. **Test the round-trip:**

```python
from numpyforge.core.serialization import layer_from_config, layer_to_config

layer = Scale(5, seed=1)
cfg = layer_to_config(layer)
assert cfg["type"] == "Scale" and cfg["features"] == 5
clone = layer_from_config(cfg)
assert isinstance(clone, Scale) and clone.features == 5
```

`layer_from_config` reconstructs `Residual` specially (its constructor takes
child modules); simpler layers instantiate as `cls(**cfg_without_type)`, so
constructor parameter names must match `get_config()` keys. Handle composite
layers explicitly like `Residual` or document that they are not
config-reconstructible. **Limitation:** `layer_from_config` only knows names
hard-coded in `_layer_class_map()` (plus `Residual`). A layer outside
`numpyforge/layers/` works directly and in models, but `load_model` (which
rebuilds via `get_config` → `from_config`) will not know it unless you add it to
that map or rebuild the model and call `model.load(path)` /
`load_model_weights(model, path)` to copy weights.

## 5. Tests to add

- Forward values/shapes vs. manual NumPy; validation errors for bad inputs;
  `grad_check_layer` pass; for stochastic layers verify two seeded instances
  produce identical training-mode outputs/masks.
- `grad_check_model` with the layer in a `Sequential`/architecture.
- `layer_to_config`/`layer_from_config` round-trip; for stateful layers,
  `state_dict`/`load_state_dict` and model save/load.
- Training/eval behavior when `training` matters (e.g. `Dropout`); state
  restoration after `grad_check_layer`.

See [CODING_STANDARDS.md](CODING_STANDARDS.md), [TESTING_GUIDE.md](TESTING_GUIDE.md),
[DEBUGGING_GUIDE.md](DEBUGGING_GUIDE.md), [LAYERS.md](LAYERS.md), and
[ADDING_NEW_OPTIMIZERS.md](ADDING_NEW_OPTIMIZERS.md).

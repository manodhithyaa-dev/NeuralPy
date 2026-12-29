# Coding Standards

These conventions are derived from the existing NumPyForge 1.0.0 source and
test suite. They are intentionally practical: match the surrounding code, keep
numerical behavior verifiable, and preserve the public API and legacy
compatibility contracts.

## Formatting and module conventions

- Start modules with a one-line docstring describing the module, then
  `from __future__ import annotations` (used throughout the package).
- Prefer the standard library and NumPy only. NumPy (`numpy>=1.24`) is the sole
  runtime dependency; `tests/test_packaging.py` enforces this.
- Define `__all__` in each module/subpackage to list its public surface.
  Subpackage `__all__` entries must also be imported and listed in the top-level
  `numpyforge/__init__.py`; packaging tests verify uniqueness, importability and
  top-level availability.
- Use `snake_case` for functions/methods/variables, `CamelCase` for classes, and
  a leading underscore for private helpers (for example `_central_difference`,
  `_layer_class_map`, `_validate_positive_finite`).
- There is **no** configured formatter or linter (no Black, Ruff, Flake8, isort
  or mypy config in `pyproject.toml`). Match the existing style manually; do not
  claim a tool is enforced. If tooling is introduced later, document it
  explicitly.

## Validation and errors

- Use the helpers in `numpyforge/utils/validation.py` where they fit:
  `check_positive_int`, `check_int`, `check_finite_number`,
  `check_nonnegative_finite`, `check_positive_finite`, `check_probability`,
  `check_array`, `check_same_shape` and `check_finite`. They reject booleans
  where integers/reals are expected and produce descriptive messages.
- Validate constructor arguments and input shapes eagerly, raising `TypeError`
  for wrong types and `ValueError` for invalid values or shapes. Examples:
  `Dense` checks the last input dimension; `Conv2D` expects 4-D NHWC input;
  `BatchNorm` checks the trailing feature axis; `Dropout` rejects `p == 1`.
- Use `RuntimeError` for state/lifecycle misuse, e.g. calling `backward` before
  `forward`, using an uncompiled model, or calling `load_model` on an archive
  without metadata.
- **Validate before mutating.** Operations that can fail partway validate all
  inputs first, then commit changes. This pattern appears in
  `Module.load_state_dict`, `Optimizer.step`, `load_model_weights`, checkpoint
  saving/loading and `Model.compile`. Preserve atomicity: a failed load or step
  must not leave an object half-updated.
- Avoid `assert` for user-facing validation; assertions are for tests and
  internal invariants. Do not print from library code—use
  `numpyforge.utils.logging` (`logger`, `get_logger`, `set_log_level`) or return
  values.

## Parameters, modules and buffers

- Subclass `Module` (or `Layer` for network layers; `Layer` is a thin `Module`
  subclass adding legacy `params`/`grads` views).
- Call `super().__init__()` before assigning attributes.
- Register trainable arrays by assigning `Parameter` objects directly as
  attributes: `self.W = Parameter(..., name="W", decay=True)`. Registration is
  automatic through `Module.__setattr__`; names are derived from the attribute
  path. Biases and normalization scales typically use `decay=False`.
- Register child modules by assigning `Module` instances as attributes. Ordered
  collections use `ModuleList`; plain Python lists or dicts do not auto-register
  parameters/modules.
- Register persistent non-trainable arrays (for example BatchNorm running
  statistics) with `self.register_buffer(name, value)`; they appear in
  `state_dict` and are restored with the module.
- Gradients **accumulate** (`p.grad += ...`). Do not reset gradients inside a
  layer's `forward`/`backward`; callers (models, optimizers, `Trainer`, gradient
  checkers) call `zero_grad()` at the right boundaries.
- Preserve in-place update semantics in optimizers: modify `param.data` rather
  than replacing the `Parameter`. Respect `p.requires_grad`; honor `p.decay` for
  weight decay/regularization; let `Optimizer.step` apply `p.apply_mask()` for
  pruning masks.
- Prefer float64 computation for framework math. Convert non-floating inputs to
  float arrays where documented (layers use `np.asarray`/`astype(np.float64)`),
  while preserving integer token inputs for `Embedding` so `grad_check_layer`
  can check parameters only.

## Forward, backward and training mode

- Layer signature: `forward(self, x, training=None, ...)` and
  `backward(self, grad)`. `Module.__call__` forwards `training` explicitly.
- Cache whatever `backward` needs from the most recent `forward` (in a private
  attribute such as `_cache` or `self._x`), validate the incoming gradient
  shape, and clear the cache after use so a second backward without a new
  forward fails loudly instead of using stale state.
- Respect explicit `training` overrides: use
  `training = self._resolve_training(training)` in stochastic or composite
  modules and pass it down to children (see `Residual`, `TransformerBlock`,
  `Sequential`). Modules default to eval mode (`_training = False`); training
  entry points set training mode explicitly where appropriate.
- Do not silently detach or mutate inputs. Return gradient arrays with the same
  shape as the corresponding input/parameter.
- For new layers/optimizers, follow
  [ADDING_NEW_LAYERS.md](ADDING_NEW_LAYERS.md) and
  [ADDING_NEW_OPTIMIZERS.md](ADDING_NEW_OPTIMIZERS.md), and verify with
  `grad_check_layer` / `grad_check_model`.

## Randomness and reproducibility

- Do not use NumPy's legacy global random state or `np.random.seed`. Use:
  - `numpyforge.utils.random.set_seed` / `get_global_rng` for the framework's
    process-wide default generator;
  - `get_rng(seed)` or an explicit `rng=` generator for private streams;
  - constructor `seed=`/`rng=` parameters, and `Module.seed(seed)` to reseed a
    module tree deterministically.
- Stochastic layers such as `Dropout` should store `self._rng` (or `None` to
  fall back to the global generator) and draw through `self.rng` so per-module
  seeding and gradient-check state restoration work. `fit(..., seed=...)` and
  `DataLoader(..., seed=...)` control shuffling.
- Avoid consuming unrelated global RNG state when a module owns a seeded
  generator; determinism tests check this (for example expert/MoE dropout).

## Losses, optimizers and registries

- A loss is callable `loss(pred, y) -> (scalar_loss, grad_pred)`, where
  `grad_pred` is the gradient of the **mean** loss with respect to `pred` and
  has the same shape as `pred`. Subclass `Loss`, implement `get_config()`, and
  register aliases with `register_loss` in `numpyforge/losses/__init__.py`.
- Optimizers subclass `Optimizer`, implement `_update(self, name, param, grad,
  state)` and `get_config()`, store per-parameter state in `state` keyed by
  parameter name, and register with `register_optimizer`. Override `state_slots`
  so memory estimates are accurate.
- Architectures subclass `Architecture`/`Model`, register with
  `register_architecture`, and implement `get_config()` plus `from_config()` for
  save/load reconstruction.
- Registry lookups normalize names (strip/lowercase; optimizers/losses/
  architectures also normalize hyphens/spaces where implemented). Raise
  `ValueError` listing available names for unknown registrations.

## Serialization and configuration

- `get_config()` must return a JSON-serializable dict containing the constructor
  arguments needed to rebuild the object (not trained weights, which live in
  `state_dict`). `layer_to_config` adds `"type": type(layer).__name__`;
  `layer_from_config` instantiates from the `_layer_class_map()` name table in
  `numpyforge/core/serialization.py`.
- Built-in stateful layers should keep buffers/parameters in `state_dict` and
  restore shapes strictly in `load_state_dict`. Model archives are `.npz` files
  with JSON `__meta__` (no pickle); non-`.npz` extensions are rejected.
- New serializable layer classes must be exported from `numpyforge.layers` and
  added to `_layer_class_map()`; composite layers that contain child modules
  reconstruct those configs explicitly (see `Residual` and `TransformerBlock`).
  Document when a custom class cannot round-trip through `load_model`.
- `save_model`/`load_model_weights` validate all compatibility constraints
  (keys, shapes, masks, optimizer class/state) before mutating; keep that
  ordering.

## Documentation and tests

- Use docstrings that state parameters, shapes and behavioral caveats; keep
  comments focused on *why* (numerical stability, compatibility, shape
  conventions) rather than restating code.
- Tests should be deterministic and assert observable contracts, not incidental
  internals or fragile timings. Use fixtures from `tests/conftest.py` and
  `tmp_path` for file I/O. Avoid deprecated NumPy APIs because
  `DeprecationWarning` is an error under pytest.
- Update the matching docs and cross-links when changing APIs, defaults, error
  messages or extension points. See [TESTING_GUIDE.md](TESTING_GUIDE.md),
  [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) and
  [DEBUGGING_GUIDE.md](DEBUGGING_GUIDE.md).

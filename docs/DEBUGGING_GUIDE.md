# Debugging Guide

Diagnostics built into NumPyForge 1.0.0: finite-difference gradient checking,
profiling, memory tracking, common error messages, and bug reproduction.
Grounded in the source at this version.

## 1. Gradient checking

There is no autodiff engine, so backward passes are verified against central
finite differences in `numpyforge/core/gradients.py` (re-exported from
`numpyforge` and `numpyforge.core`):

```python
numerical_gradient(func, x, eps=1e-6) -> np.ndarray
grad_check_layer(layer, x, grad_output=None, eps=1e-6, rtol=1e-5, atol=1e-7,
                 training=True, seed=0) -> dict
grad_check_model(model, x, y, eps=1e-6, rtol=1e-5, atol=1e-7,
                 training=True, max_params=None) -> dict
format_grad_check(report) -> str
```

Both checkers return `{"passed": bool, "max_abs_error": float,
"max_rel_error": float, "num_checked": int, "non_smooth": int,
"failures": [...]}`. Failure entries carry `name`, `index`, `analytic`,
`numeric`, `abs_error`, `rel_error`.

### `non_smooth` and ReLU kinks

For each scalar input/parameter element the checker computes forward and
backward finite differences and their difference `jump = |right - left|` and
magnitude `scale = max(|right|, |left|)`. At a smooth point `jump` is `O(eps)`
while `scale` is `O(1)`; crossing a kink (for example a ReLU whose
pre-activation crosses zero) makes `jump` comparable to `scale`. If an element
fails the tolerance test but `jump > 1e-3 * scale + 1e-12`, it is counted in
`non_smooth` and excluded from `failures` instead of causing a false failure. A
ReLU model can therefore report `passed=True` with `non_smooth >= 1` (see
`tests/test_remediation_regressions.py::TestBug007GradientCheckKink`). A
genuinely wrong gradient at smooth points is still reported; if skips look
suspiciously high, re-check with a smooth activation (e.g. `tanh`) or perturb
inputs away from zero.

`format_grad_check(report)` renders a `PASSED`/`FAILED` summary with checked
count, max absolute/relative errors, `(N non-smooth point(s) skipped)` when
nonzero, up to five failures, and a count of remaining mismatches.

### Checker behavior

`grad_check_layer` checks input gradients when `x` is floating-point; integer
inputs (such as `Embedding` indices) are not differentiable, so only parameter
gradients are checked. It uses `grad_output` if supplied (shape mismatch raises
`ValueError`), otherwise a deterministic standard-normal probe from
`np.random.default_rng(seed)`. It defaults to `training=True`, snapshots/restores
RNG states and buffer copies around every finite-difference forward (so Dropout
uses the same mask each time), includes `layer.auxiliary_loss()` in the
objective, and clears gradients on exit. `num_checked` is input size (if
floating) plus trainable parameter elements.

`grad_check_model` requires a compiled model (otherwise raises `RuntimeError:
grad_check_model requires a compiled model (loss must be set)`). It checks all
trainable parameter elements of data loss + total auxiliary loss + configured
L1/L2 regularization. `max_params` is a guard, not a sampler: if total trainable
elements exceed it, it raises `ValueError: model has N trainable parameters,
exceeding max_params=...`. RNG/buffers are restored and gradients zeroed on
exit. Cost is `O(parameter elements)` forward passes, so pass small slices for
large models. For classification losses use valid targets (integer labels or
soft targets for `CrossEntropy`; labels/`[0, 1]` for `BinaryCrossEntropy`).
`numerical_gradient` requires floating-point `x` and positive `eps`; it returns
the central-difference gradient of scalar `func(x)` and restores each perturbed
element in place.

## 2. Profiler

`numpyforge.profiling.Profiler(model)` (non-`None` model required) measures
latency:

| Method (defaults) | Returns |
| --- | --- |
| `profile_forward(x, training=False, repeats=10, warmup=1)` | `TimingResult` |
| `profile_inference(x, batch_size=None, repeats=10, warmup=1)` | `TimingResult` |
| `profile_backward(x, y=None, repeats=5, warmup=1)` | `TimingResult` |
| `profile_training_step(x, y=None, repeats=5, warmup=1)` | `TimingResult` |
| `profile_layers(x, training=False, repeats=5, warmup=1)` | `list[LayerProfile]` |
| `report(x, y=None, repeats=5, warmup=1, batch_size=None, include_layers=False, include_training=True)` | `dict` |

`TimingResult` fields: `name`, `repeats`, `mean_ms`, `median_ms`, `min_ms`,
`max_ms`, `std_ms`, `total_s`, `samples`, `per_sample_ms`, `samples_per_second`,
`extra`; `to_dict()` converts for reports. `LayerProfile` has `name`,
`layer_type`, `output_shape`, `params`, `timing`; `format_layer_profiles(profiles)`
renders a text table.

Caveats: `profile_layers` requires `model.layers` to be a top-level `ModuleList`
(`Sequential`, MLP, CNN classifiers); otherwise it raises `ValueError: <Model>
is not a sequential 'layers' model; ...`, which `Profiler.report(...,
include_layers=True)` captures as `report["layers"] == {"error": "..."}`.
Per-layer timing excludes Python loop overhead between layers, so layer times
need not sum to end-to-end time. Benchmark helpers snapshot/restore parameters,
buffers and optimizer state in `finally` blocks, but **RNG state is not
restored**, so dropout/VAE noise advances; `profile_backward` leaves parameter
gradients populated from the last measured pass. Example:
`format_layer_profiles(Profiler(model).profile_layers(X, repeats=5))`.

## 3. Memory tracking and accounting

`MemoryTracker` is a `tracemalloc` context manager taking **no constructor
arguments**: use `with MemoryTracker() as tracker: out = model.predict(X)` and
read `tracker.delta_bytes`, `tracker.delta_peak_bytes` or
`tracker.to_dict()["delta_peak_mb"]`. After exit, `before_bytes`,
`current_bytes`, `peak_bytes`, `delta_bytes` and `delta_peak_bytes` are set;
`to_dict()` adds `delta_mb` and `delta_peak_mb`. Set `tracker.enabled = False`
to disable. If `tracemalloc` was already tracing, the tracker resets the peak
rather than starting/stopping tracing. Passing arguments raises `TypeError:
MemoryTracker() takes no arguments`.

Static helpers in `numpyforge.profiling`: `parameter_memory(model,
trainable_only=False, itemsize=None)` returns `{"total_bytes", "total_mb",
"by_parameter"}` (`itemsize` overrides storage width, e.g. 1 for 8-bit
estimates); `buffer_memory(model)` returns `total_bytes`/`total_mb`/`by_buffer`;
`gradient_memory(model, itemsize=None)` returns total gradient bytes;
`optimizer_state_memory(optimizer)` returns actual allocated state bytes (empty
before the first step); `estimate_training_memory(model, optimizer_slots=None,
itemsize=None)` sums parameters + buffers + gradients + optimizer state, using
actual state bytes when present or `trainable bytes * slots` where slots come
from `optimizer.state_slots` (falling back to 2) or an explicit
`optimizer_slots`. It **excludes forward/backward activation memory, temporaries
and Python overhead**—use `MemoryTracker` for empirical process measurement.

## 4. Common error messages

| Error | Cause and fix |
| --- | --- |
| `ModuleNotFoundError: No module named 'numpyforge'` | Run from repo root or install editable: `.venv/bin/python -m pip install -e ".[dev]"`. |
| `RuntimeError: <Model> has no loss configured. Call model.compile(...) first.` (or optimizer) | Compile the model or pass `loss=`/`optimizer=` to the constructor. |
| `RuntimeError: grad_check_model requires a compiled model (loss must be set)` | Compile before `grad_check_model`. |
| `ValueError: Unknown optimizer 'x'. Available: [...]` (also loss/architecture/activation) | Check registered names/aliases (`list_optimizers`, `list_losses`, `list_architectures`); register custom entries first. |
| `ValueError: Unknown layer type 'Scale'. Known: [...]` | Class is not in `_layer_class_map()` in `core/serialization.py`. See [ADDING_NEW_LAYERS.md](ADDING_NEW_LAYERS.md). |
| `RuntimeError: <Layer>.backward called before forward` | No preceding `forward`, or the cache was cleared by an earlier `backward`. Run a fresh forward. |
| `ValueError: Dense expected last dimension 4, got input shape ...` | Input shape mismatch: `Dense` acts on the last axis, `Conv2D` is NHWC, `BatchNorm` expects trailing `C`. |
| `ValueError: state_dict mismatch (missing keys: [...]; unexpected keys: [...])` | Strict load into a differently structured model; use a matching architecture or `strict=False`. |
| `ValueError: Checkpoint optimizer is 'Adam' but the model uses 'SGD'...` | Load with a matching optimizer or pass `load_optimizer=False`. |
| `TypeError: MemoryTracker() takes no arguments` | Use `MemoryTracker()`; set `tracker.enabled = False` if needed. |
| `ValueError: model has N trainable parameters, exceeding max_params=M` | Raise `max_params` or check a smaller model/slice. |
| `FloatingPointError: <array> contains NaN or infinite values` | Raised by `check_finite` or non-finite inputs/learning rates; check data and reduce `lr` if training diverges. |

Many constructors raise explicit `TypeError`/`ValueError` (e.g. `Dense` rejects
`n_in <= 0`, `Dropout` rejects `p == 1`, `SGD` rejects negative `lr`); read the
full message.

## 5. Reproducing and isolating bugs

A minimal repro is a small seeded `Sequential`, `model.compile(...)`, then
`grad_check_model(...)` printed with `format_grad_check(report)`. Steps that isolate issues quickly:

1. **Fix randomness:** pass constructor `seed=`/`rng=`, call `model.seed(seed)`
   if you built layers manually, use `np.random.default_rng(seed)` for data, and
   pass `seed=` to `model.fit`.
2. **Check gradients at the smallest unit:** run `grad_check_layer` on the
   suspect layer, then `grad_check_model` on the model; compare `training=True`
   and `training=False` when Dropout/BatchNorm behavior matters, and remember
   the `non_smooth` kink exclusion for ReLU/LeakyReLU/GELU.
3. **Check lifecycle and state:** confirm `model.compile(...)` ran, inspect
   `state_dict()` keys/shapes, test `type(model).from_config(model.get_config())`,
   and test save/load with a temp path. Failed loads are atomic; inspect archive
   keys with `np.load(path).files` if a model seems partially updated.
4. **Compare against a manual NumPy reference:** compute a layer's forward and
   gradients by hand and compare with `np.allclose`; for stochastic layers
   compare two identically seeded instances in the same mode.
5. **Measure performance/memory** instead of guessing: `Profiler`,
   `parameter_memory`/`optimizer_state_memory`, and `MemoryTracker`. Benchmarks
   restore model state but not RNG state.
6. **Turn the repro into a test** in the matching `tests/test_*.py` or
   regression suite (see [TESTING_GUIDE.md](TESTING_GUIDE.md)); run
   `.venv/bin/python -m pytest -q`. History lives in `audit/` reports and the
   regression modules `tests/test_audit_regressions.py`,
   `tests/test_remediation_regressions.py` and
   `tests/test_integration_remediation.py`.

Related background: [docs/GRADIENT_VALIDATION.md](GRADIENT_VALIDATION.md),
[docs/architecture.md](architecture.md), [docs/FAQ.md](FAQ.md),
[docs/TESTING_GUIDE.md](TESTING_GUIDE.md) and
[CONTRIBUTING.md](../CONTRIBUTING.md).

# Profiling and Benchmarking

`numpyforge.profiling` provides wall-clock timing helpers, per-layer profiling,
parameter/optimizer memory accounting and `tracemalloc`-based tracking.
Repository benchmark scripts live in `benchmarks/` and write JSON reports under
`benchmarks/results/`; they were run locally, and machine-specific numbers are
discussed in [docs/benchmarks.md](benchmarks.md) rather than repeated here.

See also: [Training Guide](TRAINING_GUIDE.md), [Parallel Processing](PARALLEL_PROCESSING.md),
[Optimizers](OPTIMIZERS.md), [Checkpoints and Serialization](CHECKPOINTS_AND_SERIALIZATION.md),
[User Guides](guides.md).

## Low-level timing

```python
from numpyforge.profiling import (
    TimingResult, time_function,
    benchmark_forward, benchmark_inference,
    benchmark_forward_backward, benchmark_training_step, benchmark_model,
    snapshot_model_state, restore_model_state,
)

result = time_function(fn, repeats=5, warmup=1, name="call", samples=None)
```

`time_function` runs `warmup` untimed calls, then `repeats` timed calls with
`time.perf_counter()`, and returns a `TimingResult` dataclass. Fields:
`name`, `repeats`, `mean_ms`, `median_ms`, `min_ms`, `max_ms`, `std_ms`,
`total_s`, `samples`, `per_sample_ms`, `samples_per_second`, `extra`; use
`.to_dict()` for a plain dictionary. When `samples` is given, `per_sample_ms`
and `samples_per_second` are filled.

The model-level helpers wrap `time_function`:

| Function (defaults) | What is timed |
| --- | --- |
| `benchmark_forward(model, x, training=False, repeats=10, warmup=1)` | `model.forward(x, training=training)`. |
| `benchmark_inference(model, x, batch_size=None, repeats=10, warmup=1)` | Eval-mode `model.predict(x, batch_size=batch_size)`; weights are not mutated. |
| `benchmark_forward_backward(model, x, y=None, repeats=5, warmup=1)` | `model.loss_and_gradients(X, Y, training=True)` with no optimizer step. `y` is required unless the model is self-supervised. |
| `benchmark_training_step(model, x, y=None, repeats=5, warmup=1)` | Full `model.train_step(X, Y)` (forward + backward + optimizer step). |
| `benchmark_model(model, x, y=None, repeats=5, warmup=1, batch_size=None)` | Dict with `model`, `params`, `trainable_params`, `memory_bytes`, `forward`, `inference`, and — when `y` is supplied or the model is self-supervised and compiled — `forward_backward` and `training_step`. |

`benchmark_forward_backward` and `benchmark_training_step` snapshot and restore
parameters, buffers and optimizer state via `snapshot_model_state(model)` /
`restore_model_state(model, snapshot)`.

## `Profiler`

```python
Profiler(model)
```

- `profile_layers(x, training=False, repeats=5, warmup=1) -> list[LayerProfile]`
  times each layer of a sequential model (requires `model.layers` to be a
  `ModuleList`). Each layer is timed on the input captured during one probe
  pass; registered buffers such as BatchNorm running statistics are restored
  afterwards. Per-layer timings exclude the Python loop between layers, so
  they need not sum exactly to end-to-end forward time.
- `profile_forward(x, training=False, repeats=10, warmup=1)`
- `profile_inference(x, batch_size=None, repeats=10, warmup=1)`
- `profile_backward(x, y=None, repeats=5, warmup=1)` — forward + loss +
  backward; weights/buffers/optimizer restored, gradients left populated.
- `profile_training_step(x, y=None, repeats=5, warmup=1)`
- `report(x, y=None, repeats=5, warmup=1, batch_size=None,
  include_layers=False, include_training=True)` — collects parameter counts,
  `parameter_memory`, `estimate_training_memory`, forward/inference timings,
  and optionally `forward_backward`/`training_step` (only when `y` is given,
  the model is compiled, and `include_training=True`) and per-layer entries.
  If per-layer profiling is requested for a non-sequential model the report
  stores `{"error": ...}` instead of failing.

`LayerProfile` fields are `name`, `layer_type`, `output_shape`, `params` and
`timing` (a `TimingResult`), with `.to_dict()`. `format_layer_profiles(profiles)`
renders a text table of layer name, type, output shape, parameter count and
mean milliseconds.

## Memory accounting

```python
from numpyforge.profiling import (
    parameter_memory, buffer_memory, gradient_memory,
    optimizer_state_memory, estimate_training_memory, MemoryTracker,
)
```

- `parameter_memory(model, trainable_only=False, itemsize=None)` returns
  `{"total_bytes", "total_mb", "by_parameter"}`. `itemsize` overrides the
  element size (for example to estimate a lower-precision dtype).
- `buffer_memory(model)` returns the same shape dict for registered buffers
  (`by_buffer`).
- `gradient_memory(model, itemsize=None)` returns an integer byte count for
  one gradient array per parameter.
- `optimizer_state_memory(optimizer)` returns `{"total_bytes", "total_mb",
  "by_parameter"}` for actual optimizer state arrays; it is empty before the
  optimizer's first step.
- `estimate_training_memory(model, optimizer_slots=None, itemsize=None)`
  returns a lower-bound training memory dict: `parameter_bytes`,
  `trainable_parameter_bytes`, `buffer_bytes`, `gradient_bytes`,
  `optimizer_state_bytes`, `optimizer_bytes_source`, `total_bytes`, `total_mb`
  and `notes`. Optimizer slots are taken from `model.optimizer.state_slots`
  when `optimizer_slots` is `None`: Adam/AdamW report 2 (3 with AMSGrad),
  SGD with momentum 1, and **plain SGD reports 0 optimizer bytes**; if no
  optimizer is attached the fallback is 2. If the optimizer already holds real
  state arrays, their actual size is used and `optimizer_bytes_source` is
  `"actual"`. **Not included:** forward/backward activation arrays (depends on
  batch size and architecture), temporary arrays and Python object overhead.
- `MemoryTracker()` is a context manager around `tracemalloc` exposing
  `before_bytes`, `current_bytes`, `peak_bytes`, `delta_bytes`,
  `delta_peak_bytes` and `.to_dict()`.

```python
import numpy as np
import numpyforge as nf
from numpyforge.profiling import (
    Profiler, benchmark_model, parameter_memory,
    estimate_training_memory, MemoryTracker, format_layer_profiles,
)

rng = np.random.default_rng(0)
X = rng.normal(size=(64, 4))
y = rng.normal(size=(64, 1))

model = nf.Sequential(
    [nf.Dense(4, 16), nf.ReLU(), nf.Dense(16, 1)],
    loss="mse", optimizer="adam",
)
print(parameter_memory(model)["total_bytes"] > 0)
est = estimate_training_memory(model)
print(est["optimizer_bytes_source"])
# True
# estimated(2 slots per trainable param)

report = benchmark_model(model, X, y, repeats=2, warmup=1)
print(sorted(report.keys()))
# ['forward', 'forward_backward', 'inference', 'memory_bytes',
#  'model', 'params', 'trainable_params', 'training_step']

table = format_layer_profiles(Profiler(model).profile_layers(X, repeats=2))
print(table.splitlines()[0].split()[0])   # Layer

with MemoryTracker() as tracker:
    _ = model.predict(X)
print(tracker.peak_bytes >= 0)            # True
```

## Reproducing repository benchmarks

The scripts in `benchmarks/` (`bench_moe.py`, `bench_parallel.py`,
`bench_pytorch_baseline.py`, `run_all.py`) write JSON files under
`benchmarks/results/` (for example `all_benchmarks.json`) and print summary
tables; see `benchmarks/common.py` for the entry-point instructions. They were
run locally. Results depend on CPU, NumPy/BLAS build and thread settings —
do not treat them as hardcoded guarantees. This documentation does not invent
benchmark numbers; run the scripts on your own machine.

## Limitations

- `Profiler.profile_layers` only supports models whose `layers` attribute is a
  `ModuleList`; for other models use the end-to-end profile methods.
- Profiling/benchmark helpers restore parameter/buffer/optimizer state but
  **do not restore RNG streams**: dropout, VAE sampling and denoising noise
  advance the RNG during warmup and measured calls. Use fixed seeds outside
  the timed region if you need repeatable training runs.
- `estimate_training_memory` is a state-only lower bound; peak memory during a
  real forward/backward pass can be much larger. Plain SGD's reported
  optimizer bytes are legitimately 0.
- `TimingResult` values are wall-clock measurements and vary with machine load;
  no FLOP counting is performed.
- `MemoryTracker` measures traced Python/NumPy allocations only while its
  context is active and adds `tracemalloc` overhead.

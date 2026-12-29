# Advanced Features

This guide collects the features that go beyond basic model building and
training: custom modules, mixture-of-experts models, parallel execution,
pruning, simulated quantization, profiling, and resumable checkpoints. Each
section links to the detailed reference for API options and edge cases.

> **Design honesty first.** NeuralPy is CPU-only, uses hand-written backward
> passes (no autograd), keeps parameters in dense NumPy arrays, and has no
> mixed precision. Pruning and quantization change weights or masks, but do not
> reduce memory or speed up kernels. See [Known limitations](KNOWN_LIMITATIONS.md).

All examples assume `import numpy as np` and `import neuralpy as nf`.

---

## 1. Custom modules and layers

Subclass `Module` (or `Layer`) and assign `Parameter` / child `Module`
attributes directly. Implement `forward(self, x, training=None)` and
`backward(self, grad)`, returning the input gradient and accumulating
parameter gradients with `+=`.

```python
import numpy as np
import neuralpy as nf
from neuralpy import Parameter, Module

class Scale(Module):
    def __init__(self, features, seed=0):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.gamma = Parameter(
            rng.normal(1.0, 0.01, size=features), name="gamma"
        )
        self._x = None

    def forward(self, x, training=None):
        self._x = np.asarray(x, dtype=np.float64)
        return self._x * self.gamma.data

    def backward(self, grad):
        if self._x is None:
            raise RuntimeError("Scale.backward called before forward")
        self.gamma.grad += np.sum(grad * self._x, axis=0)
        dx = grad * self.gamma.data
        self._x = None
        return dx

layer = Scale(3)
x = np.random.default_rng(0).normal(size=(4, 3))
report = nf.grad_check_layer(layer, x)
assert report["passed"], nf.format_grad_check(report)
print(report["passed"], report["num_checked"])
```

Observed output:

```text
True 15
```

Key rules:

- Use `self.register_buffer("name", array)` for persistent non-trainable state.
- Store lists of child modules in `nf.ModuleList`, not a plain Python list.
- Accept `rng=None, seed=None` in random layers and store the generator on
  `self._rng` so `model.seed(...)` can reseed it.
- Clear cached activation state after `backward` and validate input shapes.
- Verify new `backward` implementations with `grad_check_layer` /
  `grad_check_model` before training.

Deep dives: [Adding New Layers](ADDING_NEW_LAYERS.md),
[Gradient Validation](GRADIENT_VALIDATION.md),
[Adding New Optimizers](ADDING_NEW_OPTIMIZERS.md).

---

## 2. Mixture-of-Experts models

NeuralPy ships standalone MoE building blocks in `neuralpy.moe` and ready-made
models in `neuralpy.architectures`. `SparseMoE` uses top-k routing with sparse
dispatch: only selected experts run for each token. All expert parameters stay
allocated, so sparse dispatch saves compute, not memory.

```python
import numpy as np
import neuralpy as nf

rng = np.random.default_rng(0)
centers = rng.normal(scale=2.0, size=(4, 6))
labels = rng.integers(0, 4, size=320)
X = centers[labels] + rng.normal(scale=0.8, size=(320, 6))

model = nf.SparseMoE(
    input_dim=6,
    output_dim=4,
    num_experts=3,
    hidden_dims=(24,),
    top_k=2,
    model_dim=16,
    aux_loss_weight=0.01,
    loss="cross_entropy",
    optimizer="adam",
    lr=0.01,
    metrics=["accuracy"],
    seed=0,
)
model.fit(X[:240], labels[:240], epochs=12, batch_size=32, verbose=0, seed=0)
metrics = model.evaluate(X[240:], labels[240:], return_metrics=True)
_ = model.predict(X[240:])
stats = model.routing_stats()
print(round(metrics["accuracy"], 2),
      round(metrics["aux_loss"], 4),
      stats["expert_counts"].tolist())
```

Observed output (12 epochs, seed 0; counts vary slightly across platforms):

```text
0.97 0.0107 [69, 37, 54]
```

- `metrics["loss"]` is data loss plus the load-balancing auxiliary loss;
  `aux_loss` is reported separately.
- `routing_stats()` is populated after a forward pass (`predict`, `evaluate`,
  or calling the layer). It includes `expert_counts`, `expert_fractions`,
  `entropy`, `confidence`, `imbalance`, `indices`, `gates`, and more.
- `DenseMoE` runs all experts with soft routing and has zero routing auxiliary
  loss. `Top1MoE`, `Top2MoE`, `ResidualMoE`, `HierarchicalMoE`, and `CNNMoE`
  are convenience or alternative layouts.
- Use `MoELayer` directly inside custom models. It accepts 2-D
  `(tokens, features)` and 3-D `(batch, tokens, features)` inputs.

Deep dives: [MoE Guide](MOE_GUIDE.md), [API reference](api_reference.md).

---

## 3. Parallel execution

`neuralpy.parallel` provides sequential, thread, and process backends plus
three high-level helpers. Backends preserve input order and are context
managers. Process pools use the **spawn** start method, so models and worker
functions must be importable and picklable; thread replicas require models to
be deep-copyable.

### Data-parallel training and parallel inference

```python
import numpy as np
import neuralpy as nf
from neuralpy.parallel import DataParallelRunner, InferenceParallel

rng = np.random.default_rng(0)
X = rng.normal(size=(240, 8))
y = (X[:, 0] - X[:, 1] > 0).astype(int)

model = nf.MLP(8, 2, hidden_dims=(32,), loss="cross_entropy",
               optimizer="adam", lr=0.01, metrics=["accuracy"], seed=0)

with DataParallelRunner(model, num_workers=2, backend="thread") as runner:
    history = model.fit(
        X[:180], y[:180], epochs=3, batch_size=32,
        val=(X[180:220], y[180:220]), parallel=runner, verbose=0, seed=0,
    )

with InferenceParallel(model, num_workers=2, backend="thread") as parallel:
    preds = parallel.predict(X[220:])
print(len(history), preds.shape)
```

Observed output:

```text
3 (20, 2)
```

- `DataParallelRunner` splits each batch across replica workers and accumulates
  sample-weighted gradients into the master model. The optimizer steps once on
  the master.
- `InferenceParallel` synchronizes master weights to replicas before every call
  and returns predictions in original sample order.
- Use `model.fit(..., parallel=runner)` (or `runner.fit(...)`) to train.
- Parity with single-process training is only guaranteed for deterministic,
  sample-decomposable objectives. BatchNorm running statistics, stochastic
  layers, and MoE auxiliary losses are not synchronized back from replicas.

### Expert-parallel MoE

`ExpertParallelExecutor` dispatches tokens assigned to each expert across
workers. It supports sparse top-k routing only.

```python
import numpy as np
import neuralpy as nf
from neuralpy.parallel import ExpertParallelExecutor

rng = np.random.default_rng(0)
centers = rng.normal(scale=2.0, size=(4, 6))
labels = rng.integers(0, 4, size=240)
X = centers[labels] + rng.normal(scale=0.8, size=(240, 6))

with ExpertParallelExecutor(num_workers=2, backend="thread") as executor:
    moe = nf.SparseMoE(
        6, 4, num_experts=3, top_k=2, hidden_dims=(24,), model_dim=16,
        expert_parallel=executor, loss="cross_entropy",
        optimizer="adam", lr=0.01, metrics=["accuracy"], seed=0,
    )
    moe.fit(X[:200], labels[:200], epochs=5, batch_size=32, verbose=0, seed=0)
    metrics = moe.evaluate(X[200:], labels[200:], return_metrics=True)
print(round(metrics["accuracy"], 2))
```

Observed output (5 epochs, seed 0):

```text
0.95
```

Process-mode caveats: expert buffer updates are not copied back from workers,
and backward can be called only once per forward cache. Prefer the thread
backend unless per-expert work is large.

Deep dives: [Parallel Processing](PARALLEL_PROCESSING.md),
[Thread Safety](THREAD_SAFETY.md), [Benchmarks](benchmarks.md).

---

## 4. Mask-based pruning

Pruning attaches a boolean mask to trainable weight `Parameter`s, zeros masked
weights, and re-applies the mask after every optimizer step. Masks persist in
saved models. Shapes and dense storage do not shrink, so pruning does **not**
make training or inference faster.

```python
import numpy as np
import neuralpy as nf
from neuralpy.utils import pruning_statistics

rng = np.random.default_rng(0)
X = rng.normal(size=(240, 12))
W = rng.normal(scale=0.5, size=(12, 2))
y = X @ W + 0.05 * rng.normal(size=(240, 2))

model = nf.MLP(12, 2, hidden_dims=(32, 16), loss="mse",
               optimizer="adam", lr=0.01, seed=0)
model.fit(X[:200], y[:200], epochs=8, batch_size=32, verbose=0, seed=0)

stats = model.prune(0.5)                 # 50% per weight matrix
stats = pruning_statistics(model)
print(round(stats["mask_sparsity"], 2),
      round(stats["parameter_sparsity"], 2),
      stats["masked_parameters"])
```

Observed output:

```text
0.5 0.47 3
```

- Biases are skipped by default (`include_bias=False`).
- `dim=None` prunes individual elements by magnitude. `dim=<int>` performs
  structured pruning of slices along that axis, ranked by L2 norm.
- `accumulate=True` (default) intersects masks and never unprunes.
- `clear_parameter_mask(param)` removes the mask but does not restore weights
  that were zeroed.
- `model.prune(...)`, `prune_model(...)`, and `apply_pruning(...)` are
  equivalent entry points.

---

## 5. Simulated (fake) quantization

`quantize_model` performs fake weight-only quantization: it quantizes weights,
dequantizes them back to floats, and writes the float values over the
parameters. Arrays stay floating-point, inference kernels are unchanged, and
there is no memory or speed benefit. Use `quantize_tensor` when you need actual
integer codes and scale/zero-point metadata for analysis.

```python
import numpy as np
import neuralpy as nf
from neuralpy.utils import (
    estimate_quantized_size, quantize_model, quantize_tensor, dequantize,
)

rng = np.random.default_rng(0)
X = rng.normal(size=(240, 8))
y = (X[:, 0] > 0).astype(int)

model = nf.MLP(8, 2, hidden_dims=(32,), loss="cross_entropy",
               optimizer="adam", lr=0.01, seed=0)
model.fit(X[:200], y[:200], epochs=5, batch_size=32, verbose=0, seed=0)

estimate = estimate_quantized_size(model, bits=8, per_channel=True)
report = quantize_model(model, bits=8, per_channel=True, symmetric=False)
q_values, meta = quantize_tensor(model.layers[0].W.data, bits=8, axis=0)
restored = dequantize(meta["q"], meta["scale"], meta["zero_point"])
print(round(estimate["estimated_compression_ratio"], 2),
      report["num_parameters"],
      meta["q"].dtype,
      restored.shape)
```

Observed output:

```text
4.32 2 uint8 (8, 32)
```

- `estimate_quantized_size` is only an analytical model of packed size; it
  does not change the model or describe the `.npz` archive size.
- `quantize_model` quantizes trainable parameters with `ndim >= 2` by default;
  `include_bias=True` also quantizes biases (all trainable parameters).
- `per_channel=True` quantizes along the last axis; `per_channel=False` uses
  per-tensor scaling.
- `quantize_tensor` supports 2–16 bits, per-tensor or per-axis scaling, and
  asymmetric or symmetric quantization.

---

## 6. Profiling, memory accounting, and benchmarking

`neuralpy.profiling` provides timing helpers, per-layer profiles, memory
accounting, and `MemoryTracker` (a `tracemalloc` context manager taking **no
constructor arguments**).

```python
import numpy as np
import neuralpy as nf
from neuralpy.profiling import (
    Profiler, benchmark_model, format_layer_profiles,
    parameter_memory, estimate_training_memory, MemoryTracker,
)

rng = np.random.default_rng(0)
X = rng.normal(size=(160, 8))
y = (X[:, 0] > 0).astype(int)

model = nf.MLP(8, 2, hidden_dims=(32, 16), loss="cross_entropy",
               optimizer="adam", lr=0.01, seed=0)
model.fit(X[:120], y[:120], epochs=3, batch_size=32, verbose=0, seed=0)

bench = benchmark_model(model, X[120:], y[120:], repeats=2, warmup=1)
print("inference" in bench,
      bench["inference"]["repeats"],
      parameter_memory(model)["total_bytes"] > 0,
      estimate_training_memory(model)["total_bytes"] > 0)

profiler = Profiler(model)
report = profiler.report(X[120:], y[120:], repeats=2, warmup=1,
                         include_layers=True)
print(len(report["layers"]), isinstance(report["layers"], list))

with MemoryTracker() as tracker:
    _ = model.predict(X[120:])
print(tracker.delta_peak_bytes >= 0)
```

Observed output:

```text
True 2 True True
5 True
True
```

- `benchmark_forward` and `benchmark_inference` default to `repeats=10,
  warmup=1`; `benchmark_forward_backward`, `benchmark_training_step`, and
  `benchmark_model` default to `repeats=5, warmup=1`.
- Training benchmarks snapshot and restore parameters, buffers, and optimizer
  state in a `finally` block, but do **not** restore RNG state.
- `Profiler.profile_layers` and `include_layers=True` work when `model.layers`
  is a top-level `ModuleList` (`Sequential`, `MLP`, CNN classifiers). Other
  architectures get an error entry instead of raising from `report`.
- `estimate_training_memory` uses actual allocated optimizer state when
  available; otherwise it estimates from `optimizer.state_slots` (plain SGD
  without momentum: 0; Adam: 2; Adam with AMSGrad: 3). Activations and Python
  overhead are excluded.

Deep dives: [Profiling and Benchmarking](PROFILING_AND_BENCHMARKING.md),
[Debugging Guide](DEBUGGING_GUIDE.md), [Benchmarks](benchmarks.md).

---

## 7. Resumable training checkpoints

Model archives (`save_model` / `model.save`) store architecture metadata,
weights, buffers, masks, and optionally optimizer state. Training checkpoints
(`save_training_checkpoint` / `Trainer.save_checkpoint`) additionally store
epoch, history, scheduler state, callback scalars, and RNG state for exact
single-process resume.

```python
import os
import tempfile

import numpy as np
import neuralpy as nf
from neuralpy import Trainer

rng = np.random.default_rng(0)
X = rng.normal(size=(120, 4))
y = (X[:, 0] > 0).astype(int)

model = nf.MLP(4, 2, hidden_dims=(16,), loss="cross_entropy",
               optimizer="adam", lr=0.01, metrics=["accuracy"], seed=0)
with tempfile.TemporaryDirectory() as tmp:
    trainer = Trainer(
        model, epochs=4, batch_size=16, validation_split=0.2,
        checkpoint_dir=tmp, checkpoint_every=2,
        verbose=0, seed=0,
    )
    history = trainer.train(X, y)

    resumed = nf.MLP(4, 2, hidden_dims=(16,), loss="cross_entropy",
                     optimizer="adam", lr=0.01, metrics=["accuracy"], seed=0)
    trainer2 = Trainer(
        resumed, epochs=6, batch_size=16, validation_split=0.2,
        resume_from=os.path.join(tmp, "checkpoint-0004.npz"),
        verbose=0, seed=0,
    )
    history2 = trainer2.train(X, y)
print(len(history), len(history2), len(history2.epoch))
```

Observed output:

```text
4 10 10
```

On resume, `resume_from` restores the saved history (epochs 1–4) and the
trainer runs the requested `epochs=6` additional epochs, so the returned
history contains 10 epochs. Use a writable directory that exists or that the
checkpoint manager can create. See
[Checkpoints and Serialization](CHECKPOINTS_AND_SERIALIZATION.md) and
[Training Guide](TRAINING_GUIDE.md) for callback and checkpoint APIs.

---

## 8. Extension points and registries

- **Custom layers:** subclass `Module`/`Layer` (section 1).
- **Custom losses:** implement the `(loss, grad)` callable contract and pass an
  instance to `compile`, or register a factory with
  `register_loss(name, factory)` (no `aliases` argument).
- **Custom optimizers:** subclass `Optimizer`; see
  [Adding New Optimizers](ADDING_NEW_OPTIMIZERS.md).
- **Architecture registry:** `register_architecture(name, cls=None, *,
  aliases=())`, `create_architecture`, `list_architectures`.
- **Attention/Transformer building blocks:** `Embedding`,
  `MultiHeadAttention`, `TransformerBlock`; see
  [Attention and Transformers](ATTENTION_AND_TRANSFORMERS.md).

---

## Next steps

| Topic | Read |
| --- | --- |
| Training controls (callbacks, schedulers, early stopping) | [Training Guide](TRAINING_GUIDE.md) |
| Data loaders, scalers, augmentation | [Data Pipeline](DATA_PIPELINE.md) |
| Complete runnable scripts | [Examples Guide](EXAMPLES_GUIDE.md) |
| Exact signatures and defaults | [API Reference](api_reference.md) |
| Boundaries and limitations | [Known limitations](KNOWN_LIMITATIONS.md) |

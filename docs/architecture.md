# NumPyForge Architecture

NumPyForge is a pure-NumPy neural-network framework with an explicit
forward/backward design (no autodiff engine). Every module is a Python object
holding NumPy arrays, and backward passes are implemented per module and
verified against numerical gradients in the test-suite.

## Package layout

```
numpyforge/
├── __init__.py          # re-exports the full public API (249 names)
├── py.typed             # PEP 561 typing marker
├── core/
│   ├── parameter.py     # Parameter: data, grad, requires_grad, decay, mask
│   ├── layer.py         # Module, Layer, ModuleList: registration/traversal/state
│   ├── model.py         # Model, Sequential, NeuralNetwork: compile/fit/predict/evaluate
│   ├── operations.py    # sigmoid, softmax, log_softmax, one_hot, conv2d/im2col/col2im
│   ├── initialization.py# xavier/he/lecun/orthogonal/... initialisers
│   ├── gradients.py     # numerical_gradient, grad_check_layer, grad_check_model
│   └── serialization.py # .npz save/load, config (de)serialisation, legacy key mapping
├── layers/              # Dense, activations, Dropout, BatchNorm, LayerNorm, Conv2D,
│                        # pooling, Flatten, Embedding, MultiHeadAttention, TransformerBlock,
│                        # Residual, ResidualMLPBlock
├── losses/              # MSE, MAE, Huber, CrossEntropy, BinaryCrossEntropy, L1/L2 regularisers
├── optimizers/          # SGD, RMSProp, Adam, AdamW, gradient clipping, registry
├── architectures/       # MLP variants, CNN/ResNet variants, AE/DAE/VAE, MoE families, registry
├── moe/                 # Router, Expert, routing, dispatch, balancing, metrics, MoELayer
├── training/            # Trainer, History, callbacks, schedulers, early stopping,
│                        # checkpoints, metrics
├── parallel/            # execution backends, DataParallelRunner, InferenceParallel,
│                        # ExpertParallelExecutor, spawn-safe worker functions
├── data/                # datasets, DataLoader, preprocessing, augmentations
├── profiling/           # timing benchmarks, memory accounting, per-layer Profiler
└── utils/               # validation, RNG, logging, pruning, quantization
```

Dependencies flow downwards only: `core` has no dependencies on other
sub-packages; `layers`, `losses`, `optimizers`, `utils` depend on `core`;
architectures, training, parallel, profiling and data build on those. Heavy
imports inside `Model` methods (e.g. `Trainer`, `evaluate_predictions`) are
local to avoid circular imports.

## Core object model

### `Parameter`

`Parameter(data, name=None, requires_grad=True, decay=True)` wraps a float
NumPy array and owns:

| Attribute | Meaning |
| --- | --- |
| `data` | float64 ndarray (the weight). |
| `grad` | ndarray of the same shape, initialised to zeros. |
| `requires_grad` | if `False`, contributes no gradients/updates. |
| `decay` | if `True`, L2/weight-decay applies to this parameter (biases, norm scales and embeddings configure this explicitly). |
| `mask` | optional boolean ndarray; `False` entries are permanently zeroed. |

Gradients **accumulate** (`p.grad += ...`); callers must call `zero_grad()`
before a new backward pass (models, optimizers and the trainer do this).
`copy()` clones the data, gradient and mask.

### `Module`

`Module` is the composable unit. Assigning a `Parameter` or `Module` as an
attribute registers it automatically; replacing a child with a non-module
unregisters it. Buffers (non-trainable persistent arrays such as BatchNorm
running statistics) are registered with `register_buffer`.

Key API:

- `forward(...)`, `__call__(*args, training=None, **kwargs)`, `backward(grad)`
  (subclasses implement `forward` and, when trainable, `backward`).
- `training` flag, `train()` / `eval()`, `_resolve_training(explicit)`. Modules
  start in **eval** mode; `Model.fit`/`train_step` switch to training mode
  explicitly, `predict`/`evaluate` save and restore modes.
- `named_parameters`, `parameters`, `named_buffers`, `buffers`,
  `named_modules`, `modules`, `state_dict`, `load_state_dict` (strict, in-place,
  re-applies masks), `count_params(trainable_only=True)`.
- Per-module RNG `rng` / `seed()` so stochastic layers are reproducible
  independently.
- `auxiliary_loss()` returns `0.0` by default; MoE layers override it and
  `Model.total_auxiliary_loss()` aggregates it over all modules.

`Layer(Module)` is a thin legacy-compatible base adding `params`/`grads` dict
views. `ModuleList` is an ordered container of modules (list-like indexing and
iteration) used by `Sequential`, MLP blocks, CNN trunks, etc.

### Layers

Forward signature convention is `forward(self, x, training=None, ...)`.
Composites resolve their own training flag and pass an explicit bool down.

- **Dense**: `y = x @ W + b`, with `W` shape `(in, out)`; supports lazy input
  configuration where documented by architectures.
- **Convolutions**: channels-last (NHWC) tensors; `Conv2D` weight shape is
  `(kh, kw, in_channels // groups, out_channels)`. `im2col`/`col2im` vectorise
  forward/backward and are adjoint-tested.
- **BatchNorm**: normalises over every axis except the last; running stats are
  EMA with momentum `m`: `running = m * running + (1 - m) * batch`, using biased
  batch variance. Legacy checkpoints' `<idx>_mean`/`<idx>_var` keys are mapped
  onto these buffers.
- **Dropout**: inverted dropout `x / (1 - p)` with an explicit per-module RNG
  in training mode, identity in eval mode; `p` validated in `[0, 1)`.

### `Model`

`Model` adds training orchestration on top of `Module`:

- `compile(optimizer, loss, metrics, l1, l2)`. Optimizers/losses/metrics can be
  instances or registered aliases (`"adam"`, `"adamw"`, `"sgd"`, `"rmsprop"`,
  `"mse"`, `"cross_entropy"`, `"bce"`, ...).
- `compute_loss(pred, y)` returns `(data_loss, grad_pred)` for the data loss.
  `regularization_loss(add_grads)` adds `l1 * sum(|w|) + 0.5 * l2 * sum(w^2)`
  over `decay=True` parameters whose `requires_grad` is true.
- `loss_and_gradients(x, y)` / `train_step(x, y)` run forward, loss, backward,
  regularization gradients, optimizer step and mask re-application.
- `fit(...)` delegates to `trainer.Trainer` and returns a `History`. Defaults:
  `epochs=100, batch_size=32, log_every=10`. Validation accepts
  `val=(X_val, y_val)` or `validation_split`.
- `predict(x, batch_size=None)` runs in eval mode, saving/restoring module modes.
- `evaluate(x, y, batch_size=None, return_metrics=False, metrics=None)` returns
  the mean total loss or a dict with `loss`, `data_loss`, `aux_loss` and metric
  values (`accuracy` for cross-entropy and binary cross-entropy).
- `summary(...)`, `get_config()`/`from_config()`.
- `save(path, include_optimizer=True)`, `load(path)`, `export(path)`;
  `serialization.save_model`, `load_model` (requires metadata) and
  `load_model_weights`.
- `prune(...)` delegates to `utils.pruning.apply_pruning`.

`Sequential(layers, loss=None, optimizer=None)` is a linear stack and is
uncompiled by default. `NeuralNetwork(layers, loss=None, optimizer=None)` is
the legacy-compatible list-of-layers model; `model.layers[i]` holds the i-th
layer exactly as before, and `count_params`, `predict`, `fit`, `evaluate`,
`save`, `load` etc. work with the new machinery.

### Losses and optimizers

Every loss is callable as `loss(pred, y) -> (float_loss, grad_pred)`.
Classification losses take raw logits (do not place `Softmax` before
`CrossEntropy`). `CrossEntropy` supports integer labels or soft targets (rows
summing to 1), label smoothing, class weights and `ignore_index`.
`BinaryCrossEntropy` supports targets in `[0, 1]` and aligns `(N, 1)`
predictions with `(N,)` targets.

Optimizer contract: `step(parameters)` receives an iterable of named
gradient/parameter pairs internally; `param_groups`-style state is keyed by
parameter name and serialised in checkpoints. `SGD` (momentum, Nesterov),
`RMSProp`, `Adam` and `AdamW` are provided. L2 weight decay is applied as a
gradient term to `decay=True` parameters (SGD/RMSProp/Adam), while `AdamW`
implements decoupled decay. `Optimizer.step` re-applies pruning masks after
every update. Gradient clipping helpers (`clip_grad_norm_`,
`clip_grad_value_`, `compute_grad_norm`) are available standalone and through
`Trainer`'s `clip_norm`/`clip_value`.

## Serialization format

Checkpoints are uncompressed-style `.npz` archives (no pickle):

| Key | Content |
| --- | --- |
| `__meta__` | JSON string with format version, model class/config, compile config and optimizer config. |
| `state/<name>` | Parameter or buffer array (`name` is the dotted module path, e.g. `layers.0.W`). |
| `mask/<name>` | Boolean pruning mask for parameters that have one. Mask keys are authoritative on load. |
| `opt/<name>/<field>` | Optimizer state arrays/scalars (e.g. Adam moments, step counters). |

`load_model(path)` reconstructs class and weights from `__meta__` and raises
`ValueError` when metadata is missing. `load_model_weights(model, path)` loads
into an existing instance and also supports legacy archives:

- `<idx>_W`, `<idx>_b`, `<idx>_gamma`, `<idx>_beta` map to
  `layers.<idx>.W`, `.b`, `.gamma`, `.beta`.
- `<idx>_mean`, `<idx>_var` map to BatchNorm running statistics buffers.
- Raw keys are only accepted when the model structure matches the legacy
  `NeuralNetwork` layout; any mapping or shape mismatch is reported.

## Legacy compatibility and fixes

The original implementation and compatibility fixtures are kept untouched in
`legacy/`: `legacy/neural_network.py`, `legacy/main.py`,
`legacy/iris_model.npz` and `legacy/iris_preprocessing.npz`. NumPyForge
preserves the legacy layer/optimizer API (`Dense`, `ReLU`, `LeakyReLU`,
`Sigmoid`, `Tanh`, `Softmax`, `Dropout`, `BatchNorm`, `MSE`,
`BinaryCrossEntropy`, `CrossEntropy`, `SGD`, `RMSProp`, `Adam`,
`NeuralNetwork`) and can load `legacy/iris_model.npz`, but intentionally fixes
several issues:

| Legacy behaviour | Problem | NumPyForge behaviour |
| --- | --- | --- |
| One module-global `rng = default_rng(42)` shared by all weight initialisers and dropout masks | Model creation order silently changes weights; two models cannot be seeded independently | Explicit `seed=`/`rng=` arguments, per-module RNGs, `utils.random.set_seed` for global control |
| Gradient dictionaries overwritten on each backward; no gradient zeroing | Cannot accumulate micro-batches/gradients; stale grads linger | `Parameter.grad` accumulates; `zero_grad()` resets; trainer/optimizer semantics documented |
| Optimizer state keyed by `(layer_index, name)`; `step(layers)` | Breaks when modules move; not serialisable by name | State keyed by parameter name, serialised in checkpoints |
| `Adam` with `weight_decay` multiplied `W` by `1 - lr*wd` (decoupled decay) despite its name, and applied only to arrays literally named `"W"` | Confusing semantics; gamma/beta/Embedding weights never decayed | `Adam` applies L2 to `decay=True` parameters; use `AdamW` for decoupled weight decay. Biases/norm scales set `decay=False` |
| `BatchNorm` replaced `running_mean`/`running_var` with new arrays and had no validation | Buffers could be silently detached from the layer; invalid shapes not caught | In-place buffer updates, validated shapes, mode-aware forward/backward, same EMA/biased-variance convention as legacy inference |
| `Dropout(p)` allowed `p=1` (division by zero) and any invalid `p` | Runtime NaN/inf | `p` validated to `[0, 1)`; `p=1` raises `ValueError` |
| Losses had minimal validation; `CrossEntropy` only accepted integer 1-D labels and computed `n = len(y)` | Bad labels or empty batches produced cryptic errors or wrong normalisation | Validated logits/targets, soft targets, label smoothing, class weights, `ignore_index` |
| `NeuralNetwork.fit` used global RNG for shuffling and printed only periodically; no callbacks, schedulers, early stopping, clipping, regularization | Hard to reproduce or extend training | `Trainer` with seeded shuffling, callbacks, schedulers, early stopping, gradient accumulation/clipping, checkpoints, L1/L2; `NeuralNetwork.fit` delegates to it |
| Raw `.npz` weights without metadata; `load(path)` silently broadcasts/reorders nothing and fails obscurely on mismatch | Checkpoints not self-describing; silent wrong loads | New saves embed `__meta__` and masks; legacy loading performs explicit key mapping and shape checks |
| No pruning, quantization, profiling, parallel execution, or MoE | - | Added as first-class sub-packages with tests |

Notes for users migrating legacy code:

- Legacy `NeuralNetwork.predict(X)` returned raw logits; NumPyForge keeps
  that behaviour (`predict` never applies softmax). Use `Softmax()` on the
  output if you need probabilities.
- `legacy/iris_model.npz` has weights at indices 0, 2, 5, 7 with
  `ReLU`/`Dropout` in between; build the identical layer list before calling
  `.load(...)`.
- `legacy/iris_preprocessing.npz` keys are `mean`, `std` and `class_names`;
  load them directly with `np.load`.

## Mixture of Experts (MoE)

`numpyforge.moe` separates concerns cleanly:

- `Router`: linear projection + temperature + softmax/gumbel-free routing
  probabilities, accepting `(..., input_dim)` inputs.
- Routing (`routing.py`): `top_k_routing` (stable ties by lower expert index),
  `top1_routing`, `top2_routing`, `soft_routing`, gate normalisation and the
  gradient bridge `gate_grad_to_raw_grad`.
- Dispatch (`dispatch.py`): `group_assignments`, `sparse_dispatch_forward` /
  `sparse_dispatch_backward` (gather tokens per active expert, skip empty
  experts' compute, scatter-add outputs and route gradients back) and the
  dense reference `dense_dispatch_forward`/`backward` (top-k masking).
- Balancing (`balancing.py`): Switch-style auxiliary loss
  `E * sum_e f_e * P_e`, router entropy/confidence.
- Metrics (`metrics.py`): expert load/utilisation, load imbalance,
  normalized mutual information, specialisation, routing statistics and
  visualisation data.
- `MoELayer`: combines router, experts (default `Expert` = Dense → activation
  → Dropout → Dense, or a custom factory) and dispatch. Strategies: `topk`
  (sparse or dense dispatch) and `soft` (dense path, gates = probabilities,
  all experts counted). `auxiliary_loss()` returns
  `aux_loss_weight * aux_loss`. It caches routing information per forward and
  exposes `routing_stats()`, `specialization(labels)`, `visualization_data()`.
- `ExpertParallelExecutor` in `numpyforge.parallel` can execute experts in
  parallel: each expert receives only its assigned token rows (top-k sparse
  only); process mode transfers data to workers and returns expert gradients.

Important honest properties: sparse dispatch reduces **compute** (inactive
experts are not executed), but **all expert parameters are always stored**.
Dense and sparse dispatch with the same routing produce identical outputs.
`DenseMoE` (soft strategy) has zero routing auxiliary loss by design.

## Parallel execution

`numpyforge.parallel` defines an execution `Backend` abstraction:

| Backend | Behaviour |
| --- | --- |
| `SequentialBackend(num_workers)` | Executes items inline; stores `num_workers` for reporting. |
| `ThreadBackend(num_workers)` | Persistent `ThreadPoolExecutor`; suited to NumPy-heavy tasks that release the GIL. |
| `MultiprocessingBackend(num_workers)` | Spawn-context pool executing module-level worker functions. |

`make_backend(name, num_workers=None)` accepts aliases (`sequential`, `thread`,
`process`/`multiprocessing`). All backends preserve input order.

- **`DataParallelRunner(model, num_workers=None, backend="thread")`** splits a
  batch into shards (one per worker), runs forward/backward on replicas (thread
  replicas are deep copies; process replicas are pickled), and accumulates
  gradients with sample-count scaling. `accumulate_gradients(x, y, scale=1.0)`
  preserves pre-existing master gradients so micro-batch/group accumulation
  matches single-process training. `fit`/`train_step` wrap a `Trainer`.
  Requirements/limitations: works for losses decomposing over samples;
  BatchNorm running-stat updates and MoE auxiliary losses on replicas are not
  aggregated back to the master (master's own forward updates its buffers);
  dropout/VAE randomness may differ across replicas. Process mode serialises
  the model at construction and therefore requires a picklable model; thread
  replicas require `copy.deepcopy`-able models. Since `Model._rng` and batch
  normalisation can differ, parity is exact only for deterministic per-sample
  losses — the test-suite and benchmark verify parity for MSE/cross-entropy
  MLPs without dropout/batchnorm.
- **`InferenceParallel(model, num_workers=None, backend="thread")`** shards
  `predict`/`__call__` across workers (each worker runs eval mode), restores
  order, and synchronises model weights to workers before every call. Works
  with any `Model`, including legacy-loaded `NeuralNetwork`.
- **`ExpertParallelExecutor`** runs `MoELayer` experts through a backend.
  Top-k sparse dispatch only sends the tokens assigned to each expert. Process
  mode supports one backward per forward for a given cache.

Closed pools raise `RuntimeError` on reuse. See
`tests/test_parallel.py` for all validation and parity tests.

## Pruning

`utils/pruning.py` implements mask-based magnitude pruning:

- `compute_mask(param_or_array, amount, dim=None, method="magnitude")`:
  unstructured pruning by default; `dim` (including negative axis) selects
  structured pruning along that axis, scoring slices by L2 norm over the other
  axes. `amount` in `[0, 1)` is converted with `round(amount * count)`
  (banker's rounding); ties keep lower indices stable. `"l1"`/`"magnitude"`
  are accepted method aliases.
- `set_parameter_mask(param, mask, accumulate=True)` intersects with any
  existing mask (or replaces when `accumulate=False`), zeroes masked weights
  and stores a copy. `clear_parameter_mask` removes the mask without restoring
  zeroed values.
- `apply_pruning(model, ...)` (= `prune_model` = `Model.prune`) prunes trainable
  parameters with `decay=True` unless `include_bias=True`, raising `ValueError`
  if none are eligible. Masks persist in checkpoints, are re-applied after
  every optimizer step, and `pruning_statistics(model)` reports parameter/mask
  sparsity.

Pruning zeroes values and prevents regrowth; it does **not** change dense
matrix shapes or storage, so there is no memory/speed benefit from masking
alone.

## Quantization (fake / simulated)

`utils/quantization.py` provides:

- `quantize_tensor(values, bits=8, axis=None, symmetric=False)` → dequantized
  float array and metadata (`q` integer codes, `scale`, `zero_point`, `bits`,
  `axis`, `symmetric`, `qmin`, `qmax`, error metrics). Asymmetric mode maps
  zero exactly into the range; symmetric mode uses `[- (2^(b-1)-1), 2^(b-1)-1]`.
  Per-channel quantization uses `axis` with broadcast scales/zero points. 8-bit
  codes use `uint8`/`int8`; other widths use `int32` containers.
- `dequantize(q, scale, zero_point=None)`.
- `fake_quantize_parameter(param, bits=8, axis=None, symmetric=False)`:
  quantize-dequantize in place, preserving float dtype and masks.
- `quantize_model(model, bits=8, per_channel=True, symmetric=False,
  include_bias=False)`: applies fake quantization to trainable weight tensors
  (ndim >= 2, or all trainable params with `include_bias=True`; per-channel
  along the last axis for ndim >= 2) and returns a report with quantized
  parameter names, element counts, float vs packed bytes, overhead, an
  *estimated* compression ratio and reconstruction error metrics. It stores the
  summary in `model._quantization`.
- `estimate_quantized_size(model, bits=8, per_channel=True, symmetric=False)`
  computes the same estimate without modifying weights: packed size is
  `elements * ceil(bits / 8)`; overhead is 4 bytes for `float32` scales plus
  4 bytes for `int32` zero points per channel (non-symmetric per-channel) or 4
  bytes per quantized tensor (symmetric or per-tensor scale; plus 4 bytes for
  per-tensor zero point when asymmetric).

Limitations: fake quantization keeps float arrays in memory and uses ordinary
float kernels — there is no integer storage, no integer matmul, and no speedup.
Quantized parameters continue to train as ordinary floats. `estimate_*` is an
analytical estimate, not a measurement of actual archive size (NumPy `.npz`
archives store float arrays unchanged).

## Profiling

`numpyforge.profiling` includes:

- `time_function(fn, repeats=5, warmup=1, name="call", samples=None)` returning
  a `TimingResult` (mean/median/min/max/std ms, totals, per-sample ms and
  throughput when `samples` is given).
- `benchmark_forward`, `benchmark_inference`, `benchmark_forward_backward`,
  `benchmark_training_step`, `benchmark_model`. They snapshot and restore
  model parameters, buffers and optimizer state around measurements (RNG state
  is not restored). `forward_backward` leaves gradients populated as a
  side-effect of the measured operation.
- Memory accounting: `parameter_memory`, `buffer_memory`, `gradient_memory`,
  `optimizer_state_memory`, `estimate_training_memory` (uses actual optimizer
  state once allocated, otherwise `trainable_bytes * slots`, where `slots` is
  the explicit `optimizer_slots` argument or `model.optimizer.state_slots`;
  plain SGD reports 0) and the `MemoryTracker` context manager around
  `tracemalloc`.
- `Profiler(model)` with `profile_forward`, `profile_inference`,
  `profile_backward`, `profile_training_step`, `report(...)` and
  `profile_layers(x, ...)` / `format_layer_profiles(profiles)`. Per-layer
  profiling requires the model to expose a top-level `layers` `ModuleList`
  (Sequential, MLP, CNN classifiers); other composites (e.g. Autoencoder, MoE
  architectures) report an error entry in `report(..., include_layers=True)`
  instead of failing. `profile_layers` restores buffers after probing.

## Extending NumPyForge

```python
import numpy as np
from numpyforge import Module, Parameter
from numpyforge.utils.random import get_rng

class Scale(Module):
    def __init__(self, features, seed=0):
        super().__init__()
        rng = get_rng(seed)
        self.gamma = Parameter(rng.normal(loc=1.0, scale=0.01, size=features), name="gamma")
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
```

Add it to a `Sequential` or subclass `Model`; verify with
`numpyforge.grad_check_layer(Scale(3), x)` / `grad_check_model(...)`. Register
new losses/optimizers/architectures with `register_loss`, `register_optimizer`
and `register_architecture` so string aliases and config serialisation work.

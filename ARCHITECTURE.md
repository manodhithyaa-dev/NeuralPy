# NumPyForge Architecture

NumPyForge is a pure-NumPy neural-network framework with an explicit
forward/backward design: there is no autograd engine. Every module holds
NumPy arrays, declares its own parameters/buffers, implements its backward
pass, and is validated against central finite differences in the test-suite.

This file is the high-level overview. For the complete object model,
serialization format, MoE/parallel internals and extension details, see
[docs/architecture.md](docs/architecture.md). For the module-by-module file
map, see [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md).

---

## 1. Design goals

1. **NumPy only.** Runtime requires only `numpy>=1.24`.
2. **Explicit backward passes.** No tape/autodiff; layers cache what they need
   and implement `backward(grad)`.
3. **Composable modules.** Automatic parameter/buffer registration through
   attribute assignment, recursive traversal, `state_dict`/`load_state_dict`.
4. **Serialization without pickle.** `.npz` archives with JSON metadata,
   shape/dtype validation and optional legacy weight mapping.
5. **Honest scope.** No GPU, mixed precision or sparse storage; features keep
   their limitations documented.

---

## 2. Package layout

```
numpyforge/
├── __init__.py          # re-exports 249 public names
├── py.typed             # PEP 561 typing marker
├── core/                # Module, Layer, Parameter, Model, operations,
│                        # initialization, gradients, serialization
├── layers/              # Dense, activations, Dropout, BatchNorm, LayerNorm,
│                        # Flatten, Conv2D/pooling, Embedding, attention,
│                        # TransformerBlock, Residual, ResidualMLPBlock
├── losses/              # MSE, MAE, Huber, CrossEntropy, BinaryCrossEntropy,
│                        # L1/L2/WeightDecay regularizers, registry
├── optimizers/          # SGD, RMSProp, Adam, AdamW, clipping, registry
├── architectures/       # MLP/CNN/ResNet/AE/VAE/MoE families, registry
├── moe/                 # Router, Expert, dispatch, balancing, metrics, MoELayer
├── training/            # Trainer, History, callbacks, schedulers, early
│                        # stopping, checkpoints, metrics, metrics helpers
├── data/                # datasets, DataLoader, preprocessing, augmentations
├── parallel/            # backends, DataParallelRunner, InferenceParallel,
│                        # ExpertParallelExecutor, spawn-safe worker functions
├── profiling/           # timing benchmarks, memory accounting, Profiler
└── utils/               # validation, RNG, logging, pruning, quantization
```

Dependencies point downward: `core` does not depend on other sub-packages;
`layers`, `losses`, `optimizers`, `utils` build on `core`; architectures,
training, parallel, profiling and data build on those. Heavy imports in
`Model` methods are local to avoid import cycles.

---

## 3. Core object model

### `Parameter`

`Parameter(data, name=None, requires_grad=True, decay=True)` wraps a float
NumPy array with:

- `.data` (writable array), `.grad` (same-shape gradient array),
- `.requires_grad`, `.decay` (whether L1/L2/weight-decay applies),
- `.name`, optional boolean `.mask` for pruning,
- `zero_grad()`, `apply_mask()`, `copy()`.

`Layer` also exposes legacy `params`/`grads` dictionary views over its
parameters.

### `Module` / `Layer` / `ModuleList`

- Assigning a `Parameter` or `Module` attribute registers it automatically.
- `named_parameters()`, `named_buffers()`, `named_modules()`, `modules()`,
  `parameters()`, `buffers()` traverse recursively.
- `register_buffer(name, value, persistent=True)` stores non-trainable state
  (e.g. BatchNorm running stats) that is saved in state dicts.
- `forward(x, training=None)` is implemented by subclasses; calling the module
  (`module(x, training=...)`) invokes `forward`.
- `backward(grad)` propagates gradients; gradients **accumulate** into
  `Parameter.grad` and must be cleared with `zero_grad()`.
- `train()`/`eval()` toggle `self.training` recursively.
- Each module owns a NumPy `Generator` (`rng`); `seed(seed)` reseeds it and
  spawns child streams. This is why seeded models are isolated.
- `state_dict()` / `load_state_dict(state, strict=True)` capture and restore
  parameters, persistent buffers and pruning masks in place.
- `count_params(trainable_only=True)`, `auxiliary_loss()`.

### `Model`

`Model(loss=None, optimizer=None, name=None)` extends `Module` with training
and evaluation methods:

- `compile(optimizer=None, loss=None, metrics=None, l1=0.0, l2=0.0)` resolves
  strings/instances to optimizer and loss objects, attaches metrics and
  regularization strengths.
- `compute_loss(pred, y)` returns `(data_loss, grad_pred)`; subclasses such as
  `VariationalAutoencoder` and `MoELayer`-based models add auxiliary terms.
- `total_auxiliary_loss()` sums `auxiliary_loss()` over all submodules.
- `regularization_loss(add_grads=False)` applies L1/L2 to decay-eligible
  parameters; with `add_grads=True` adds the penalty gradient.
- `loss_and_gradients(x, y, training=True)` zeroes gradients, runs
  forward/backward, adds auxiliary and regularization losses/gradients, and
  returns `{"loss", "data_loss", "aux_loss", "reg_loss", "output"}`.
- `train_step(x, y)` runs one batch forward/backward, adds auxiliary and
  regularization terms, performs one `optimizer.step(self)` and returns the
  scalar total loss.
- `predict(x, batch_size=None)` runs in eval mode and saves/restores training
  mode flags.
- `evaluate(x, y, batch_size=None, return_metrics=False, metrics=None)` calls
  `evaluate_predictions`; the total `loss` is
  `data_loss + aux_loss + regularization_loss` (BUG-006 remediation).
- `summary(input_shape=None, print_fn=print)` prints a table of modules,
  output shapes and parameter counts; shared parameters are counted once
  across rows (BUG-008 remediation).
- `fit(...)` delegates to `Trainer` and returns a `History`.
- `save` / `load` / `export` use the `.npz` serialization layer.

### `Sequential` and legacy `NeuralNetwork`

`Sequential(layers, loss=None, optimizer=None)` is a linear stack that stays
uncompiled unless a loss is supplied. `NeuralNetwork(layers, loss=None,
optimizer=None)` is the legacy-compatible model; when a loss is given without
an optimizer it defaults to Adam, matching the original API. Legacy weights
are mapped on load (see [docs/MIGRATION_GUIDE.md](docs/MIGRATION_GUIDE.md)).

---

## 4. Forward/backward data flow

```
x ──► module.forward(x, training) ──► cache ──► pred
                                                    │
y ──► loss(pred, y) ──────────────────────────────► loss scalar + grad_pred
                                                    │
grad_pred ──► module.backward(grad) ──► Parameter.grad accumulation
                                                    │
regularization_loss(add_grads=True) ───────────────► adds reg gradients
                                                    │
clip_grad_norm_/clip_grad_value_ (optional) ───────► Optimizer.step()
```

`Trainer` orchestrates epochs:

1. Shuffle batches with its seeded RNG (or use `DataParallelRunner`).
2. Zero gradients, run micro-batches (`gradient_accumulation_steps`), add
   regularization gradients, clip, and step the optimizer.
3. Run validation every `validation_freq` epochs via `evaluate_predictions`.
   Skipped epochs are recorded as `NaN` so all `History` lists align.
4. Step schedulers, fire callbacks, handle early stopping and checkpoints.
5. Restore the best validation weights when requested.

---

## 5. Serialization

- Archives are `.npz` files containing a JSON `__meta__` entry plus parameter,
  buffer, pruning-mask and (optionally) optimizer-state arrays.
- No pickle is used or accepted.
- Loading validates metadata, structure and array shapes/dtypes; non-`.npz`
  extensions are rejected.
- `layer_to_config` / `layer_from_config` / `Model.get_config` /
  `Model.from_config` provide JSON-serializable architecture descriptions.
  `from_config` re-initializes weights from the global RNG; `load_model` loads
  stored weights.
- `ResidualMLPBlock` with `norm=None` round-trips correctly (BUG-003 fix).

---

## 6. Mixture of Experts

`numpyforge.moe` implements:

- `Router` with top-k routing, normalization options and load-balancing terms;
- `Expert` — an MLP block with optional dropout; each hidden layer receives
  its own activation instance (deep-copied if a `Layer` object was supplied,
  BUG-002 fix) and dropout receives the seeded generator (BUG-001 fix);
- dispatch strategies (`sparse`/`dense`), routing helpers, balancing losses and
  metrics;
- `MoELayer` / `MoE` architectures (`DenseMoE`, `SparseMoE`, `Top1MoE`,
  `Top2MoE`, `ResidualMoE`, `HierarchicalMoE`, `CNNMoE`).

Sparse dispatch reduces computation, not parameter storage: every expert's
parameters are always stored and saved. `MoELayer` caches forward state on
`self`; a single instance must not be used concurrently from multiple threads
(see [docs/THREAD_SAFETY.md](docs/THREAD_SAFETY.md)).

---

## 7. Parallel execution

- `Backend` implementations: `SequentialBackend`, `ThreadBackend`,
  `MultiprocessingBackend` (spawn start method), selected by `make_backend`.
- `DataParallelRunner` accumulates gradients from workers using
  `accumulate_gradients`; works with deterministic MLP losses and has parity
  caveats for BatchNorm running stats, dropout/VAE randomness and MoE
  auxiliary losses.
- `InferenceParallel` splits prediction batches across workers and restores
  order.
- `ExpertParallelExecutor` distributes MoE expert work; sparse top-k only,
  with documented parity caveats.
- Thread replicas must be `copy.deepcopy`-able; process mode requires
  picklable models and module-level worker functions.

---

## 8. Profiling and memory

- `Profiler` reports per-layer timings; `benchmark_model` and the
  `benchmark_*` helpers produce `TimingResult` objects while snapshotting and
  restoring parameters/buffers/optimizer state.
- `parameter_memory`, `buffer_memory`, `gradient_memory`,
  `optimizer_state_memory`, `estimate_training_memory` and `MemoryTracker`
  cover memory accounting.
- `Optimizer.state_slots` reports the number of state arrays per parameter
  (plain SGD 0, momentum SGD 1, Adam/AdamW 2 or 3 with AMSGrad, RMSProp
  1 + centered + momentum). `estimate_training_memory` uses it when
  `optimizer_slots` is not explicitly given (BUG-009 fix).

---

## 9. Gradient checking

`numerical_gradient` uses central differences. `grad_check_layer` and
`grad_check_model`:

- snapshot and restore RNG/buffer state, clear gradients on exit;
- check parameter gradients, input gradients (layer check) and regularization
  (model check);
- detect non-smooth points (e.g. ReLU kinks) from the forward/backward
  difference disagreement and skip them, reporting `non_smooth` in the result
  dict alongside `passed`, `max_abs_error`, `max_rel_error`, `num_checked`
  and `failures` (BUG-007 fix).

---

## 10. Extension points

- **New layers:** subclass `Module`, assign `Parameter`/submodule attributes,
  implement `forward`, `backward`, and `get_config`; register in
  `numpyforge/core/serialization.py` if it must be serializable. See
  [docs/ADDING_NEW_LAYERS.md](docs/ADDING_NEW_LAYERS.md).
- **New optimizers:** subclass `Optimizer`, implement `_update`, override
  `state_slots` if stateful, register with `register_optimizer`. See
  [docs/ADDING_NEW_OPTIMIZERS.md](docs/ADDING_NEW_OPTIMIZERS.md).
- **Registries:** `register_loss`, `register_optimizer`,
  `register_architecture` with `get_*`/`list_*`/`resolve_*` helpers.
- **Callbacks / schedulers / metrics:** subclass `Callback`, `LRScheduler` or
  `Metric`; see [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md).

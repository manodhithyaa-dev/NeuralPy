# NeuralPy API Reference

All names below are importable from the top-level `neuralpy` package as well
as from the sub-package listed in each heading. Signatures show the primary
parameters; see docstrings in the source for full details.

## `neuralpy.core`

### Building blocks

| Object | Summary |
| --- | --- |
| `Parameter(data, name='', requires_grad=True, decay=True)` | Trainable float array with `.data`, `.grad`, `.requires_grad`, `.decay`, `.name`, `.mask`, `zero_grad()`, `apply_mask()`, `copy()`. |
| `Module` | Base class with auto-registration of `Parameter`/`Module` children, `register_buffer`, `forward`, `__call__(*args, training=None)`, `backward`, `train()`, `eval()`, `training`, `rng`, `seed()`, `parameters()`, `named_parameters()`, `buffers()`, `named_buffers()`, `modules()`, `named_modules()`, `state_dict()`, `load_state_dict(state, strict=True)`, `count_params(trainable_only=True)`, `zero_grad()`, `auxiliary_loss()`. |
| `Layer(Module)` | Legacy-compatible base exposing `params`/`grads` dictionary views. |
| `ModuleList(modules=None)` | Ordered module container with list-like operations. |
| `Model(loss=None, optimizer=None, name=None)` | Trainable model base (see below). |
| `Sequential(layers=None, loss=None, optimizer=None, name=None)` | Linear stack; uncompiled unless `loss` is given. |
| `NeuralNetwork(layers, loss=None, optimizer=None, name=None)` | Legacy-compatible model over a list of layers. |

### `Model` methods

| Method | Description |
| --- | --- |
| `compile(optimizer=None, loss=None, metrics=None, l1=0.0, l2=0.0)` | Attach optimizer/loss/metrics/regularisation. Optimizer and loss may be strings, instances or classes. |
| `fit(X, y=None, epochs=100, batch_size=32, val=None, log_every=10, *, validation_split=0.0, shuffle=True, callbacks=None, scheduler=None, early_stopping=None, clipnorm=None, clipvalue=None, gradient_accumulation_steps=1, seed=None, verbose=1, restore_best_weights=True, validation_freq=1, parallel=None)` | Train via `Trainer`; returns a `History`. `val` is `(X_val, y_val)`; self-supervised models such as `Autoencoder`/`VAE` accept `y=None`. `parallel` is a `DataParallelRunner`. |
| `train_step(x, y)` | One optimizer step on a batch; returns the scalar loss. |
| `predict(x, batch_size=None)` | Eval-mode forward pass returning raw outputs/logits. Saves/restores module training modes. |
| `evaluate(x, y, batch_size=None, return_metrics=False, metrics=None)` | Mean loss, or dict with `loss`, `data_loss`, `aux_loss` and metrics. `loss` includes auxiliary and L1/L2 regularization terms. |
| `compute_loss(pred, y)` | Returns `(data_loss, grad_pred)`. |
| `total_auxiliary_loss()` | Sum of `auxiliary_loss()` over all submodules (including self). |
| `regularization_loss(add_grads=False)` | L1/L2 penalty on decay-eligible trainable parameters and optionally adds their gradients. |
| `loss_and_gradients(x, y)` | Runs forward/backward and regularization; returns loss and populated gradients. |
| `summary(input_shape=None, print_fn=print)` | Prints and returns a table of layers, output shapes and parameter counts. |
| `save(path, include_optimizer=True)` | Save `.npz` archive with metadata, parameters, buffers, masks and optimizer state. |
| `load(path, strict=True, load_optimizer=True)` | Load weights into this instance (legacy archives supported). |
| `export(path, include_optimizer=False)` | Save without optimizer state. |
| `prune(amount, dim=None, method="magnitude", include_bias=False, accumulate=True)` | See `utils.pruning.apply_pruning`. |
| `get_config()` / `from_config(config)` | JSON-serialisable architecture description. |

### Initialization (`neuralpy.core.initialization`)

`KNOWN_INITS`, `resolve_init_name(init)`, `compute_fans(shape, fan_in=None,
fan_out=None)`, `initialize_weights(shape, init="he", rng=None, fan_in=None,
fan_out=None, gain=1.0, scale=None, value=None)`, `xavier_normal`,
`xavier_uniform`, `he_normal`, `he_uniform`, `lecun_normal`, `lecun_uniform`,
`orthogonal(shape, rng=None, gain=1.0)`, `zeros`, `ones`, `constant`, `normal`,
`uniform`. Accepted init aliases include `he`, `kaiming`, `xavier`, `glorot`,
`lecun`, `orthogonal`, `zeros`, `ones`, `constant`, `normal`, `uniform`.

For `compute_fans(shape)` (2-D `(rows, cols)` returns `(rows, cols)`; 1-D
returns `(n, n)`; for conv kernels the product of all axes except the last is
`fan_in`, and `fan_out = fan_in * out_channels / in_channels_per_group`).

### Operations (`neuralpy.core.operations`)

`sigmoid`, `softmax(x, axis=-1)`, `log_softmax(x, axis=-1)`, `one_hot(labels,
num_classes)`, `im2col`, `col2im`, `conv_output_size(size, kernel, stride=1,
padding=0, dilation=1)`, `conv2d_forward(x, weight, bias=None, stride=1,
padding=0, dilation=1, groups=1)`, `conv2d_backward(grad_output, cache)`.

### Gradient checking (`neuralpy.core.gradients`)

- `numerical_gradient(func, x, eps=1e-6)` — central differences for a scalar
  function of a float array.
- `grad_check_layer(layer, x, grad_output=None, eps=1e-6, rtol=1e-5,
  atol=1e-7, training=True, seed=0)` — returns a report dict
  `{passed, max_abs_error, max_rel_error, num_checked, non_smooth, failures}`.
  Non-smooth points (e.g. ReLU kinks) are counted in `non_smooth` and excluded
  from failures.
- `grad_check_model(model, x, y, eps=1e-6, rtol=1e-5, atol=1e-7,
  training=True, max_params=None)` — checks loss + auxiliary loss +
  regularization gradients of a compiled model.
- `format_grad_check(report)` — human-readable summary.

Both checks include auxiliary losses, restore RNG/buffer state and zero
gradients on exit.

### Serialization (`neuralpy.core.serialization`)

`save_model(model, path, include_optimizer=True)`, `load_model(path,
strict=True)`, `load_model_weights(model, path, strict=True,
load_optimizer=True)`, `layer_to_config`, `layer_from_config`,
`layers_from_config`.

## `neuralpy.layers`

| Layer | Constructor |
| --- | --- |
| `Dense` | `Dense(n_in, n_out, init="he", bias=True, rng=None, seed=None, gain=1.0, init_scale=None, init_value=None)` |
| `ReLU` | `ReLU()` |
| `LeakyReLU` | `LeakyReLU(alpha=0.01)` |
| `Sigmoid`, `Tanh`, `Identity` | no required arguments |
| `Softmax` | `Softmax(axis=-1)` |
| `GELU` | `GELU()` |
| `get_activation(name)` | Resolve activation name to layer instance (`"relu"`, `"tanh"`, `"sigmoid"`, `"gelu"`, `"softmax"`, `"linear"`/`None`, ...). |
| `Dropout` | `Dropout(p=0.5, rng=None, seed=None)` |
| `BatchNorm` | `BatchNorm(num_features, momentum=0.9, eps=1e-5, affine=True, track_running_stats=True)` |
| `LayerNorm` | `LayerNorm(normalized_shape, eps=1e-5, elementwise_affine=True)` |
| `Flatten` | `Flatten(start_dim=1)` |
| `Conv2D` | `Conv2D(in_channels, out_channels, kernel_size=3, stride=1, padding=0, dilation=1, groups=1, use_bias=True, init="he", rng=None, seed=None)` |
| `MaxPool2D`, `AvgPool2D` | `(pool_size=2, stride=None, padding=0)` |
| `GlobalAveragePooling2D` | no required arguments |
| `Embedding` | `Embedding(num_embeddings, embedding_dim, init="normal", init_scale=0.01, rng=None, seed=None)` |
| `MultiHeadAttention` | `MultiHeadAttention(embed_dim, num_heads, dropout=0.0, bias=True, causal=False, rng=None, seed=None)` |
| `TransformerBlock` | `TransformerBlock(embed_dim, num_heads, mlp_dim=None, dropout=0.0, activation="gelu", causal=False, rng=None, seed=None)` |
| `Residual` | `Residual(block, shortcut=None)` |
| `ResidualMLPBlock` | `ResidualMLPBlock(dim, hidden_dim=None, activation="relu", dropout=0.0, norm="layernorm", init="he", rng=None, seed=None)` |
| `resolve_norm(norm, num_features)` | Resolve `None`/`"batch"`/`"layer"`/`"batchnorm"`/`"layernorm"` specs to a norm layer (or `None`). |

Convolutions use channels-last `(N, H, W, C)` inputs; `Conv2D` weight layout
is `(kh, kw, in_channels // groups, out_channels)`.

## `neuralpy.losses`

| Name | Call / constructor |
| --- | --- |
| `Loss` | Base class for loss objects; calling a loss returns `(loss_scalar, grad_pred)`. |
| `MSE` | `MSE()(pred, target)`; aligns `(N,)` with `(N, 1)`. |
| `MAE` | `MAE()` |
| `Huber` | `Huber(delta=1.0)` |
| `CrossEntropy` | `CrossEntropy(label_smoothing=0.0, class_weights=None, ignore_index=None)`; raw logits + integer labels or soft targets. |
| `BinaryCrossEntropy` | `BinaryCrossEntropy()`; raw logits + targets in `[0, 1]`. |
| `L1Regularizer`, `L2Regularizer`, `WeightDecay` | `(strength=0.01, decay_only=True)` regularization objects; penalty helpers `l1_penalty(parameters, strength=1.0)`, `l2_penalty(parameters, strength=1.0)`. |

Registry: `register_loss(name, factory)`, `get_loss(name)`,
`list_losses()`, `resolve_loss(spec)`. (`register_loss` has no `aliases`
argument; register each name separately.)

## `neuralpy.optimizers`

| Optimizer | Constructor |
| --- | --- |
| `SGD` | `SGD(lr=0.1, momentum=0.0, weight_decay=0.0, dampening=0.0, nesterov=False)` |
| `RMSProp` | `RMSProp(lr=0.01, alpha=0.99, eps=1e-8, weight_decay=0.0, momentum=0.0, centered=False)` |
| `Adam` | `Adam(lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, amsgrad=False)` |
| `AdamW` | `AdamW(lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, amsgrad=False)` — decoupled decay. |

Also `Optimizer` (base), `clip_grad_norm_`, `clip_grad_value_`,
`compute_grad_norm`, registry helpers `register_optimizer`, `get_optimizer`,
`list_optimizers`, `resolve_optimizer`. String aliases: `sgd`, `rmsprop` /
`rms_prop`, `adam`, `adamw`.

## `neuralpy.architectures`

All architectures subclass `Architecture(Model)`, accept `loss`, `optimizer`,
`lr`, `l1`, `l2`, `metrics`, `seed`, `name`, compile themselves in `__init__`
when a loss is given (most default to a sensible loss), expose `get_config` /
`from_config`, and are registered in the architecture registry.

| Family | Classes |
| --- | --- |
| MLP | `MLP(input_dim, output_dim=None, hidden_dims=(128,), activation="relu", output_activation=None, dropout=0.0, norm=None, init="he", ...)`, `DeepMLP`, `WideMLP`, `ResidualMLP`, `FullyConnectedClassifier`, `FullyConnectedRegressor`. |
| CNN | `BasicCNN`, `DeepCNN`, `ResNetCNN`, `CNNClassifier`, `ResidualConvBlock`. Input shape is `(H, W, C)` channels-last. `BasicCNN`/`DeepCNN`/`ResNetCNN` default to MSE loss (pass `loss="cross_entropy"` for class labels); `CNNClassifier` defaults to cross-entropy. |
| Autoencoders | `Autoencoder(input_dim, encoder_dims=(128, 64), latent_dim=16, decoder_dims=None, ...)`; `DenoisingAutoencoder(..., noise_type="gaussian", noise_std=0.1, mask_prob=0.2)`; `VariationalAutoencoder(..., beta=1.0)` with `encode`, `decode`, `encode_distribution`, `reparameterize`, `sample`, `last_losses`. |
| MoE | `SparseMoE` (top-k sparse dispatch, Switch aux loss), `DenseMoE` (soft strategy, all experts, zero aux loss), `Top1MoE`, `Top2MoE`, `ResidualMoE`, `HierarchicalMoE`, `CNNMoE`. All expose `routing_stats()` after a forward pass. |
| Registry | `register_architecture`, `get_architecture`, `list_architectures`, `create_architecture`. |

`MLP` and the CNN models store their stack in `self.layers` (a `ModuleList`),
which `Profiler.profile_layers` can profile per layer.

## `neuralpy.moe`

| Symbol | Description |
| --- | --- |
| `Router(input_dim, num_experts, bias=True, init="xavier", temperature=1.0, rng=None, seed=None)` | Linear router producing softmax probabilities; `compute_logits`. |
| `Expert(input_dim, output_dim, hidden_dims=(128,), activation="relu", dropout=0.0, init="he", rng=None, seed=None)` | Dense → activation → Dropout → Dense expert MLP. Dropout receives the seeded RNG; a `Module` activation is deep-copied per hidden layer. |
| `build_expert_factory(...)` | Build a factory matching `MoELayer`'s `expert_factory` signature. |
| `MoELayer(input_dim, output_dim=None, num_experts=4, hidden_dims=128, top_k=1, strategy="topk", dispatch="sparse", normalize_gates=None, aux_loss_weight=0.01, activation="relu", dropout=0.0, init="he", expert_factory=None, expert_parallel=None, router_temperature=1.0, router_bias=True, seed=None)` | Full MoE layer: router + experts + dispatch + aux loss + routing statistics. |
| Routing | `top_k_routing`, `top1_routing`, `top2_routing`, `normalize_gates`, `gate_grad_to_raw_grad`, `soft_routing`, `route`. |
| Dispatch | `group_assignments`, `sparse_dispatch_forward`, `sparse_dispatch_backward`, `dense_dispatch_forward`, `dense_dispatch_backward`. |
| Balancing | `assignment_counts`, `load_balancing_loss`, `load_balancing_grad`, `router_entropy`, `router_confidence`. |
| Metrics | `expert_load`, `expert_utilization`, `load_imbalance`, `normalized_mutual_information`, `expert_specialization`, `token_specialization_split`, `routing_statistics`, `routing_visualization_data`. |

`routing_stats()` keys: `num_tokens`, `num_experts`, `aux_loss`,
`expert_counts`, `expert_fractions`, `utilization`, `entropy`,
`normalized_entropy`, `confidence`, `imbalance`, `indices`, `gates`, `probs`,
`max_probability_histogram`, `expert_choice_fractions`.

## `neuralpy.training`

- `Trainer(model, optimizer=None, loss=None, *, epochs=100, batch_size=32,
  shuffle=True, validation_data=None, validation_split=0.0,
  validation_freq=1, callbacks=None, scheduler=None, early_stopping=None,
  clip_norm=None, clip_value=None, gradient_accumulation_steps=1, seed=None,
  verbose=1, log_every=10, restore_best_weights=True, checkpoint_dir=None,
  checkpoint_every=1, resume_from=None, l1=None, l2=None, parallel=None)`.
  `trainer.train(X, y=None, validation_data=None)` returns `History`.
- `History` — list of per-epoch losses plus `.history` dict, `.epoch`,
  `.best`, `.best_epoch`, `.stopped_epoch`. History keys typically include
  `loss`, `data_loss`, `reg_loss`, `lr`, `time`, and with validation
  `val_loss`, `val_data_loss`, `val_aux_loss`, `val_accuracy` (for
  classification losses).
- Callbacks: `Callback`, `LambdaCallback`, `ModelCheckpoint(filepath,
  monitor="val_loss", mode="auto", save_best_only=True, min_delta=0.0,
  verbose=0)`, `CSVLogger(filename, separator=",", append=False)`,
  `BatchProgressCallback`.
- Schedulers: `LRScheduler`, `StepLR(optimizer, step_size, gamma=0.1)`,
  `ExponentialLR`, `CosineAnnealingLR(optimizer, T_max, eta_min=0.0)`,
  `ReduceLROnPlateau(optimizer, factor=0.1, patience=10, ...)`,
  `WarmupLR(optimizer, warmup_epochs, start_factor=0.0, after=None)`.
- Early stopping / checkpoints: `EarlyStopping(monitor="val_loss",
  patience=10, min_delta=0.0, mode="auto", restore_best_weights=True,
  baseline=None, verbose=0)`, `CheckpointManager(directory, every=1,
  max_to_keep=3, prefix="checkpoint")`, `BestModelCheckpoint`,
  `save_training_checkpoint`, `load_training_checkpoint(path, model,
  optimizer=None, scheduler=None, callbacks=None, load_optimizer=True,
  rng=None, strict=True)`.
- Metrics: `Metric`, `Accuracy`, `BinaryAccuracy`, `MeanSquaredError`,
  `MeanAbsoluteError`, `R2Score`, `accuracy_score`, `confusion_matrix(y_true,
  y_pred, num_classes=None)`, `precision_recall_f1(y_true, y_pred,
  average="macro")`, `get_metric`, `default_metrics_for_loss`,
  `compute_metrics`, `evaluate_predictions`.

## `neuralpy.parallel`

| Symbol | Description |
| --- | --- |
| `Backend`, `SequentialBackend`, `ThreadBackend`, `MultiprocessingBackend` | Execution backends with `execute(fn, items)`, `close()`, context-manager support. |
| `make_backend(backend="thread", num_workers=None)` | Construct by alias: `sequential`, `thread`/`threads`, `process`/`multiprocessing`. |
| `default_num_workers(num_workers=None)` | Return `num_workers` when a positive integer is given; `None` resolves to `max(1, os.cpu_count() or 1)`. Invalid values raise an error. |
| `DataParallelRunner(model, num_workers=None, backend="thread")` | `compute_gradients(x, y=None)`, `accumulate_gradients(x, y=None, scale=1.0)`, `train_step(x, y=None, clip_norm=None, clip_value=None)`, `fit(X, y=None, epochs=100, batch_size=32, validation_data=None, **kwargs)`, `close()`. |
| `InferenceParallel(model, num_workers=None, backend="thread")` | `predict(x, batch_size=None)`, `__call__(x, batch_size=None)`, `close()`. |
| `ExpertParallelExecutor(num_workers=None, backend="thread")` | `forward(x, indices, gates, experts, training=False)` / `backward(grad, cache, experts)` used by `MoELayer(..., expert_parallel=executor)`. |
| `shard_indices(n, num_shards)` | Contiguous index splits. |

## `neuralpy.backends`

| Symbol | Description |
| --- | --- |
| `ExecutionConfig(device="auto", cpu_threads=None, gpu_memory_fraction=0.85, allow_offloading=True, allow_prefetch=True, async_transfers=True)` | Immutable execution settings; `device` accepts `numpy`/`reference`, `cpu`/`c++`/`cpp`/`native`, `cuda`/`gpu`, `hybrid`, `auto`/`automatic`. `with_device(device)`, `to_dict()`, validation errors for malformed values. `cpu_threads=None` selects detected physical cores; `gpu_memory_fraction` drives hybrid placement and the memory manager. |
| `ExecutionBackend` (alias `Backend`) | Abstract backend protocol with `capabilities()`, `execution_summary()`, `config`, `available`, `fallback_reason`, `prefers_native_ops`, operation methods (Dense, activations, softmax, losses, `compute_loss`, `optimizer_step`/`optimizer_step_for_model`), `model_executor(model)`, `close()`. |
| `NumPyBackend` | Authoritative pure-NumPy reference implementation of all protocol operations (`is_reference=True`, `prefers_native_ops=False`). |
| `NativeCPUBackend` | Optional compiled C++ CPU backend (`name="native-cpu"`, `device="cpu"`, `prefers_native_ops=True`). Validates float32/float64 contiguous inputs; unsupported cases raise `UnsupportedOperationError` so callers use the reference path. Raises `ImportError` if the extension is unavailable. |
| `CudaBackend` | Genuine GPU backend (`name="cuda"`, float32) backed by `_neuralpy_cuda` (cuBLAS + CUDA kernels). Provides op-level methods and a device-resident `CudaSequentialExecutor` via `model_executor`. |
| `HybridBackend` | Runs a model across CPU and GPU with `HybridSequentialExecutor` and a VRAM-budgeted `plan_placement` policy. |
| `AutoBackend` | Capability-aware selection; `select_backend(model, config, batch_size=...)` returns `(backend, explanation)`. |
| `CudaSequentialExecutor`, `HybridSequentialExecutor` | Device-resident executors used automatically by `Sequential`. |
| `native_available()`, `native_status(refresh=False)`, `clear_native_cache()` | Native CPU extension availability/path/error metadata; cache refresh helper. |
| `cuda_available()`, `cuda_status(refresh=False)`, `cuda_extension()`, `clear_cuda_cache()` | CUDA extension availability/path/error metadata; module accessor; cache refresh helper. |
| `get_backend(config=None, *, device=None, strict=False)` (alias `resolve_backend`) | Resolve config/device to a backend: `numpy` reference; `cpu`/`cuda`/`hybrid` with NumPy fallback (or `DeviceUnavailableError` if `strict`); `auto` returns `AutoBackend`. |
| `get_default_backend()` | Process default backend (NumPy reference). |
| `current_backend()`, `use_backend(spec=None, *, config=None, strict=False)` (alias `backend_context`) | Read/install the `ContextVar`-scoped active backend for standalone modules, losses and optimizers. |
| `device_capabilities(refresh=False)` | JSON-serializable CPU/native/CUDA/hybrid/device report with real availability and reasons. |
| `list_devices()`, `available_devices()`, `normalize_device(device)`, `VALID_DEVICES` | Canonical device names understood versus currently executable. |
| `default_cpu_threads(cpu_threads=None)` | Resolve explicit thread count or detected physical CPU cores capped at available logical CPUs. |
| `memory_manager()`, `MemoryManager`, `BufferPool`, `MemoryInfo`, `host_memory_info()`, `cuda_memory_info()`, `OutOfMemoryError` | Memory tracking, reusable buffer pools, pressure detection and clear OOM errors. |
| `select_backend(model=None, config=None, *, batch_size=32, dtype=None)`, `plan_placement(...)`, `estimate_layer_bytes(...)` | Automatic backend selection and hybrid placement helpers. |
| `BackendError`, `BackendUnavailableError`, `DeviceUnavailableError`, `NativeExtensionError`, `UnsupportedOperationError`, `OutOfMemoryError` | Backend error hierarchy (`DeviceUnavailableError` subclasses `BackendUnavailableError`; `UnsupportedOperationError` signals fallback; `OutOfMemoryError` subclasses `BackendError`). |

Module-level helpers on models/modules: `device`, `execution_backend`/`backend`,
`execution_config`, `set_backend(backend)`, `set_device(device, **overrides)`,
`to(device, **overrides)`, `execution_summary()`. `Sequential`/`NeuralNetwork`
and model constructors accept `device=` or `execution_config=`. Only explicit
configurations are stored in checkpoint metadata (`execution_config`).

## `neuralpy.data`

- Datasets: `Dataset` (abstract), `ArrayDataset(X, y=None)` with
  `split(test_size=0.2, val_size=None, stratify=False, shuffle=True,
  seed=None)` → `(train, test)` or `(train, val, test)`, `Subset(dataset,
  indices)`, `CSVDataset(path, target_column=-1, feature_columns=None,
  delimiter=",", has_header=True, categorical_target=None)`, `load_csv(...)`
  → `(X, y, feature_names, target_classes)`.
- `DataLoader(dataset, batch_size=32, shuffle=False, drop_last=False,
  seed=None, collate_fn=None)` — iterable of batches; also supports indexable
  sequences.
- Preprocessing: `StandardScaler(with_mean=True, with_std=True)`,
  `MinMaxScaler(feature_range=(0, 1))`, `LabelEncoder()`,
  `OneHotEncoder(num_classes=None)`, `Normalizer(norm="l2")`,
  `compute_class_weights(y, num_classes=None, normalize=True)`,
  `train_test_split(*arrays, test_size=0.2, val_size=None, shuffle=True,
  stratify=None, seed=None)`.
- Augmentations for NHWC images: `random_horizontal_flip(images, labels=None,
  p=0.5, rng=None)`, `random_translate(images, labels=None, max_shift=2,
  rng=None)`, `gaussian_noise(images, labels=None, std=0.01, rng=None)`,
  `mixup(x, y, alpha=0.2, num_classes=None, rng=None)`,
  `augment_batch(images, labels=None, horizontal_flip=0.0, max_shift=0,
  noise_std=0.0, rng=None)`.

## `neuralpy.profiling`

- Timing: `TimingResult` (dataclass with `to_dict()`), `time_function`,
  `benchmark_forward(model, x, training=False, repeats=10, warmup=1)`,
  `benchmark_inference(model, x, batch_size=None, repeats=10, warmup=1)`,
  `benchmark_forward_backward(model, x, y=None, repeats=5, warmup=1)`,
  `benchmark_training_step(model, x, y=None, repeats=5, warmup=1)`,
  `benchmark_model(model, x, y=None, repeats=5, warmup=1, batch_size=None)`.
- State helpers: `snapshot_model_state(model)`, `restore_model_state(model,
  snapshot)`.
- Memory: `parameter_memory(model, trainable_only=False, itemsize=None)`,
  `buffer_memory(model)`, `gradient_memory(model, itemsize=None)`,
  `optimizer_state_memory(optimizer)`,
  `estimate_training_memory(model, optimizer_slots=None, itemsize=None)`,
  `MemoryTracker()` (no constructor arguments; set `tracker.enabled = False`
  to disable an instance). `optimizer_slots=None` uses the optimizer's
  `state_slots` property (plain SGD: 0; Adam/AdamW: 2, or 3 with AMSGrad).
- Layer profiling: `Profiler(model)`, `LayerProfile(name, layer_type,
  output_shape, params, timing)`, `format_layer_profiles(profiles)`.

## `neuralpy.utils`

- Validation: `check_array(x, name="input", ndim=None, dtype=float)`,
  `check_finite(x, name="array")`, `check_same_shape(a, b, name_a="a",
  name_b="b")`, `check_int(value, name)`, `check_positive_int(value, name,
  allow_zero=False)`, `check_probability(value, name, allow_one=True)`.
- RNG / logging: `get_rng(seed=None)`, `get_global_rng()`,
  `set_seed(seed=None)`, `logger`, `get_logger(name=None)`,
  `set_log_level(level)`.
- Pruning: `compute_mask(param, amount, dim=None, method="magnitude")`,
  `set_parameter_mask(param, mask, accumulate=True)`,
  `clear_parameter_mask(param)`, `prune_parameter(param, amount, dim=None,
  method="magnitude", accumulate=True)`, `apply_pruning(model, amount,
  dim=None, method="magnitude", include_bias=False, accumulate=True)` (alias
  `prune_model`), `pruning_statistics(model)`.
- Quantization: `quantize_tensor(values, bits=8, axis=None,
  symmetric=False)`, `dequantize(q, scale, zero_point=None)`,
  `fake_quantize_parameter(param, bits=8, axis=None, symmetric=False)`,
  `quantize_model(model, bits=8, per_channel=True, symmetric=False,
  include_bias=False)`, `estimate_quantized_size(model, bits=8,
  per_channel=True, symmetric=False)`.

## Top-level exports

`neuralpy.__version__ == "2.0.0rc1"` and `neuralpy.__all__` re-exports all
public names from the sub-packages listed above (273 names). Each sub-package
defines its own `__all__`.

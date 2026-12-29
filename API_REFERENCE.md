# NumPyForge API Reference

All names listed below are importable from the top-level `numpyforge` package
(`import numpyforge as nf`) and from their sub-package. Version: `1.0.0`.

This is the task-level reference. For per-parameter details and edge cases see
the exhaustive [docs/api_reference.md](docs/api_reference.md), the
[USAGE_GUIDE.md](USAGE_GUIDE.md), and the source docstrings. Signatures show
the primary parameters; defaults matter.

---

## Core (`numpyforge.core`)

### Parameters and modules

| Name | Signature / summary |
| --- | --- |
| `Parameter` | `Parameter(data, name=None, requires_grad=True, decay=True)` — float array with `.data`, `.grad`, `.requires_grad`, `.decay`, `.name`, `.mask`, `zero_grad()`, `apply_mask()`, `copy()`. |
| `Module` | Base class: automatic child registration; `forward(x, training=None)` / `__call__(*args, training=None)`; `backward(grad)`; `train()`, `eval()`, `.training`; `.rng`, `seed(seed)`; `parameters()`, `named_parameters()`, `buffers()`, `named_buffers()`, `modules()`, `named_modules()`, `register_buffer()`, `register_parameter()`; `state_dict()`, `load_state_dict(state, strict=True)`; `count_params(trainable_only=True)`, `zero_grad()`, `auxiliary_loss()`. |
| `Layer(Module)` | Legacy-compatible base with `params`/`grads` dict views. |
| `ModuleList(modules=None)` | Ordered container with list-like operations. |
| `Model(loss=None, optimizer=None, name=None)` | Trainable model base. |
| `Sequential(layers=None, loss=None, optimizer=None, name=None)` | Linear stack; uncompiled unless a loss is supplied. |
| `NeuralNetwork(layers, loss=None, optimizer=None, name=None)` | Legacy-compatible model over a list of layers (defaults to Adam when a loss is given without an optimizer). |

### `Model` methods

| Method | Summary |
| --- | --- |
| `compile(optimizer=None, loss=None, metrics=None, l1=0.0, l2=0.0)` | Attach optimizer, loss, metrics and L1/L2 regularization. Strings/instances/classes accepted. |
| `fit(X, y=None, epochs=100, batch_size=32, val=None, log_every=10, *, validation_split=0.0, shuffle=True, callbacks=None, scheduler=None, early_stopping=None, clipnorm=None, clipvalue=None, gradient_accumulation_steps=1, seed=None, verbose=1, restore_best_weights=True, validation_freq=1, parallel=None)` | Train via `Trainer`; returns `History`. |
| `train_step(x, y)` | One optimizer step on a batch; returns scalar total loss. |
| `predict(x, batch_size=None)` | Eval-mode forward; returns raw outputs/logits. |
| `evaluate(x, y, batch_size=None, return_metrics=False, metrics=None)` | Mean total loss, or dict with `loss`, `data_loss`, `aux_loss` and metrics. `loss` includes regularization (fixed in this release). |
| `compute_loss(pred, y)` | Returns `(data_loss, grad_pred)`. |
| `total_auxiliary_loss()` | Sum of `auxiliary_loss()` over all submodules. |
| `regularization_loss(add_grads=False)` | L1/L2 penalty on `decay=True` parameters; optionally adds gradients. |
| `loss_and_gradients(x, y, training=True)` | Zeroes grads, forward/backward, adds regularization; returns `{"loss", "data_loss", "aux_loss", "reg_loss", "output"}`. |
| `summary(input_shape=None, print_fn=print)` | Prints and returns table of modules, output shapes and parameter counts; shared params deduped. |
| `save(path, include_optimizer=True)` | Save `.npz` archive. |
| `load(path, strict=True, load_optimizer=True)` | Load weights into this instance. |
| `export(path, include_optimizer=False)` | Save without optimizer state. |
| `prune(amount, dim=None, method="magnitude", include_bias=False, accumulate=True)` | Mask-based pruning. |
| `get_config()` / `from_config(config)` | JSON-serializable architecture description. |

### `Module` state and serialization

`save_model(model, path, include_optimizer=True)`,
`load_model(path, strict=True)`,
`load_model_weights(model, path, strict=True, load_optimizer=True)`,
`layer_to_config(layer)`, `layer_from_config(config)`,
`layers_from_config(configs)`.

### Operations and initialization

- Stability: `sigmoid`, `softmax(x, axis=-1)`, `log_softmax(x, axis=-1)`,
  `one_hot(labels, num_classes)`.
- Convolution: `im2col`, `col2im`,
  `conv_output_size(size, kernel, stride=1, padding=0, dilation=1)`,
  `conv2d_forward(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)`,
  `conv2d_backward(grad_output, cache)`.
- Init: `KNOWN_INITS`, `resolve_init_name(init)`, `compute_fans(shape, fan_in=None, fan_out=None)`,
  `initialize_weights(shape, init="he", rng=None, fan_in=None, fan_out=None, gain=1.0, scale=None, value=None)`,
  `xavier_normal`, `xavier_uniform`, `he_normal`, `he_uniform`, `lecun_normal`,
  `lecun_uniform`, `orthogonal(shape, rng=None, gain=1.0)`, `zeros`, `ones`,
  `constant`, `normal`, `uniform`.
- Regularization helpers: `l1_penalty`, `l2_penalty`.

### Gradient checking

- `numerical_gradient(func, x, eps=1e-6)` — central differences.
- `grad_check_layer(layer, x, grad_output=None, eps=1e-6, rtol=1e-5, atol=1e-7, training=True, seed=0)`.
- `grad_check_model(model, x, y, eps=1e-6, rtol=1e-5, atol=1e-7, training=True, max_params=None)`.
- `format_grad_check(report)` — human-readable summary.

Reports contain `passed`, `max_abs_error`, `max_rel_error`, `num_checked`,
`non_smooth`, `failures`. Non-smooth points (e.g. ReLU kinks) are detected via
forward/backward finite-difference disagreement and excluded from failures.

---

## Layers (`numpyforge.layers`)

`Dense`, `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `Softmax`, `GELU`, `Identity`,
`get_activation`, `Dropout`, `BatchNorm`, `LayerNorm`, `Flatten`, `Conv2D`,
`MaxPool2D`, `AvgPool2D`, `GlobalAveragePooling2D`, `Embedding`,
`MultiHeadAttention`, `TransformerBlock`, `Residual`, `ResidualMLPBlock`,
`resolve_norm`.

All are `Module` subclasses exposing `forward(x, training=None)`,
`backward(grad)` and `get_config()`. `Conv2D` expects NHWC input and
`(kh, kw, in_channels // groups, out_channels)` weights. See
[docs/LAYERS.md](docs/LAYERS.md).

---

## Losses (`numpyforge.losses`)

`Loss`, `MSE`, `MAE`, `Huber(delta=1.0)`, `CrossEntropy(label_smoothing=0.0,
class_weights=None, ignore_index=None)`, `BinaryCrossEntropy`,
`L1Regularizer`, `L2Regularizer`, `WeightDecay`,
`register_loss`, `list_losses`, `get_loss`, `resolve_loss`.

Calling a loss returns `(loss_scalar, grad_pred)`; classification losses expect
raw logits. See [docs/LOSS_FUNCTIONS.md](docs/LOSS_FUNCTIONS.md).

---

## Optimizers (`numpyforge.optimizers`)

`Optimizer`, `SGD`, `RMSProp`, `Adam`, `AdamW`, `clip_grad_norm_`,
`clip_grad_value_`, `compute_grad_norm`, `register_optimizer`,
`list_optimizers`, `get_optimizer`, `resolve_optimizer`.

Each optimizer exposes `step(model)`, `zero_grad()` (via model), `state_dict()`
/ `load_state_dict()`, `get_config()`, and the `state_slots` property used by
memory estimation. See [docs/OPTIMIZERS.md](docs/OPTIMIZERS.md).

---

## Architectures (`numpyforge.architectures`)

- MLP: `MLP`, `DeepMLP`, `WideMLP`, `ResidualMLP`,
  `FullyConnectedClassifier`, `FullyConnectedRegressor`.
- CNN: `BasicCNN`, `DeepCNN`, `ResNetCNN`, `CNNClassifier`,
  `ResidualConvBlock`.
- Autoencoders: `Autoencoder`, `DenoisingAutoencoder`,
  `VariationalAutoencoder`.
- MoE: `DenseMoE`, `SparseMoE`, `Top1MoE`, `Top2MoE`, `ResidualMoE`,
  `HierarchicalMoE`, `CNNMoE`.
- Registry/base: `Architecture`, `register_architecture`, `get_architecture`,
  `list_architectures`, `create_architecture`.

See [docs/NEURAL_NETWORKS.md](docs/NEURAL_NETWORKS.md).

---

## Mixture of Experts (`numpyforge.moe`)

- Modules: `Router`, `Expert(..., rng=None, seed=None)`, `build_expert_factory`,
  `MoELayer`.
- Routing/dispatch: `top_k_routing`, `top1_routing`, `top2_routing`,
  `normalize_gates`, `gate_grad_to_raw_grad`, `soft_routing`, `route`,
  `group_assignments`, `sparse_dispatch_forward`, `sparse_dispatch_backward`,
  `dense_dispatch_forward`, `dense_dispatch_backward`.
- Balancing/losses: `load_balancing_loss`, `load_balancing_grad`.
- Metrics: `assignment_counts`, `router_entropy`, `router_confidence`,
  `expert_load`, `expert_utilization`, `load_imbalance`,
  `normalized_mutual_information`, `expert_specialization`,
  `routing_statistics`, `token_specialization_split`,
  `routing_visualization_data`.

See [docs/MOE_GUIDE.md](docs/MOE_GUIDE.md).

---

## Training (`numpyforge.training`)

- Core: `Trainer`, `History`, `evaluate_predictions`.
- Callbacks: `Callback`, `LambdaCallback`, `ModelCheckpoint`, `CSVLogger`,
  `BatchProgressCallback`, `CheckpointManager`, `BestModelCheckpoint`.
- Checkpoints: `save_training_checkpoint`, `load_training_checkpoint`.
- Early stopping: `EarlyStopping(monitor="val_loss", patience=..., ...)`.
- Schedulers: `LRScheduler`, `StepLR`, `ExponentialLR`, `CosineAnnealingLR`,
  `ReduceLROnPlateau`, `WarmupLR`.
- Metrics: `Metric`, `Accuracy`, `BinaryAccuracy`, `MeanSquaredError`,
  `MeanAbsoluteError`, `R2Score`, `get_metric`, `default_metrics_for_loss`,
  `compute_metrics`, `accuracy_score`, `confusion_matrix`,
  `precision_recall_f1`.

`History.history[key]` lists always match `History.epoch` in length; missing
values (e.g. skipped validation epochs) are `NaN`. See
[docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md).

---

## Data (`numpyforge.data`)

`Dataset`, `ArrayDataset`, `Subset`, `CSVDataset`, `load_csv`, `DataLoader`,
`StandardScaler`, `MinMaxScaler`, `LabelEncoder`, `OneHotEncoder`, `Normalizer`,
`compute_class_weights`, `train_test_split`, `random_horizontal_flip`,
`random_translate`, `gaussian_noise`, `mixup`, `augment_batch`.

See [docs/DATA_PIPELINE.md](docs/DATA_PIPELINE.md).

---

## Parallel (`numpyforge.parallel`)

`Backend`, `SequentialBackend`, `ThreadBackend`, `MultiprocessingBackend`,
`make_backend`, `default_num_workers`, `DataParallelRunner`,
`InferenceParallel`, `ExpertParallelExecutor`, `shard_indices`.

See [docs/PARALLEL_PROCESSING.md](docs/PARALLEL_PROCESSING.md) and
[docs/THREAD_SAFETY.md](docs/THREAD_SAFETY.md).

---

## Profiling (`numpyforge.profiling`)

`TimingResult`, `time_function`, `benchmark_forward`, `benchmark_inference`,
`benchmark_forward_backward`, `benchmark_training_step`, `benchmark_model`,
`parameter_memory`, `buffer_memory`, `gradient_memory`,
`optimizer_state_memory`,
`estimate_training_memory(model, optimizer_slots=None, itemsize=None)`,
`MemoryTracker`, `Profiler`, `LayerProfile`, `format_layer_profiles`,
`snapshot_model_state`, `restore_model_state`.

`estimate_training_memory` defaults to `model.optimizer.state_slots` when
`optimizer_slots is None`; plain SGD reports 0 optimizer bytes. See
[docs/PROFILING_AND_BENCHMARKING.md](docs/PROFILING_AND_BENCHMARKING.md).

---

## Utilities (`numpyforge.utils`)

- Validation: `check_array`, `check_finite`, `check_int`, `check_positive_int`,
  `check_probability`, `check_same_shape`.
- Random: `get_global_rng`, `get_rng`, `set_seed`.
- Logging: `get_logger`, `logger`, `set_log_level`.
- Pruning: `compute_mask`, `set_parameter_mask`, `clear_parameter_mask`,
  `prune_parameter`, `apply_pruning`, `prune_model`, `pruning_statistics`.
- Quantization: `quantize_tensor`, `dequantize`, `fake_quantize_parameter`,
  `quantize_model`, `estimate_quantized_size`.

---

## Top-level metadata

- `numpyforge.__version__ == "1.0.0"`
- `numpyforge.__all__` — 249 public names.
- `numpyforge.py.typed` — PEP 561 marker shipped in the wheel.

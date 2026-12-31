# NeuralPy Features

A catalogue of what NeuralPy 2.0.0rc2 implements, with honest notes on scope
and limitations. Every item is exercised by the test-suite (997 tests) or the
example scripts; see [docs/TEST_COVERAGE.md](docs/TEST_COVERAGE.md) and
[audit/POST_REMEDIATION_TEST_REPORT.md](audit/POST_REMEDIATION_TEST_REPORT.md).

Legend: **Implemented** = works as documented and tested; **Limited** = works
with documented constraints; **Not implemented** = intentionally out of scope.

---

## 1. Core engine

| Feature | Status | Notes |
| --- | --- | --- |
| Pure-NumPy execution | Implemented | Only `numpy>=1.24` at runtime. |
| Explicit forward/backward modules | Implemented | No autograd; each module implements `backward`. |
| Automatic parameter/module registration | Implemented | Assigning `Parameter`/`Module` attributes registers them. |
| Buffers, persistent state dicts | Implemented | `register_buffer`, `state_dict`, `load_state_dict(strict=)`. |
| Per-module RNG streams | Implemented | `seed=`, `rng=`, `Module.seed()`, `utils.random`. |
| `.npz` serialization (no pickle) | Implemented | JSON metadata + arrays; shape/dtype validation; legacy mapping. |
| Architecture config round-tripping | Implemented | `get_config`/`from_config`, `layer_to_config`/`layer_from_config`. |
| Gradient checking | Implemented | Central differences, kink detection (`non_smooth`). |
| Regularization (L1/L2) | Implemented | Applied to `decay=True` parameters. |
| Model summary | Implemented | Shared parameters counted once across rows. |

See [docs/ARCHITECTURE.md](docs/architecture.md), [docs/MATHEMATICAL_FOUNDATIONS.md](docs/MATHEMATICAL_FOUNDATIONS.md).

---

## 2. Layers

Implemented in `neuralpy.layers` (all `Module` subclasses, serializable where
registered):

- **Dense / activations:** `Dense`, `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`,
  `Softmax`, `GELU`, `Identity` (`get_activation` helper).
- **Normalization:** `BatchNorm` (biased running variance during training,
  `track_running_stats`), `LayerNorm` (normalizes trailing axes).
- **Regularization:** `Dropout` (inverted dropout; `p` validated to `[0, 1)`).
- **Shape:** `Flatten`.
- **Convolution / pooling:** `Conv2D` (NHWC, groups, stride, padding, dilation),
  `MaxPool2D`, `AvgPool2D`, `GlobalAveragePooling2D`.
- **Embedding / attention:** `Embedding`, `MultiHeadAttention` (self-attention,
  causal mask, keep-mask), `TransformerBlock` (pre-norm).
- **Residual:** `Residual`, `ResidualMLPBlock` (serializes `norm=None`
  correctly after remediation).

See [docs/LAYERS.md](docs/LAYERS.md), [docs/ACTIVATIONS.md](docs/ACTIVATIONS.md),
[docs/ATTENTION_AND_TRANSFORMERS.md](docs/ATTENTION_AND_TRANSFORMERS.md),
[docs/CNN_GUIDE.md](docs/CNN_GUIDE.md).

---

## 3. Losses

- Regression: `MSE`, `MAE`, `Huber(delta=1.0)`.
- Classification: `CrossEntropy` (label smoothing, class weights,
  `ignore_index`, soft targets), `BinaryCrossEntropy` — both take **raw
  logits**.
- Regularization: `L1Regularizer`, `L2Regularizer`, `WeightDecay`.
- Registry: `register_loss`, `get_loss`, `list_losses`, `resolve_loss`.

See [docs/LOSS_FUNCTIONS.md](docs/LOSS_FUNCTIONS.md).

---

## 4. Optimizers

- `SGD` (momentum, dampening, Nesterov, weight decay).
- `RMSProp` (alpha, eps, momentum, centered, weight decay).
- `Adam`, `AdamW` (betas, eps, weight decay, AMSGrad; AdamW decouples decay).
- Gradient clipping helpers (`clip_grad_norm_`, `clip_grad_value_`,
  `compute_grad_norm`).
- Registry: `register_optimizer`, `get_optimizer`, `list_optimizers`,
  `resolve_optimizer`.
- `Optimizer.state_slots` exposes the number of state arrays per parameter for
  memory estimates.

See [docs/OPTIMIZERS.md](docs/OPTIMIZERS.md).

---

## 5. Architectures

- **MLP family:** `MLP`, `DeepMLP`, `WideMLP`, `ResidualMLP`,
  `FullyConnectedClassifier`, `FullyConnectedRegressor`, `ResidualMLPBlock`.
- **CNN family:** `BasicCNN`, `DeepCNN`, `ResNetCNN`, `CNNClassifier`,
  `ResidualConvBlock`.
- **Autoencoders:** `Autoencoder`, `DenoisingAutoencoder`,
  `VariationalAutoencoder` (reparameterization, beta-weighted KL).
- **MoE family:** `DenseMoE`, `SparseMoE`, `Top1MoE`, `Top2MoE`,
  `ResidualMoE`, `HierarchicalMoE`, `CNNMoE`.
- Registry: `register_architecture`, `get_architecture`,
  `list_architectures`, `create_architecture`.

See [docs/NEURAL_NETWORKS.md](docs/NEURAL_NETWORKS.md),
[docs/VAE_GUIDE.md](docs/VAE_GUIDE.md), [docs/MOE_GUIDE.md](docs/MOE_GUIDE.md).

---

## 6. Mixture of Experts (`neuralpy.moe`)

| Feature | Status | Notes |
| --- | --- | --- |
| Top-k / soft routing, normalization | Implemented | `Router`, `top_k_routing`, `soft_routing`, `normalize_gates`. |
| Sparse and dense dispatch | Implemented | Sparse saves compute, **not parameter storage**. |
| Load-balancing auxiliary loss | Implemented | `aux_loss_weight` default `0.01`. |
| Expert dropout seeding | Implemented (fixed) | `Expert(..., rng=, seed=)` passed to `Dropout`. |
| Per-layer activation instances | Implemented (fixed) | Deep-copies a `Layer` activation per hidden layer. |
| Capacity factor / token dropping | Not implemented | No capacity or dropping. |
| Expert-parallel execution | Limited | Sparse top-k only; see [docs/PARALLEL_PROCESSING.md](docs/PARALLEL_PROCESSING.md). |

See [docs/MOE_GUIDE.md](docs/MOE_GUIDE.md).

---

## 7. Training & callbacks (`neuralpy.training`)

- `fit` / `Trainer` supporting shuffle, validation split/freq, gradient
  accumulation, clipping, regularization, parallel runner, seed.
- `History` with aligned per-epoch metric lists (NaN-padded when
  `validation_freq > 1`); `EarlyStopping`, `ModelCheckpoint`,
  `BestModelCheckpoint`, `CheckpointManager`, `CSVLogger`, `LambdaCallback`,
  `BatchProgressCallback`.
- `Trainer.save_checkpoint` / `load_checkpoint` and `save_training_checkpoint`
  / `load_training_checkpoint` for resumable training state.
- Schedulers: `StepLR`, `ExponentialLR`, `CosineAnnealingLR`,
  `ReduceLROnPlateau` (requires validation and `validation_freq=1`),
  `WarmupLR`.
- Metrics: `Accuracy`, `BinaryAccuracy`, `MeanSquaredError`,
  `MeanAbsoluteError`, `R2Score`, plus `confusion_matrix`,
  `precision_recall_f1`, `accuracy_score`, `compute_class_weights`,
  `evaluate_predictions`.

See [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md),
[docs/CHECKPOINTS_AND_SERIALIZATION.md](docs/CHECKPOINTS_AND_SERIALIZATION.md).

---

## 8. Data utilities (`neuralpy.data`)

- `Dataset`, `ArrayDataset`, `Subset`, `CSVDataset`, `load_csv`.
- `DataLoader` (batching, shuffle with seed; used in manual loops — `fit` takes
  arrays).
- `StandardScaler`, `MinMaxScaler`, `LabelEncoder`, `OneHotEncoder`,
  `Normalizer`, `train_test_split`.
- Augmentations: `random_horizontal_flip`, `random_translate`, `gaussian_noise`,
  `mixup`, `augment_batch`.

See [docs/DATA_PIPELINE.md](docs/DATA_PIPELINE.md).

---

## 9. Parallel processing (`neuralpy.parallel`)

- Backends: `SequentialBackend`, `ThreadBackend`, `MultiprocessingBackend`
  (`spawn`), `make_backend`, `default_num_workers`, `shard_indices`.
- `DataParallelRunner` (gradient accumulation), `InferenceParallel`,
  `ExpertParallelExecutor`.
- Parity is verified for deterministic MLPs; BatchNorm running stats,
  dropout/VAE randomness and MoE auxiliary losses have documented caveats.
- A single stateful module instance (e.g. `MoELayer`) is **not** safe for
  concurrent forward/backward across threads.

See [docs/PARALLEL_PROCESSING.md](docs/PARALLEL_PROCESSING.md),
[docs/THREAD_SAFETY.md](docs/THREAD_SAFETY.md).

---

## 10. Profiling & memory (`neuralpy.profiling`)

- `time_function`, `benchmark_forward`, `benchmark_inference`,
  `benchmark_forward_backward`, `benchmark_training_step`, `benchmark_model`.
- `Profiler`, `LayerProfile`, `format_layer_profiles`.
- `parameter_memory`, `buffer_memory`, `gradient_memory`,
  `optimizer_state_memory`, `estimate_training_memory` (uses
  `Optimizer.state_slots`; `optimizer_slots=None` default), `MemoryTracker`.
- `snapshot_model_state` / `restore_model_state` used around benchmarks.

See [docs/PROFILING_AND_BENCHMARKING.md](docs/PROFILING_AND_BENCHMARKING.md),
[docs/benchmarks.md](docs/benchmarks.md).

---

## 11. Utilities (`neuralpy.utils`)

- Validation helpers: `check_array`, `check_finite`, `check_int`,
  `check_positive_int`, `check_probability`, `check_same_shape`.
- RNG helpers: `get_global_rng`, `get_rng`, `set_seed`.
- Logging: `get_logger`, `logger`, `set_log_level`.
- Pruning (mask-based, no storage/speed benefit): `compute_mask`,
  `set_parameter_mask`, `clear_parameter_mask`, `prune_parameter`,
  `apply_pruning`, `prune_model`, `pruning_statistics`.
- Quantization (fake/simulated): `quantize_tensor`, `dequantize`,
  `fake_quantize_parameter`, `quantize_model`, `estimate_quantized_size`.

---

## 12. Stability, reproducibility, compatibility

| Area | Status | Notes |
| --- | --- | --- |
| Numerically stable softmax/log-softmax | Implemented | Max-shifted; all-`-inf` rows return zeros/`-inf` (fixed). |
| Stable cross-entropy / BCE | Implemented | Log-softmax and `logaddexp` formulations. |
| Deterministic seeded training | Implemented | For deterministic layers, seeds and single-threaded execution. |
| Seeded MoE dropout | Implemented (fixed) | `Expert`/`MoELayer` propagate the seeded RNG. |
| Thread safety of shared stateful layers | Limited | Separate instances are independent; one `MoELayer` instance must not be shared concurrently. |
| Python 3.9–3.14 support | Verified | The 1.0.1 matrix passed the full 830-test suite, 8 examples and compatibility smoke in local Docker and remote GitHub Actions CI across 9 Python/NumPy combinations; the 1.0.2 tree runs 875 tests locally and the same CI matrix on release. Python 3.9 runs on `ubuntu-22.04`. |
| pip install / wheel / sdist | Verified | Pure-Python wheel (`neuralpy_framework-1.0.2-py3-none-any.whl`) with `py.typed` and `LICENSE`; minimal sdist; both pass `twine check` and clean-venv installs. `1.0.2` is released to TestPyPI with production PyPI publication intentionally disabled. |
| Benchmark-driven performance | Implemented | Chunked optimizer updates, fused loss fast paths, streaming classification evaluation, and wide-output Dense fast paths; see [Benchmarks](docs/benchmarks.md). |
| PyTorch baseline comparison | Optional | Benchmark script skips gracefully when PyTorch is absent. |

---

## 13. Intentionally out of scope

- Automatic differentiation, GPU/CUDA kernels, mixed precision.
- Sparse tensor storage or speedups for pruning/quantization.
- MoE capacity factors / token dropping.
- ONNX/TorchScript export, distributed multi-node training.
- Pickle-based serialization.

See [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md).

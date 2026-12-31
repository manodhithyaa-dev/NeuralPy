# Project Structure

This page maps the actual NeuralPy 2.0.0rc2 repository layout so contributors
know where code, tests, examples and documentation belong. It reflects the
source tree plus `pyproject.toml`/`MANIFEST.in` in this checkout.

## Top level

```text
.
├── README.md / USAGE_GUIDE.md     # overview and detailed usage/API guide
├── DEVELOPMENT_STATUS.md          # phase status, tests/benchmarks, remaining work
├── CONTRIBUTING.md                # contribution workflow and review checklist
├── DEVELOPMENT_SETUP.md           # virtualenv, install, test, example commands
├── LICENSE                        # MIT
├── pyproject.toml                 # setuptools metadata, extras, pytest config
├── MANIFEST.in                    # files included in source distributions
├── .gitignore                     # virtualenvs, caches, build outputs, checkpoints
├── docs/                          # Markdown guides (including this file)
├── neuralpy/                      # installable Python package
├── native/cpp/                    # optional C++17 CPU engine (CMake + pybind11)
├── native/cuda/                   # optional CUDA GPU engine (CMake + nvcc + cuBLAS)
├── scripts/                       # optional native/CUDA build helpers
├── tests/                         # pytest suite (997 tests at v2.0.0rc2)
├── examples/                      # runnable example scripts
├── benchmarks/                    # benchmark scripts and recorded JSON results
├── legacy/                        # untouched original implementation + Iris fixtures
└── audit/                         # audit/remediation reports and evidence logs
```

`setuptools.build_meta` (`setuptools>=77.0`) is the build backend and finds
packages matching `neuralpy*`. `neuralpy/py.typed` ships as package data.
The distribution name is `neuralpy-framework` and the import package is
`neuralpy`. The only runtime dependency is `numpy>=1.24`; extras are `dev`
(`pytest>=7.0`, plus `tomli>=2.0` on Python < 3.11), `build` (`build>=1.0`,
`twine>=5.0`, `wheel`, `setuptools>=77.0`) and `native` (`pybind11>=2.11`;
optional C++ CPU engine build only).

## `neuralpy/` package tree

```text
neuralpy/
├── __init__.py               # re-exports 292 public names; __version__ = "2.0.0rc2"
├── py.typed                  # PEP 561 marker
├── backends/                 # config.py, base.py, numpy_backend.py,
│                             # native_backend.py, cuda_backend.py,
│                             # hybrid_backend.py, auto.py, memory.py,
│                             # device.py, __init__.py
│                             # (optional untracked _neuralpy_cpu*.so /
│                             #  _neuralpy_cuda*.so after build)
├── core/                     # parameter.py, layer.py, model.py, operations.py,
│                             # initialization.py, gradients.py, serialization.py
├── layers/                   # __init__.py, dense.py, activations.py, dropout.py,
│                             # batchnorm.py, layernorm.py, flatten.py, convolution.py,
│                             # pooling.py, embedding.py, attention.py, residual.py
├── losses/                   # __init__.py, base.py, regression.py,
│                             # classification.py, regularization.py
├── optimizers/               # __init__.py, base.py, sgd.py, rmsprop.py, adam.py, adamw.py
├── architectures/            # __init__.py, base.py, registry.py, mlp.py, cnn.py,
│                             # resnet.py, autoencoder.py, vae.py, moe.py, hierarchical_moe.py
├── moe/                      # __init__.py, router.py, routing.py, expert.py, dispatch.py,
│                             # balancing.py, metrics.py, moe.py
├── training/                 # __init__.py, trainer.py, callbacks.py, early_stopping.py,
│                             # scheduler.py, checkpoint.py, metrics.py
├── data/                     # __init__.py, dataset.py, dataloader.py,
│                             # preprocessing.py, augmentation.py
├── parallel/                 # __init__.py, backend.py, worker.py, data_parallel.py,
│                             # inference_parallel.py, expert_parallel.py
├── profiling/                # __init__.py, benchmarks.py, memory.py, profiler.py
└── utils/                    # __init__.py, validation.py, random.py, logging.py,
                              # pruning.py, quantization.py
```

### Core (`neuralpy/core`)

- `parameter.py`: `Parameter` holds float `data`, accumulated `grad`,
  `requires_grad`, `decay`, `name`, and an optional pruning `mask`.
- `layer.py`: `Module` (automatic registration of parameters/modules/buffers,
  traversal, `train`/`eval`, per-module RNG, state dicts, `forward`/`backward`
  dispatch), `Layer` (adds legacy `params`/`grads` views), `ModuleList`.
- `model.py`: `Model` (`compile`, losses/aux/regularization, `fit`, `predict`,
  `evaluate`, `train_step`, `summary`, save/load, `prune`), `Sequential`,
  `NeuralNetwork`.
- `operations.py`: `sigmoid`, `softmax`, `log_softmax`, `one_hot`, `im2col`,
  `col2im`, `conv_output_size`, `conv2d_forward`, `conv2d_backward`.
- `initialization.py`: `KNOWN_INITS`, `initialize_weights`, `compute_fans`,
  `resolve_init_name`, and the xavier/he/lecun/orthogonal/zeros/ones/constant/
  normal/uniform initializers.
- `gradients.py`: `numerical_gradient`, `grad_check_layer`, `grad_check_model`,
  `format_grad_check`.
- `serialization.py`: `layer_to_config`, `layer_from_config`,
  `layers_from_config`, `save_model`, `load_model`, `load_model_weights`;
  `.npz` archives with JSON `__meta__`, weights, optimizer state and masks.

### Feature subpackages

- **`layers`**: `Dense`; activations `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`,
  `Softmax`, `GELU`, `Identity`, `get_activation`; `Dropout`; `BatchNorm`;
  `LayerNorm`; `Flatten`; `Conv2D`; `MaxPool2D`, `AvgPool2D`,
  `GlobalAveragePooling2D`; `Embedding`; `MultiHeadAttention`,
  `TransformerBlock`; `Residual`, `ResidualMLPBlock`, `resolve_norm`.
- **`losses`**: `Loss` base and registry (`register_loss`, `get_loss`,
  `list_losses`, `resolve_loss`); `MSE`, `MAE`, `Huber`; `CrossEntropy`,
  `BinaryCrossEntropy`; `L1Regularizer`, `L2Regularizer`, `WeightDecay`,
  `l1_penalty`, `l2_penalty`. Built-in aliases register at import time.
- **`optimizers`**: `Optimizer` base and registry (`register_optimizer`,
  `get_optimizer`, `list_optimizers`, `resolve_optimizer`), `SGD`, `RMSProp`,
  `Adam`, `AdamW`, and clipping helpers `compute_grad_norm`,
  `clip_grad_norm_`, `clip_grad_value_`. Built-ins register at import time.
- **`architectures`**: `Architecture` base; MLP family (`MLP`, `DeepMLP`,
  `WideMLP`, `ResidualMLP`, `FullyConnectedClassifier`,
  `FullyConnectedRegressor`); CNN family (`BasicCNN`, `DeepCNN`, `ResNetCNN`,
  `CNNClassifier`, `ResidualConvBlock`); autoencoders (`Autoencoder`,
  `DenoisingAutoencoder`, `VariationalAutoencoder`); MoE models (`DenseMoE`,
  `SparseMoE`, `Top1MoE`, `Top2MoE`, `ResidualMoE`, `HierarchicalMoE`,
  `CNNMoE`); registry in `registry.py`.
- **`moe`**: `Router`, `Expert`, `build_expert_factory`, `MoELayer`, routing
  helpers (`route`, `top_k_routing`, `top1_routing`, `top2_routing`,
  `soft_routing`, `normalize_gates`, `gate_grad_to_raw_grad`), dispatch,
  balancing and metrics.
- **`training`**: `Trainer`, `History`; callbacks (`Callback`, `LambdaCallback`,
  `ModelCheckpoint`, `CSVLogger`, `BatchProgressCallback`); `CheckpointManager`,
  `BestModelCheckpoint`, checkpoint save/load helpers; `EarlyStopping`;
  schedulers (`LRScheduler`, `StepLR`, `ExponentialLR`, `CosineAnnealingLR`,
  `ReduceLROnPlateau`, `WarmupLR`); metrics and `evaluate_predictions`.
- **`data`**: `Dataset`, `ArrayDataset`, `Subset`, `CSVDataset`, `load_csv`,
  `DataLoader`, scalers/encoders (`StandardScaler`, `MinMaxScaler`,
  `LabelEncoder`, `OneHotEncoder`, `Normalizer`), `compute_class_weights`,
  `train_test_split`, and augmentations.
- **`parallel`**: `Backend`, `SequentialBackend`, `ThreadBackend`,
  `MultiprocessingBackend`, `make_backend`, `default_num_workers`,
  `DataParallelRunner`, `InferenceParallel`, `ExpertParallelExecutor`,
  `shard_indices`, plus spawn-safe functions in `worker.py`.
- **`backends`**: `ExecutionConfig`, `ExecutionBackend`, `NumPyBackend`,
  `NativeCPUBackend`, `CudaBackend`, `HybridBackend`, `AutoBackend`, the
  device-resident executors, backend errors (`OutOfMemoryError`, ...), memory
  helpers (`memory_manager`, `host_memory_info`, `cuda_memory_info`,
  `BufferPool`), automatic selection (`select_backend`, `plan_placement`,
  `estimate_layer_bytes`), device capability/resolution helpers
  (`device_capabilities`, `get_backend`/`resolve_backend`,
  `available_devices`, `list_devices`, `normalize_device`), backend contexts
  (`use_backend`/`backend_context`, `current_backend`) and native/CUDA status
  helpers. Default remains NumPy; the C++ CPU and CUDA engines are opt-in.
- **`profiling`**: `TimingResult`, `time_function`, `benchmark_*`,
  `snapshot_model_state`/`restore_model_state`, `parameter_memory`,
  `buffer_memory`, `gradient_memory`, `optimizer_state_memory`,
  `estimate_training_memory`, `MemoryTracker`, `Profiler`, `LayerProfile`,
  `format_layer_profiles`.
- **`utils`**: validation helpers (`check_*`), `get_rng`, `get_global_rng`,
  `set_seed`, logging (`logger`, `get_logger`, `set_log_level`), pruning
  (`compute_mask`, `prune_parameter`, `apply_pruning`, `prune_model`, masks),
  and fake quantization (`quantize_tensor`, `fake_quantize_parameter`,
  `quantize_model`, `estimate_quantized_size`).

## Import flow

`utils` is a low-level dependency used by other packages: `core/layer.py` and
`core/initialization.py` import `utils.random`, and `core/model.py` imports
`utils.validation`. To avoid cycles, `core/serialization.py` imports `layers`,
`losses`, `optimizers` and `architectures` lazily inside functions, and
`Model.fit` imports `Trainer` locally. Layers, losses, optimizers and utilities
build on core; architectures, training, parallel, profiling and data compose
them. There is no autodiff engine: every backward pass is hand-written.

The top-level `neuralpy/__init__.py` imports and re-exports public symbols
from all subpackages and defines `__all__` (292 names at 2.0.0rc2).
Each subpackage defines its own `__all__`; `tests/test_packaging.py` asserts
names are unique, importable, and also present at the top level.

## `tests/`, `examples/`, `benchmarks/`, `legacy/`, `audit/`, `docs/`

- `tests/`: `conftest.py` plus `test_core.py`, `test_layers.py`,
  `test_losses_optimizers.py`, `test_architectures.py`, `test_moe.py`,
  `test_training.py`, `test_data.py`, `test_parallel.py`, `test_profiling.py`,
  `test_utils.py`, `test_packaging.py`, `test_backends.py`,
  `test_audit_regressions.py`, `test_remediation_regressions.py`,
  `test_integration_remediation.py`, `test_final_remediation.py`,
  `test_optimization_regressions.py` and `test_rebranding.py`. See
  [TESTING_GUIDE.md](TESTING_GUIDE.md).
- `examples/`: eight scripts (`classification_mlp.py`, `regression_mlp.py`,
  `cnn_demo.py`, `autoencoder_vae.py`, `moe_demo.py`, `parallel_training.py`,
  `pruning_quantization_profiling.py`, `iris_legacy.py`); each has a `main()`
  and a `__main__` guard (checked by `test_packaging.py`).
- `benchmarks/`: `common.py`, `bench_moe.py`, `bench_parallel.py`,
  `bench_pytorch_baseline.py` (skips without PyTorch), `run_all.py`,
  `bench_optimization.py`, `bench_backends.py` (optional native vs NumPy),
  `bench_execution_backends.py` (NumPy/native/CUDA/hybrid/auto), and
  JSON reports under `results/` (including the immutable
  `optimization_baseline.json`, `optimization_final.json`,
  `native_backend.json` and `execution_backends.json`).
- `legacy/`: untouched `neural_network.py` and `main.py` plus `iris_model.npz`
  and `iris_preprocessing.npz`. Tests assert the legacy scripts do not import
  `neuralpy` and that `NeuralNetwork` reproduces the legacy Iris logits.
- `audit/`: `BUG_AUDIT_REPORT.md`, `BUG_SUMMARY.md`, `BASELINE_REPORT.md`,
  `REMEDIATION_PLAN.md`, `TEST_COVERAGE_GAPS.md`, `PROGRESS.md`,
  `AUDIT_EXECUTION_LOG.md`, and `evidence/`.
- `docs/`: deep-dive guides (architecture, API reference, layers, losses,
  optimizers, initialization, regularization, gradient validation, numerical
  stability, packaging/release, FAQ) plus the contributor docs
  [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md),
  [CODING_STANDARDS.md](CODING_STANDARDS.md),
  [TESTING_GUIDE.md](TESTING_GUIDE.md),
  [ADDING_NEW_LAYERS.md](ADDING_NEW_LAYERS.md),
  [ADDING_NEW_OPTIMIZERS.md](ADDING_NEW_OPTIMIZERS.md) and
  [DEBUGGING_GUIDE.md](DEBUGGING_GUIDE.md). Start with
  [CONTRIBUTING.md](../CONTRIBUTING.md) and
  [DEVELOPMENT_SETUP.md](../DEVELOPMENT_SETUP.md).

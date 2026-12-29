# Examples Guide

The repository ships eight runnable scripts in [`examples/`](../examples/).
Each script is self-contained, inserts the repository root into `sys.path`, uses
synthetic or bundled data (no network access), and exits with status 0 in the
reference environment (Python 3.14.4, NumPy 2.5.5). Run them from the
repository root after installing the package (see
[Installation](INSTALLATION.md)):

```bash
.venv/bin/python examples/regression_mlp.py
# or, with the package installed / virtual environment activated:
python examples/regression_mlp.py
```

All eight scripts together finish in a few seconds on CPU. Exact timings and
some floating-point values vary slightly by machine and NumPy build.

| Example | What it demonstrates | Key concepts |
| --- | --- | --- |
| [`regression_mlp.py`](../examples/regression_mlp.py) | Train an MLP regressor on 600 synthetic samples with validation, early stopping, `StepLR`, `CSVLogger`, and save/load verification. | `MLP`, callbacks, scheduler, `.npz` model archive |
| [`classification_mlp.py`](../examples/classification_mlp.py) | Three-class tabular classifier with `BatchNorm`, `Dropout`, `CrossEntropy`, stratified splits, probabilities, metrics, and confusion matrix. | `Sequential`, `compile`, `fit`, `evaluate`, `Softmax` |
| [`cnn_demo.py`](../examples/cnn_demo.py) | Classify synthetic 8×8 horizontal-vs-vertical brightness patterns with channels-last inputs. | `CNNClassifier`, `Conv2D`, pooling, `Flatten`, `predict_classes` |
| [`autoencoder_vae.py`](../examples/autoencoder_vae.py) | Train a plain autoencoder, denoising autoencoder, and VAE on a nonlinear 2-D manifold embedded in 8-D. | `Autoencoder`, `DenoisingAutoencoder`, `VariationalAutoencoder`, latent codes, ELBO |
| [`moe_demo.py`](../examples/moe_demo.py) | Train a top-2 `SparseMoE` classifier, inspect routing statistics and specialization, and use standalone `MoELayer`. | `SparseMoE`, routing stats, auxiliary loss |
| [`parallel_training.py`](../examples/parallel_training.py) | Compare sequential, thread, and process backends for data-parallel training and parallel inference against a single-process reference. | `DataParallelRunner`, `InferenceParallel`, spawn backend caveats |
| [`pruning_quantization_profiling.py`](../examples/pruning_quantization_profiling.py) | Magnitude pruning, mask persistence on reload, simulated quantization, profiling, memory accounting, and per-layer timing. | `model.prune`, `quantize_model`, `Profiler`, `benchmark_model` |
| [`iris_legacy.py`](../examples/iris_legacy.py) | Build the matching legacy `NeuralNetwork`, load `legacy/iris_model.npz`, and verify exact logits against `legacy/neural_network.py`. | `NeuralNetwork`, legacy weights, preprocessing arrays |

---

## 1. `regression_mlp.py`

Trains a 6→32→16→1 `MLP` with Adam, L2 regularization, validation data a
`StepLR` scheduler, `CSVLogger`, and `EarlyStopping`. It then saves the model,
reloads it with `load_model`, compares predictions, and prints validation RMSE
and the first CSV rows.

Expected highlights:

```text
Training MLP for 25 epochs on 480 samples
...
Epochs run: 25  best epoch: 25
Reloaded model predictions match (max diff 0.0e+00)
Validation RMSE: 0.0839
```

What to look for: `History` keys include `loss`, `data_loss`, `reg_loss`, `lr`,
`time`, and validation entries; `lr` halves at epochs 10 and 20 (`0.01 → 0.005
→ 0.0025`). The saved model reproduces the original predictions exactly.

## 2. `classification_mlp.py`

Builds a `Sequential` model (`Dense → BatchNorm → ReLU → Dropout → Dense →
ReLU → Dense`) for three Gaussian clusters in 8 dimensions, with a stratified
70/15/15 train/validation/test split. It reports test metrics, probability row
sums, a confusion matrix, macro precision/recall/F1, and a model summary.

Expected highlights:

```text
Test metrics: {'loss': 0.0575, 'data_loss': 0.0527, 'aux_loss': 0.0, 'accuracy': 1.0}
Predicted probability row sums (first 3): [1.0, 1.0, 1.0]
Macro precision/recall/F1: 1.0000 / 1.0000 / 1.0000
Total params: 931
```

What to look for: the model predicts logits, and probabilities come from
applying `Softmax` in eval mode. `model.summary()` prints layer shapes and
parameter counts (931 trainable parameters).

## 3. `cnn_demo.py`

Generates 256 synthetic 8×8×1 images: class 0 has a horizontal brightness
gradient, class 1 has a vertical gradient, plus random noise and flipping. A
`CNNClassifier` with two convolution/pooling stages, a 16-unit dense head, and
cross-entropy loss trains for 8 epochs on 200 images and is evaluated on 56
held-out images.

Expected highlights:

```text
Model: CNNClassifier
Total params: 2,322
Training CNNClassifier for 8 epochs on 200 samples
...
Test metrics: {'loss': 0.0001, 'data_loss': 0.0001, 'aux_loss': 0.0, 'accuracy': 1.0}
```

What to look for: inputs are channels-last `(N, H, W, C)`;
`input_shape=(8, 8, 1)` excludes the batch dimension. See [CNN Guide](CNN_GUIDE.md)
for low-level `Conv2D`, pooling, residual blocks, and `ResNetCNN`.

## 4. `autoencoder_vae.py`

Trains three self-supervised models on 320 samples from an 8-D nonlinear
manifold with a 2-D latent space:

1. `Autoencoder`: 40 epochs, test reconstruction MSE ~0.00362 and latent codes
   of shape `(80, 2)`.
2. `DenoisingAutoencoder`: corrupts inputs in training and reconstructs clean
   targets; clean-input MSE ~0.01756.
3. `VariationalAutoencoder`: 50 epochs with `beta=0.1`; reports `mu`/`logvar`
   shapes, prior samples of shape `(4, 8)`, and test ELBO loss ~0.17337.

Expected highlights:

```text
Autoencoder test reconstruction MSE: 0.00362
Latent codes shape: (80, 2)
Denoising autoencoder clean-input reconstruction MSE: 0.01756
VAE latent mu shape: (80, 2), logvar shape: (80, 2)
VAE prior samples shape: (4, 8)
VAE test ELBO loss: 0.17337
```

What to look for: autoencoder `fit` is called as `fit(X_train, ...)` with no
targets; `encode`/`reconstruct` and VAE `encode_distribution`/`sample` expose
the latent and generative behaviour. See [VAE Guide](VAE_GUIDE.md) and
[Neural Networks](NEURAL_NETWORKS.md).

## 5. `moe_demo.py`

Creates 600 samples from 4 clusters in 8 dimensions and trains a `SparseMoE`
with 4 experts, top-2 routing, 16-dimensional model width, and a 0.01
auxiliary-loss weight for 15 epochs. It prints routing statistics, expert token
counts/fractions, load imbalance, router entropy, historical router decisions,
and a standalone `MoELayer` forward pass.

Expected highlights:

```text
Total params: 3,368
Test metrics: {'loss': 0.0123, 'data_loss': 0.001, 'aux_loss': 0.0113, 'accuracy': 1.0}
Expert token counts: [70 86 30 54]
Load imbalance: 0.3448
Mean confidence: 0.6552 Router entropy: 0.8312
Standalone MoELayer output shape: (120, 8)
```

What to look for: `loss = data_loss + aux_loss`; token counts sum to
`num_tokens * top_k`. Sparse dispatch reduces active expert computation, not
stored parameters. See [MoE Guide](MOE_GUIDE.md) and
[Advanced Features](ADVANCED_FEATURES.md#2-mixture-of-experts-models).

## 6. `parallel_training.py`

Defines a 16→48→24→3 `MLP` regressor on deterministic synthetic data. It
trains a single-process reference for 3 epochs without shuffling, then repeats
with `DataParallelRunner` using sequential, thread, and process backends,
checking maximum weight differences and test loss. It also compares
`InferenceParallel` predictions across all three backends.

Expected highlights:

```text
backend=sequential train_time=... final_batch_loss=0.934139 test_loss=0.807046 max|dW|=0.00e+00
backend=thread     train_time=... final_batch_loss=0.934139 test_loss=0.807046 max|dW|=2.22e-16
backend=process    train_time=... final_batch_loss=0.934139 test_loss=0.807046 max|dW|=2.22e-16
...
All parallel runs matched the single-process reference.
```

What to look for: timings are machine-dependent; the loss/weights match within
floating-point rounding. Process startup and pickling overhead can make the
process backend slower on small batches. See
[Parallel Processing](PARALLEL_PROCESSING.md) and [Benchmarks](benchmarks.md).

## 7. `pruning_quantization_profiling.py`

Trains a 12→64→32→2 `MLP` regressor, evaluates baseline test MSE, prunes 50%
of weights, saves/reloads the pruned model to verify masks survive, estimates
quantized size, applies fake quantization, and prints profiling and memory
reports.

Expected highlights:

```text
Baseline: params=2978 test_mse=0.12393
After 50% magnitude pruning: masked parameters=3 mask sparsity=0.500 overall zero fraction=0.484 ...
Reloaded pruned model retains 3 masks after training.
Estimated 8-bit packed size: 3664 bytes (float weights 23040 bytes, ratio 6.29x) -- estimate only
Fake-quantized model: ... estimated_compression=6.29x test_mse=0.12429 ...
Benchmark: forward 0.040 ms, forward+backward 0.114 ms, training_step 0.160 ms
```

What to look for: masks survive reload and remain attached after training,
while arrays remain dense and float. Quantization reports estimated packed
sizes only; actual inference speed and memory are unchanged. Timing values are
machine-dependent. See [Advanced Features](ADVANCED_FEATURES.md#4-mask-based-pruning)
and [Known limitations](KNOWN_LIMITATIONS.md).

## 8. `iris_legacy.py`

Builds the legacy Iris architecture with `NeuralNetwork` (`Dense(4, 32)`,
`ReLU`, `Dense(32, 64)`, `ReLU`, `Dropout(0.1)`, `Dense(64, 32)`, `ReLU`,
`Dense(32, 3, init="xavier")`) and loads weight arrays from
`legacy/iris_model.npz` with matching preprocessing from
`legacy/iris_preprocessing.npz`. It compares logits against
`legacy/neural_network.py` on representative flower measurements.

Expected highlights:

```text
Saved class names: ['Iris-setosa', 'Iris-versicolor', 'Iris-virginica']
Max |neuralpy - legacy| logits: 0.000e+00
features=[5.1, 3.5, 1.4, 0.2] -> Iris-setosa     logits=[25.5091, -17.8181, -12.1589]
```

What to look for: the legacy archive has no metadata, so it is loaded into an
existing matching model (not with `load_model`). The representative inputs are
illustrative, not rows from the full Iris dataset. See
[Migration Guide](MIGRATION_GUIDE.md).

---

## Running all examples

From a clean repository checkout:

```bash
for example in examples/*.py; do
  python "$example" || break
done
```

To run only the fast smoke checks in CI/development, run the full test suite
and examples as described in [Testing Guide](TESTING_GUIDE.md). The package
wheel and sdist do not include `examples/`; run them from a checkout.

## Writing your own examples

Start from the [Tutorials](TUTORIALS.md) for minimal standalone snippets, or
copy a repository example and keep its structure: deterministic data (`seed`),
a small model, `verbose=0` when automated, and fixed seeds in both the model
and `fit`. See [Core Concepts](CORE_CONCEPTS.md) for conventions such as raw
logits, array inputs to `fit`, and `.npz` serialization.

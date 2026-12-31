# Introduction to NeuralPy

NeuralPy is a lightweight, modular neural-network framework built on **NumPy
alone**. It is designed for learning, small experiments, and projects where a
transparent pure-Python stack is more valuable than GPU scale.

Every layer implements its own `forward` pass and hand-written `backward` pass.
There is no autograd engine, no hidden computation graph, and no deep-learning
backend dependency: PyTorch, TensorFlow, and JAX are not required or imported by
the library.

| Item | Value |
| --- | --- |
| Current version | `2.0.0rc1` |
| Distribution name | `neuralpy-framework` |
| Python import name | `neuralpy` |
| Python versions | `>=3.9` (verified on 3.9–3.14) |
| Runtime dependency | `numpy>=1.24` (verified with 1.24.0–2.6.0 across the matrix) |
| License | MIT |
| Current release channel | `2.0.0rc1` is published on TestPyPI; production PyPI publication is intentionally disabled |

See [Installation](INSTALLATION.md) for exact install commands and
[Compatibility](COMPATIBILITY.md) for the verified environment matrix.

---

## What NeuralPy gives you

- **An explicit core.** `Parameter`, `Module`, `Layer`, `Model`, `Sequential`,
  and `NeuralNetwork` with automatic parameter registration, `state_dict`,
  training/evaluation modes, and numerical gradient checking.
- **Layers for real models.** Dense, activations, Dropout, BatchNorm,
  LayerNorm, Conv2D, pooling, Flatten, Embedding, MultiHeadAttention,
  TransformerBlock, and residual blocks.
- **Training included.** `Model.fit` and `Trainer` support validation,
  callbacks, early stopping, learning-rate schedulers, gradient clipping,
  gradient accumulation, metrics, resumable checkpoints, and deterministic
  seeding.
- **Built-in architectures.** MLP family, CNN/ResNet family, Autoencoder,
  DenoisingAutoencoder, VariationalAutoencoder, and several
  Mixture-of-Experts models.
- **Data and evaluation utilities.** Datasets, `DataLoader`, preprocessing,
  stratified splitting, image augmentation, class weights, confusion matrices,
  and precision/recall/F1 helpers.
- **Honest advanced features.** Parallel execution backends, mask-based
  pruning, simulated quantization, profiling, memory accounting, and
  `ExpertParallelExecutor`.
- **Safe-by-default serialization.** Models are saved as `.npz` archives with
  JSON metadata and named arrays; no pickle is used.

The full capability inventory is in [Features](../FEATURES.md).

---

## What NeuralPy is not

NeuralPy is deliberately honest about its boundaries. These are design
decisions, not hidden bugs:

- **No automatic differentiation.** Custom layers must implement `backward`
  themselves. Use `grad_check_layer` / `grad_check_model` to verify them.
- **Precision is opt-in.** Computation uses NumPy floating dtypes, primarily
  `float64`; `model.astype(np.float32)` switches a whole model to float32. The
  optional CUDA and hybrid backends are float32-only and opt-in; the base
  install is NumPy-only. There is no fp16/bf16 path.
- **Quantization is fake (simulated).** `quantize_model` replaces float weights
  with dequantized float values. There is no integer storage, packed kernel,
  memory saving, or speedup. `estimate_quantized_size` is only an analytical
  estimate.
- **Pruning is mask-based.** Pruned weights are zeroed and kept zero, but dense
  arrays and kernels keep their original shapes. There is no sparse storage or
  speedup.
- **MoE saves compute, not parameter memory.** Sparse dispatch skips inactive
  experts for a forward pass, yet every expert's parameters remain stored.
- **No capacity factors or token dropping in MoE.**
- **No pickle, ONNX, or TorchScript export.**

Read [Known limitations](KNOWN_LIMITATIONS.md) before choosing NeuralPy for a
production or resource-constrained workload.

---

## Who is it for?

NeuralPy is a good fit if you want to:

- learn how neural networks, backpropagation, and training loops work without
  autograd magic;
- prototype small MLPs, CNNs, autoencoders, VAEs, or MoE experiments in an
  environment where only NumPy is available;
- inspect or extend a small, readable neural-network implementation;
- run deterministic CPU examples in tests, courses, or workshops.

It is probably **not** the right tool for large-scale deep learning, GPU
training, mixed-precision inference, or workloads that need real sparse or
integer kernels.

---

## How a NeuralPy program is structured

A typical program follows this flow:

1. **Prepare arrays.** Use NumPy arrays or the helpers in `neuralpy.data`.
2. **Build a model.** Stack layers with `Sequential`, use a ready-made
   architecture such as `MLP` or `CNNClassifier`, or subclass `Module` for a
   custom layer.
3. **Compile.** Attach an optimizer, loss, metrics, and optional L1/L2
   regularization with `model.compile(...)` (many architectures compile
   themselves when constructed).
4. **Train.** Call `model.fit(X_train, y_train, ...)` and inspect the returned
   `History`.
5. **Evaluate and predict.** Use `model.evaluate(...)` for loss/metrics and
   `model.predict(...)` for raw outputs or logits.
6. **Save.** Use `model.save("model.npz")` / `load_model("model.npz")`.

A minimal end-to-end example:

```python
import numpy as np
from neuralpy import MLP

rng = np.random.default_rng(0)
X = rng.normal(size=(256, 4))
y = (X[:, 0] + X[:, 1] > 0).astype(int)

model = MLP(
    input_dim=4,
    output_dim=2,
    hidden_dims=(32, 16),
    loss="cross_entropy",
    optimizer="adam",
    lr=0.01,
    metrics=["accuracy"],
    seed=0,
)
model.fit(X[:200], y[:200], epochs=10, batch_size=32, verbose=0, seed=0)
print(model.predict(X[200:]).shape)   # (56, 2) raw logits
```

---

## Learning path

| If you want to… | Start here |
| --- | --- |
| Install NeuralPy correctly | [Installation](INSTALLATION.md) |
| Build and train your first model step by step | [Getting Started](../GETTING_STARTED.md) |
| Understand the core objects and conventions | [Core Concepts](CORE_CONCEPTS.md) |
| Follow complete regression, classification, CNN, autoencoder, VAE, and MoE tutorials | [Tutorials](TUTORIALS.md) |
| Go deeper into training controls | [Training Guide](TRAINING_GUIDE.md) |
| Explore parallelism, MoE, pruning, quantization, profiling, and extension points | [Advanced Features](ADVANCED_FEATURES.md) |
| See runnable scripts and expected results | [Examples Guide](EXAMPLES_GUIDE.md) |
| Understand the package internals | [Architecture](../ARCHITECTURE.md) and [detailed architecture](architecture.md) |
| Look up a class, function, or parameter | [API Reference](../API_REFERENCE.md) and [detailed API reference](api_reference.md) |
| Check boundaries and unsupported features | [Known limitations](KNOWN_LIMITATIONS.md) |
| Diagnose an error | [Troubleshooting](TROUBLESHOOTING.md) and [FAQ](FAQ.md) |
| Contribute to the project | [Contributing](../CONTRIBUTING.md) |

---

## Compatibility and release status at a glance

- **Python:** 3.9, 3.10, 3.11, 3.12, 3.13, and 3.14 are supported and were
  verified across the 1.0.1 compatibility matrix; the 2.0.0rc1 release runs the
  same CI matrix.
- **NumPy:** declared minimum `>=1.24`; tested across 1.24.0–2.6.0. NumPy 1.24
  is exercised on Python 3.9–3.11 because NumPy 1.24 does not support Python
  3.12+.
- **Platform:** pure Python (`py3-none-any`); the optional native CPU and CUDA
  engines are built separately and never required by `pip install`.
- **Release artifacts:** `neuralpy-framework` 2.0.0rc1 is available on TestPyPI.
  Production PyPI publication is disabled. Install from TestPyPI or from a
  local checkout.

For details, see [Compatibility](COMPATIBILITY.md) and
[Packaging and Distribution](PACKAGING_AND_DISTRIBUTION.md).

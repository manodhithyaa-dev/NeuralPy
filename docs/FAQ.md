# Frequently Asked Questions

Answers below are grounded in the repository source, the
[README](../README.md) and the [migration guide](MIGRATION_GUIDE.md). For
installation and packaging, see
[packaging and distribution](PACKAGING_AND_DISTRIBUTION.md).

## General

**Is PyTorch or TensorFlow required?**
No. NumPy is the only runtime dependency (`numpy>=1.24`); PyTorch and TensorFlow
are never imported. The optional PyTorch benchmark script skips if it is absent.

**Which Python and NumPy versions are supported?**
The package declares Python `>=3.9` (classifiers list 3.9–3.14) and
`numpy>=1.24`. The historical 1.0.1 matrix passed the then-current 830-test
suite and all examples in 9 Python/NumPy combinations across Python 3.9–3.14
(NumPy 1.24.0–2.6.0; the 1.24.0 floor is tested on Python 3.9–3.11 where NumPy
supports it). The 2.0.0rc2 tree runs 997 tests locally and exercises the same
CI matrix on release; see [COMPATIBILITY.md](COMPATIBILITY.md) for the exact run
table and exclusions.

**What license is NeuralPy under?**
MIT — see [`LICENSE`](../LICENSE). Copyright (c) 2026 NeuralPy Contributors.

**How do I run the tests and benchmarks?**
Run the test suite with `python -m pytest tests -q` and the benchmarks with
`python benchmarks/run_all.py`. The optimization workload benchmark is
`python benchmarks/bench_optimization.py --label current`.

## Models and training

**Why does `model.predict` return logits instead of probabilities?**
This matches NeuralPy's documented convention (and the legacy behaviour).
Classification losses take raw logits, so `predict` returns raw logits too.
Apply `Softmax()(logits, training=False)` for class probabilities, then
`argmax` for labels.

**Why do `CrossEntropy` / `BinaryCrossEntropy` expect raw logits?**
The losses apply their own numerically stable softmax/sigmoid internally, which
is both more stable and faster than applying an activation first. Do not put
`Softmax` or `Sigmoid` before them.

**How do I make training reproducible?**
Pass `seed=` to model/layer constructors and `fit(..., seed=...)` for batch
shuffling; `DataLoader` and augmentation helpers accept explicit seeds/RNGs.
Each module owns its own RNG stream, so creating one model does not alter
another. Exact reproducibility is guaranteed for sequential, fixed-seed,
single-process runs; thread/process execution can introduce scheduling-dependent
nondeterminism when stochastic layers draw from shared or per-replica RNGs.

**Why are dropout/validation results different between runs?**
You are likely missing a `seed=`. Pass `seed=` to constructors and
`fit(..., seed=...)`, and avoid thread/process parallelism when bit-exact
reproducibility is required.

**Why is my training loss not decreasing?**
Check the learning rate first (`lr=0.01` is a reasonable Adam starting point for
small problems), make sure classification targets are integer labels starting at
0, normalise input features, and consider `clipnorm=1.0`. `grad_check_model` can
rule out custom-layer gradient bugs.

**Why does `fit` reject my `DataLoader`?**
`fit` expects NumPy arrays. Use a manual loop with `model.train_step(xb, yb)`
for `DataLoader` batches.

**Can I use `fit` with an autoencoder?**
Yes. Call `model.fit(X, epochs=...)` without `y`; self-supervised models default
targets to `X`, and `evaluate(X)` works the same way.

**Why does changing a parameter inside a plain Python list not register it?**
Parameters and modules register automatically when assigned directly as
attributes of a `Module`. Use `ModuleList` for lists of child modules, or
`register_buffer` for persistent arrays.

## Saving and loading

**How do I save and load a model?**
NeuralPy uses `.npz` archives (no pickle):

```python
model.save("model.npz")
restored = load_model("model.npz")
```

`save_model(model, path, include_optimizer=True)` is the functional form;
`model.export(path)` is an alias of `save(..., include_optimizer=False)`.
`model.load(path)` / `load_model_weights(model, path)` load into an existing
instance.

**Why does `load_model("legacy/iris_model.npz")` fail?**
Legacy files contain no architecture metadata, so `load_model` raises
`ValueError` by design. Build the matching `NeuralNetwork([...], loss=...,
optimizer=...)` and call `model.load("legacy/iris_model.npz")` (or
`load_model_weights`). See the [migration guide](MIGRATION_GUIDE.md).

## Parallelism

**Why is my MoE slow with the process backend?**
Process pools use the `spawn` start method and serialise the model, batches and
results on every call, adding ~0.2–0.3 s of startup overhead plus per-batch
serialization cost. In this repository's benchmarks, processes were slower than
sequential for the small models tested. Prefer the thread backend unless the
work per item is heavy.

**The process backend hangs or fails to pickle my model.**
Process pools require picklable models and module-level worker functions (the
bundled helpers already are). Thread replicas only need `copy.deepcopy` support.

**Does `DataParallelRunner` match single-process training exactly?**
For deterministic per-sample losses (MSE and cross-entropy MLPs, with or without
L1/L2) yes — parity is verified in the tests. BatchNorm running-stat updates,
dropout/VAE randomness and MoE auxiliary losses on replica models are not
synchronised back to the master, so models relying on them can differ.

## Pruning, quantization and profiling

**Why doesn't pruning make my model faster or smaller?**
Pruning is mask-based over dense NumPy arrays: masked weights are zeroed and kept
zero, but matrix shapes and kernels are unchanged, so there is no sparse
storage, memory saving or speedup. `clear_parameter_mask` does not restore
zeroed values.

**Does fake quantization reduce memory or speed things up?**
No. `quantize_model` / `fake_quantize_parameter` overwrite weights with
dequantized float values; arrays stay float and kernels are ordinary float
matmuls. `estimate_quantized_size` is an analytical estimate, not the size of
the saved `.npz` archive. Use `quantize_tensor` if you want real integer codes
for offline analysis.

**Why does `estimate_training_memory` report 0 optimizer bytes for SGD?**
Plain `SGD` without momentum allocates no state arrays, and
`Optimizer.state_slots` reports `0`, so the estimate is `0`. Adam reports 2
(3 with AMSGrad), RMSProp 1–3. Pass an explicit `optimizer_slots=` to override.

## Packaging

**`ModuleNotFoundError: No module named 'neuralpy'` when running an example.**
Install the package (`pip install -e .` or `pip install .`) or run scripts from
the repository root. The example scripts insert the project root into
`sys.path`, so they also work when invoked directly from the root.

**What do `python -m build` produce?**
`dist/neuralpy_framework-2.0.0rc2-py3-none-any.whl` (pure Python) and
`dist/neuralpy_framework-2.0.0rc2.tar.gz`. See
[packaging and distribution](PACKAGING_AND_DISTRIBUTION.md).

**Why is the distribution called `neuralpy-framework` instead of `neuralpy`?**
The PyPI name `neuralpy` is occupied by an unrelated project. The distribution
name is `neuralpy-framework`; the Python import name remains `neuralpy`.

## Contributing

**How do I report a bug or propose a feature?**
Open an issue on the project's issue tracker with a minimal reproduction and
your environment details. Please follow the
[Code of Conduct](../CODE_OF_CONDUCT.md). See the [ROADMAP](../ROADMAP.md) and
[CHANGELOG](../CHANGELOG.md) for what is planned and what has shipped.

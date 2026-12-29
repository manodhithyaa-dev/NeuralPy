# NumPyForge Roadmap

**Current version:** 1.0.0 (see [`pyproject.toml`](pyproject.toml)).
**Status:** Phase 13 complete — implemented, tested, benchmarked, documented and
packaged. The items below are future enhancements, not unfinished core features.

This roadmap is grounded in the "Remaining work / possible future improvements"
section of [`DEVELOPMENT_STATUS.md`](DEVELOPMENT_STATUS.md) and the known
limitations listed in the [README](README.md#known-limitations). Nothing here is
a commitment to a version number or date; version `1.0.0` is the only released
version and is recorded in the [CHANGELOG](CHANGELOG.md).

## Guiding principles

- **NumPy only.** NumPy stays the sole runtime dependency; PyTorch and
  TensorFlow are never required.
- **Honest scope.** Features are documented with their real limitations
  (simulated quantization, mask-based pruning, no autodiff) rather than hidden.
- **Verified changes.** New behaviour ships with numerical gradient checks,
  regression tests and, where relevant, benchmarks.

## Near-term

- **Broader Python-version CI.** The package declares Python 3.9–3.14 and
  syntax-checks under 3.9 grammar, but only Python 3.14.4 was executed in the
  reference environment. Add a CI matrix that runs the suite on each declared
  version.
- **Larger end-to-end validation.** Train on real datasets (for example an
  MNIST-like set, or Iris via `legacy/main.py` when network access is
  available) and publish accuracy/loss curves beyond the current smoke tests.
- **Packaging checks in CI.** Run `python -m build`, install the wheel in a
  clean environment and import the package as part of continuous integration.
  See [`docs/PACKAGING_AND_DISTRIBUTION.md`](docs/PACKAGING_AND_DISTRIBUTION.md)
  and [`docs/RELEASE_GUIDE.md`](docs/RELEASE_GUIDE.md).

## Medium-term

- **Synchronised data-parallel replicas.** Aggregate BatchNorm running
  statistics, stochastic-layer RNG state and MoE auxiliary losses from
  `DataParallelRunner` workers back to the master so models relying on them
  match single-process training exactly.
- **Buffer synchronisation for process-based expert parallelism.**
  `ExpertParallelExecutor` currently allows one backward per forward cache and
  does not copy expert buffer updates from workers.
- **Optional BLAS thread control** for reproducible parallel benchmarks, so
  timing tables are less sensitive to the host's thread settings.
- **Wider benchmark matrix.** Bigger MoE models and longer training runs, plus a
  real PyTorch baseline run in an environment where PyTorch is installed
  (`benchmarks/bench_pytorch_baseline.py` skips cleanly without it).

## Longer-term / exploratory

- **Optional autodiff or a higher-level autograd engine.** Backward passes are
  currently hand-written per module and verified numerically; an optional
  autograd layer could ease custom-module authoring without changing the
  explicit design.
- **Real integer quantization storage and kernels**, plus sparse/pruned kernels,
  to realise the memory and speed benefits that are currently only estimated.
- **Reduced-precision (fp16/bf16) compute paths.**
- **Additional architectures and layers**, such as transposed convolution and
  sequence-generation utilities.

## Explicitly out of scope for 1.0.0

These are deliberate boundaries, documented in the README:

- No GPU support, real sparse kernels, or ONNX/TorchScript export.
- No pickle-based serialization (checkpoints are `.npz` archives with JSON
  metadata).
- Quantization remains simulated and pruning remains mask-based until real
  kernels land.

## How to contribute

See [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) for community expectations.
Feature discussions and proposals are welcome on the project issue tracker; the
[FAQ](docs/FAQ.md) answers common questions first.

# NeuralPy Roadmap

**Current version:** 2.0.0rc2 (first NeuralPy 2.x release candidate, tagged `v2.0.0rc2` and published on TestPyPI; production PyPI publication is intentionally disabled; see [`pyproject.toml`](pyproject.toml)).
**Status:** Phase 14 complete — implemented, tested, benchmarked, documented and
packaged. The items below are future enhancements, not unfinished core features.

This roadmap is grounded in the "Remaining work / possible future improvements"
section of [`DEVELOPMENT_STATUS.md`](DEVELOPMENT_STATUS.md) and the known
limitations listed in the [README](README.md#known-limitations). Nothing here is
a commitment to a version number or date. `v1.0.0`, `v1.0.1` and `v1.0.2` are
tagged and published on TestPyPI; production PyPI publication is disabled, and
the release notes are recorded in the [CHANGELOG](CHANGELOG.md). `v2.0.0rc2` adds
the native CPU, CUDA and hybrid execution backends.

## Guiding principles

- **NumPy only.** NumPy stays the sole runtime dependency; PyTorch and
  TensorFlow are never required.
- **Honest scope.** Features are documented with their real limitations
  (simulated quantization, mask-based pruning, no autodiff) rather than hidden.
- **Verified changes.** New behaviour ships with numerical gradient checks,
  regression tests and, where relevant, benchmarks.
- **Benchmark-driven performance (1.0.2).** The required wide-output workload,
  optimizer, Dense, MoE and memory benchmarks are reproducible with
  `benchmarks/bench_optimization.py`; see [docs/benchmarks.md](docs/benchmarks.md).

## Completed for the 1.0.0 release preparation

- **Cross-version CI matrix.** `.github/workflows/ci.yml` runs byte-compilation,
  the full test suite and all 8 examples on Python 3.9–3.14. Python 3.9 is
  pinned to `ubuntu-22.04` (which provides a compatible Python 3.9 toolchain),
  while 3.10–3.14 run on `ubuntu-latest`.
- **Packaging checks in CI and locally.** The package builds as distribution
  `neuralpy-framework` (import `neuralpy`), passes `twine check`, and is
  installed from both wheel and minimal sdist in clean environments.
- **Trusted Publishing workflow.** `.github/workflows/release.yml` triggers
  only on `vMAJOR.MINOR.PATCH` tags, builds in a separate job, publishes to
  TestPyPI, and requires manual approval for the protected `pypi` environment.
  See [`docs/PACKAGING_AND_DISTRIBUTION.md`](docs/PACKAGING_AND_DISTRIBUTION.md)
  and [`docs/RELEASE_GUIDE.md`](docs/RELEASE_GUIDE.md).

## Near-term

- **Larger end-to-end validation.** Train on real datasets (for example an
  MNIST-like set, or Iris via `legacy/main.py` when network access is
  available) and publish accuracy/loss curves beyond the current smoke tests.
- **Broader dependency testing.** The 1.0.1 compatibility matrix (local Docker
  and remote GitHub Actions CI) exercises the declared lower bound
  `numpy==1.24.0` on Python 3.9–3.11 and the latest compatible NumPy (up to
  2.6.0) on Python 3.9–3.14; intermediate NumPy releases are not individually
  pinned.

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

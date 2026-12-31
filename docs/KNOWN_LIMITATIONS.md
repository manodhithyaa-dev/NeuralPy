# Known Limitations

This is an honest list of NeuralPy's limitations, grounded in the source and
the audit reports under `audit/`. It is not a list of bugs; the confirmed
defects and their resolutions are recorded in `audit/BUG_AUDIT_REPORT.md`.

## Modelling and training

* **No autograd.** Backward passes are written by hand per module; there is no
  automatic differentiation engine (`docs/architecture.md`).
* **Precision is opt-in.** Parameters default to `float64`; `model.astype(np.float32)`
  switches a whole model to float32. The CUDA and hybrid backends are
  float32-only; float64 tensors on a GPU backend warn and run on the CPU/NumPy
  path. There is no fp16/bf16 path. `sigmoid` computes in at least `float64`, so
  parameterised layers promote `float32` activations to `float64`; parameter-free
  transforms such as `ReLU`, `Tanh`, `softmax` and `log_softmax` preserve the
  input floating dtype.
* **No capacity / token dropping in MoE.** There is no `capacity` or
  `drop_tokens` handling anywhere under `neuralpy/moe`.
* **MoE saves compute, not storage.** Sparse dispatch skips inactive experts
  computationally, but all expert parameters are stored regardless
  (`neuralpy/moe/moe.py` docstring).

## Execution backends (NeuralPy 2.x)

* **Native CPU and CUDA backends are optional and opt-in.** The base wheel does
  not ship compiled extensions; `device="cpu"`/`"cuda"`/`"hybrid"` fall back to
  NumPy with an explicit reason (or raise with `strict=True`) unless
  `scripts/build_native.py` / `scripts/build_cuda.py` have been run. The default
  backend remains NumPy.
* **Native kernels support float32 and float64.** Accelerated paths require
  contiguous arrays of a single floating dtype (and `int64` labels for
  cross-entropy); unsupported dtypes, non-contiguous layouts, mixed dtypes,
  unusual axes or custom subclasses fall back to the reference implementation.
  Custom layers/losses/optimizers always use their Python implementations unless
  they implement backend dispatch themselves.
* **CUDA/hybrid are float32-only and workload-dependent.** The CUDA backend
  performs genuine GPU computation (cuBLAS + CUDA kernels) and the device-resident
  executor keeps parameters, activations and optimizer state on the GPU, but
  host/device transfer cost means it is only faster than the CPU on sufficiently
  large batches/models. `device="auto"` avoids the GPU for small or float64
  models. No universal speedup is claimed; see [benchmarks.md](benchmarks.md).
* **Hybrid does not remove the RAM limit.** Layer-level placement keeps the part
  of a model that fits in VRAM on the GPU, but host RAM still holds the
  CPU-placed parameters and activations.
* **The device-resident executor supports a layer subset.** `Dense` plus
  `ReLU`/`LeakyReLU`/`Sigmoid`/`Tanh`/`GELU`/`Softmax` (last axis). It is used
  by `Sequential` and the `MLP`-family architectures for 2-D inputs; other
  layers and higher-rank inputs fall back to per-op dispatch, which is correct
  but pays per-op transfers.
* **Thread configuration is process-global.** OpenMP worker counts and
  OpenBLAS thread counts are set process-wide; multiple `NativeCPUBackend`
  instances with different `cpu_threads` share the last applied setting. A
  single `NativeCPUBackend` can be shared, and calls release the GIL, but
  concurrent native calls compete for the same worker pools. See
  [THREAD_SAFETY.md](THREAD_SAFETY.md).
* **BLAS discovery is best-effort.** The loader looks for runtime CBLAS
  symbols in system libraries, NumPy/SciPy wheels and the process, and falls
  back to a built-in OpenMP GEMM when none is found. `NEURALPY_BLAS_LIB` can
  point to a specific library; mismatched ABI/thread-control symbols are not
  used.
* **Offload/prefetch config fields are advisory.** `gpu_memory_fraction` is
  honoured by the hybrid placement budget and the memory manager;
  `allow_offloading`, `allow_prefetch` and `async_transfers` are validated and
  serialized but do not yet change scheduling (transfers are synchronous).

## Compression

* **Fake (simulated) quantization.** `quantize_model` overwrites weights with
  their dequantized float values; there is no int8 storage layout, no packed
  integer kernel and no runtime speedup. `estimate_quantized_size` is a
  planning estimate only (`neuralpy/utils/quantization.py`).
* **Mask-based pruning.** Pruned weights are set to zero and a boolean mask is
  attached to the `Parameter`; layer shapes never change, so dense NumPy
  matrix multiplications are **not** faster (`neuralpy/utils/pruning.py`).

## Behaviour caveats

* **`BatchNorm(track_running_stats=False)` is batch-size dependent.** In eval
  mode this layer still uses batch statistics, so chunked `predict` /
  `evaluate` differ from the full-batch result (audit concern #1).
* **`from_config` is non-deterministic.** It re-initialises weights from the
  global RNG; use `load_model` to restore exact weights.
* **`evaluate` loss includes regularization.** This matches the README after
  the BUG-006 fix; older documentation may say otherwise.
* **`grad_check` non-smooth exclusion** uses a fixed relative threshold; see
  [GRADIENT_VALIDATION.md](GRADIENT_VALIDATION.md).
* **NaN propagates** through the framework rather than being trapped.

## Parallelism

* **Process pools add serialization overhead.** Models and experts are pickled;
  per-item work must be large to amortize the cost.
* **Process backends require picklable models/experts.** Local functions and
  lambdas cannot be pickled.
* **Expert-parallel process mode** does not copy worker buffer updates back.
* **Pruning masks are not synchronised to data-parallel replicas** (masks are
  not part of `state_dict`).

## Environment

* **Python 3.9–3.14 was runtime-tested** at `v1.0.0` with the full 792-test
  suite and all 8 examples; the `1.0.1` tree (830 tests), all 8 examples and
  the compatibility smoke passed locally and in remote GitHub Actions CI across
  the 9-combination matrix. The `1.0.2` release tree ran 875 tests locally
  (Python 3.14.4 / NumPy 2.5.5); adding the Stages 1–2 backend suite brings the
  local total to **939 passed** (Python 3.14.4 / NumPy 2.5.5) and exercises the
  same CI matrix on release. Native C++ builds were verified locally on Linux
  x86_64 with g++ 15.2.0 / CMake 4.2.3; wheels remain pure NumPy. See
  [COMPATIBILITY.md](COMPATIBILITY.md) for exact interpreter and NumPy versions.
* **NumPy 1.24.0–2.6.0 was exercised** across the 1.0.1 matrix. The declared
  dependency is `numpy>=1.24`; NumPy 1.24.0 was tested on Python 3.9–3.11 where
  NumPy 1.24.x is supported, and intermediate releases are not individually
  pinned.
* **Wheel/sdist builds and clean installs were verified** for `v1.0.0`, `v1.0.1`
  and locally for the `1.0.2` artifacts (`python -m build`, `twine check`,
  clean-venv wheel and sdist functional smoke installs). `1.0.1` and `1.0.2`
  are published and verified on TestPyPI; production PyPI publication is
  intentionally disabled for 1.0.2. See
  [PACKAGING_AND_DISTRIBUTION.md](PACKAGING_AND_DISTRIBUTION.md).

## Serialization

* **Legacy `.npz` checkpoints lack metadata**, so `load_model` requires
  metadata. Legacy loading is via `NeuralNetwork(...).load(...)` or
  `load_model_weights` (`neuralpy/core/serialization.py`).

## Test coverage

Several gaps remain in the suite (concurrency on a shared `MoELayer`, property
based tests, an independent nested-loop reference for `conv2d`/pooling, and
runtime verification on older Python versions). See
[TEST_COVERAGE.md](TEST_COVERAGE.md) and `audit/TEST_COVERAGE_GAPS.md`.

## See also

* [NUMERICAL_STABILITY.md](NUMERICAL_STABILITY.md)
* [GRADIENT_VALIDATION.md](GRADIENT_VALIDATION.md)
* [REPRODUCIBILITY.md](REPRODUCIBILITY.md)
* [THREAD_SAFETY.md](THREAD_SAFETY.md)
* [COMPATIBILITY.md](COMPATIBILITY.md)

# Known Limitations

This is an honest list of NumPyForge's limitations, grounded in the source and
the audit reports under `audit/`. It is not a list of bugs; the confirmed
defects and their resolutions are recorded in `audit/BUG_AUDIT_REPORT.md`.

## Modelling and training

* **No autograd.** Backward passes are written by hand per module; there is no
  automatic differentiation engine (`docs/architecture.md`).
* **No GPU.** NumPyForge runs on the CPU only.
* **No mixed precision.** Computations use `float64`; `float32` inputs are
  promoted.
* **No capacity / token dropping in MoE.** There is no `capacity` or
  `drop_tokens` handling anywhere under `numpyforge/moe`.
* **MoE saves compute, not storage.** Sparse dispatch skips inactive experts
  computationally, but all expert parameters are stored regardless
  (`numpyforge/moe/moe.py` docstring).

## Compression

* **Fake (simulated) quantization.** `quantize_model` overwrites weights with
  their dequantized float values; there is no int8 storage layout, no packed
  integer kernel and no runtime speedup. `estimate_quantized_size` is a
  planning estimate only (`numpyforge/utils/quantization.py`).
* **Mask-based pruning.** Pruned weights are set to zero and a boolean mask is
  attached to the `Parameter`; layer shapes never change, so dense NumPy
  matrix multiplications are **not** faster (`numpyforge/utils/pruning.py`).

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

* **Only Python 3.14.4 was tested** in this environment. The declared
  `requires-python = ">=3.9"` is syntax-checkable but not runtime-verified on
  3.9–3.13 here (see [COMPATIBILITY.md](COMPATIBILITY.md)).
* **Only NumPy 2.5.5 was tested**; the declared dependency is `numpy>=1.24`.
* **Wheel/sdist build was not run** in this environment (the `build` extra is
  not installed and no network installs were performed).

## Serialization

* **Legacy `.npz` checkpoints lack metadata**, so `load_model` requires
  metadata. Legacy loading is via `NeuralNetwork(...).load(...)` or
  `load_model_weights` (`numpyforge/core/serialization.py`).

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

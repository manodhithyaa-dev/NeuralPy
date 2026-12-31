# Thread Safety

NeuralPy **does not claim general thread safety**. This document states
precisely what is safe, what is not, and why. It is grounded in
`neuralpy/core/layer.py`, `neuralpy/moe/moe.py` and the modules under
`neuralpy/parallel/`.

## Separate instances are independent

Distinct `Module` instances hold their own parameters, buffers and (optionally)
generators. Two models or layers can be used from different threads without
sharing mutable state, **provided they do not share parameters or a generator**.

## A single stateful module is not concurrent-safe

Many layers cache forward state on `self` and must **not** be used concurrently
by multiple threads:

* `MoELayer` stores `_cache`, `last_routing` and `_aux_loss` on `self`
  (`neuralpy/moe/moe.py`).
* `BatchNorm` stores `_cache`; `LayerNorm` stores `_cache`.
* `Dropout` stores `mask`; `ReLU` / `LeakyReLU` / `Sigmoid` store their forward
  mask or output.
* `ResidualMLPBlock` stores `_cache`.

Other cached/stateful layers include `Dense` (`_cache`), `Conv2D` (`_cache`),
pooling layers (`_cache`), `MultiHeadAttention`/`TransformerBlock` (`_cache`),
`Router` (`_cache`) and `Softmax` (`out`). In addition, `Model.predict` and
`evaluate` temporarily call `eval()` and restore module modes in a `finally`
block, so concurrent calls on one model can interleave training flags.
Parameter gradients (`Parameter.grad += ...`) and in-place optimizer updates
are also unsynchronised; there are no internal locks anywhere in the core.
A concurrent forward/backward on the *same* instance can read another call's
cache and produce wrong results or raise. Run one forward+backward at a time
per instance, or use separate replicas.

## Execution backends

`neuralpy/parallel/backend.py` defines three backends:

* **`SequentialBackend`** — runs everything inline on the calling thread.
* **`ThreadBackend`** — a persistent `ThreadPoolExecutor`; `pool.map` preserves
  input order.
* **`MultiprocessingBackend`** — a spawn-based `ProcessPoolExecutor`
  (`mp.get_context("spawn")`), required for fork-safe NumPy/BLAS behaviour and
  Windows compatibility. Process pools require module-level callables and
  picklable items.

NumPy/BLAS releases the GIL for large matrix products, so thread parallelism
can give real speedups for sufficiently large work. All backends return results
in input order (`ThreadBackend` uses `pool.map`), reject calls after `close()`,
and support context-manager cleanup. Each module's `Generator` (or the shared
global default generator for unseeded modules) is not protected by a lock;
concurrent draws from the same generator have no defined ordering, and
`set_seed` mutates the global generator without synchronisation.

### Native execution backend (`neuralpy.backends`)

`NumPyBackend` and `NativeCPUBackend` are immutable value objects and safe to
share across threads; `use_backend(...)` stores the active backend in a
`contextvars.ContextVar` (thread/async-task local). Native kernels release the
GIL during C++ execution, so independent operations may run concurrently.

The CUDA and hybrid backends are also immutable value objects, and their
device-resident executors (`CudaSequentialExecutor`, `HybridSequentialExecutor`)
guard `forward`, `backward` and `optimizer_step` with an internal `RLock`, so
concurrent inference on a shared model is safe. Concurrent **training** on one
shared model is still unsafe (parameters, gradients and optimizer state are
shared), exactly as with the NumPy backend.

However, **thread-pool configuration is process-global**: constructing a
`NativeCPUBackend` calls OpenMP's `omp_set_num_threads` and, when available,
the discovered OpenBLAS thread setter. Concurrent creation of native backends
with different `cpu_threads` values races on this global setting, and the most
recently constructed backend determines the worker count for all instances.
Concurrent native calls also share the same OpenMP/BLAS pools and can
oversubscribe cores if called from many Python threads at once. Use one
consistent `cpu_threads` per process when spawning threads, or separate
processes for different thread counts. The test suite covers concurrent
native operations with a fixed thread count, not mixed per-instance thread
counts.

## `DataParallelRunner`

`neuralpy/parallel/data_parallel.py`:

* `backend="thread"` keeps deep-copied replicas and synchronises weights from
  the master before every call; only gradients are returned and the optimizer
  step always happens on the master.
* `_sync_replicas` copies only `state_dict()`. **Pruning masks are not part of
  `state_dict`**, so masks are not propagated to replicas (documented audit
  gap).
* `backend="process"` pickles the model once via the pool initializer. Custom
  expert factories implemented as local functions/lambdas cannot be pickled —
  use `backend="thread"` or `"sequential"`.

* BatchNorm running-statistic updates on replicas are not copied back to the
  master, and dropout/VAE randomness or MoE auxiliary losses on shards are not
  identical to single-process full-batch training. **`InferenceParallel`**
  keeps deep-copied thread replicas or spawned workers, syncs weights before
  each call and concatenates shard outputs in original sample order.

## `ExpertParallelExecutor`

`neuralpy/parallel/expert_parallel.py`:

* `backend="thread"` shares experts with the caller. Each active expert runs at
  most once per forward, so expert caches are not touched concurrently within a
  single forward.
* `backend="process"` pickles experts per forward. Buffer updates made inside
  workers (for example `BatchNorm` running statistics) are **not** copied back
  to the local experts, so this mode is exact for stateless experts and
  approximate for experts with buffers. Each forward cache supports only one
  backward pass.

## Recommendations

* Use one stateful module per thread; use replicas or separate instances for
  concurrency.
* Prefer `backend="thread"` unless per-item work is heavy (process pools add
  pickling overhead).
* Do not share a `MoELayer`, `BatchNorm`, `Dropout` or attention instance
  across threads.

## Evidence

`audit/evidence/parallel_verification.txt` records 11/11 passing checks:
thread/process gradient parity, order preservation, use-after-close errors and
worker exception propagation. `tests/test_integration_remediation.py` contains
`test_independent_moe_layers_are_thread_safe`,
`test_shared_moe_layer_concurrent_forward_is_documented_unsafe`,
`test_thread_backend_preserves_order` and process-pool robustness tests.
`audit/TEST_COVERAGE_GAPS.md` §5 lists concurrency areas still untested
(shared `MoELayer` races, parallel BatchNorm buffers, pruning masks on
replicas). These verify correctness of the *backends*, not concurrent use of
a single stateful module.

## See also

* [NUMERICAL_STABILITY.md](NUMERICAL_STABILITY.md)
* [REPRODUCIBILITY.md](REPRODUCIBILITY.md)
* [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)
* [TEST_COVERAGE.md](TEST_COVERAGE.md)
* [COMPATIBILITY.md](COMPATIBILITY.md)
* [architecture.md](architecture.md) · [api_reference.md](api_reference.md)

# Parallel Processing

`numpyforge.parallel` provides execution backends plus three parallel helpers:
data-parallel gradient/training (`DataParallelRunner`), parallel prediction
(`InferenceParallel`) and sparse MoE expert parallelism
(`ExpertParallelExecutor`). All parallelism is over NumPy arrays; there is no
distributed/multi-node support and no parameter-server communication.

See also: [Training Guide](TRAINING_GUIDE.md), [MoE Guide](MOE_GUIDE.md),
[Checkpoints and Serialization](CHECKPOINTS_AND_SERIALIZATION.md),
[Profiling and Benchmarking](PROFILING_AND_BENCHMARKING.md), [User Guides](guides.md).

## Backends

```python
from numpyforge.parallel import (
    SequentialBackend, ThreadBackend, MultiprocessingBackend,
    make_backend, default_num_workers, shard_indices,
)
```

A backend exposes `execute(fn, items) -> list`, applying `fn` to each item and
returning results **in input order**. Every backend is a context manager and
has `close()`; `num_workers=None` defaults to `max(1, os.cpu_count())`.

- `SequentialBackend(num_workers=None)` runs inline on the calling thread;
  `DataParallelRunner`/`InferenceParallel` force it to one worker.
- `ThreadBackend(num_workers=None)` uses a persistent
  `ThreadPoolExecutor`. It shares memory with the caller. NumPy/BLAS releases
  the GIL for large matrix products, so threads can still speed up large work.
- `MultiprocessingBackend(num_workers=None, initializer=None, initargs=())`
  uses `ProcessPoolExecutor` with the **spawn** start method. It requires `fn`
  to be importable at module level and all items/results to be picklable.
- `make_backend(backend="thread", num_workers=None, **kwargs)` resolves names
  (aliases: `sequential/serial/single`, `thread/threads/threading`,
  `process/processes/multiprocessing/mp`) or returns a `Backend` unchanged.
- `shard_indices(num_samples, num_shards)` splits `range(num_samples)` into
  contiguous near-equal index arrays (shards are capped at the sample count).

## Data-parallel training

```python
DataParallelRunner(model, num_workers=None, backend="thread")
```

`model` must be a compiled `Model`. The master model owns the optimizer;
replicas only compute gradients:

- `backend="sequential"`: one shard; runs on the master.
- `backend="thread"`: deep-copied replicas run on a thread pool.
- `backend="process"`: the model is pickled and unpickled inside spawned
  workers (a local function/lambda expert factory cannot be pickled; use
  `"thread"` or `"sequential"` for those).

Before every call, weights (parameters and buffers) are synchronised from the
master to the replicas/workers. The batch is split into contiguous shards; the
master receives the sample-weighted gradient sum
`sum_i (n_i / N) * grad_i`, and the optimizer step always happens on the
master.

Methods:

| Method | Behaviour |
| --- | --- |
| `accumulate_gradients(x, y=None, scale=1.0)` | Add `scale` times the parallel gradients to the master, keeping existing `.grad` values. Returns sample-weighted `{"data_loss", "aux_loss"}` (not multiplied by `scale`). |
| `compute_gradients(x, y=None)` | Zero master gradients, compute parallel gradients, add regularization gradients. Returns `{"loss", "data_loss", "aux_loss", "reg_loss"}`. |
| `train_step(x, y=None, clip_norm=None, clip_value=None)` | `compute_gradients`, optionally clip globally/per-element, then `model.optimizer.step(model)`. Returns the loss. |
| `fit(X, y=None, epochs=100, batch_size=32, validation_data=None, **kwargs)` | Builds a `Trainer(..., parallel=self)` and trains; other keyword arguments (callbacks, scheduler, checkpointing, ...) are forwarded. |
| `close()` / context manager | Shuts down the pool. |

`y` may be omitted only for self-supervised models (the target defaults to
`x`). `Trainer(..., parallel=runner)` and `model.fit(..., parallel=runner)` use
the same runner for training.

```python
import numpy as np
import numpyforge as nf
from numpyforge.parallel import DataParallelRunner, InferenceParallel

rng = np.random.default_rng(0)
X = rng.normal(size=(64, 8))
y = (X[:, 0] > 0).astype(int)

model = nf.Sequential(
    [nf.Dense(8, 16), nf.ReLU(), nf.Dense(16, 2)],
    loss="cross_entropy", optimizer="adam",
)
with DataParallelRunner(model, num_workers=2, backend="thread") as runner:
    history = runner.fit(X, y, epochs=2, batch_size=16, verbose=0, seed=0)
    loss = runner.train_step(X[:16], y[:16])
print(round(float(history[-1]), 4), round(float(loss), 4))
# Two numbers: the final-epoch training loss and one step's loss.

with InferenceParallel(model, num_workers=2, backend="sequential") as par:
    logits = par.predict(X[:10])
print(logits.shape)          # (10, 2)
```

## Parallel inference

```python
InferenceParallel(model, num_workers=None, backend="thread")
```

`predict(x, batch_size=None)` (also via `__call__`) produces output equivalent
to `model.predict(x, batch_size=batch_size)`, sharding rows across workers and
concatenating in original sample order. Weights are synchronised from `model`
before each call; thread replicas are kept in memory, process workers hold
unpickled copies. The model must be picklable for `backend="process"`. Use
`close()` or a `with` block.

## Expert parallelism for MoE

```python
from numpyforge.parallel import ExpertParallelExecutor

expert_parallel = ExpertParallelExecutor(num_workers=2, backend="thread")
layer = nf.MoELayer(
    input_dim=8, output_dim=4, num_experts=4, hidden_dims=(32,), top_k=2,
    strategy="topk", dispatch="sparse", expert_parallel=expert_parallel, seed=0,
)
```

`ExpertParallelExecutor` implements the executor protocol that `MoELayer`
expects:

- `forward(x, indices, gates, experts, training=False) -> (out, cache)` runs
  only active experts concurrently on the tokens assigned to them (sparse
  dispatch semantics).
- `backward(grad, cache, experts) -> (dx, dgates)` returns input and gate
  gradients and accumulates expert parameter gradients.

`expert_parallel` requires `strategy="topk"` and `dispatch="sparse"` on the
`MoELayer` (otherwise construction raises `ValueError`). With `"thread"`,
experts are shared and each active expert runs at most once per forward, so its
cache is not touched concurrently. With `"process"`, active experts are pickled
to spawned workers; the worker returns the expert state needed for backward,
which may run on a different worker. Worker-computed parameter gradients are
accumulated onto the caller's local experts. A cache supports only one backward
pass (a second call raises `RuntimeError`). Close the executor to stop its pool.

## Parity caveats and limitations

- For a **sample-decomposable** mean loss (MSE, cross-entropy, ...),
  sample-weighted shard gradients equal the full-batch gradient exactly
  (up to floating-point order). This is the supported parity guarantee.
- **BatchNorm running statistics** are not updated from worker replicas:
  training mode computes batch moments per shard, and running-stat updates made
  on replicas are not copied back to the master model.
- **Dropout, VAE reparameterization and denoising noise** use each replica's
  own RNG stream, so those stochastic objectives do not match single-process
  training bit-for-bit (and results vary with shard layout). Eval-mode
  `predict` is deterministic and order-preserving.
- **MoE auxiliary load-balancing loss** is computed per shard and then
  sample-weighted averaged by `DataParallelRunner`; it is not synchronised
  across shards, so expert assignment frequencies (and therefore aux loss and
  router gradients) differ from a single full-batch forward. Load balancing
  depends on the whole batch composition.
- Process pools require picklable models/experts and module-level task
  functions; local lambdas and closures fail with a clear `RuntimeError`.
- `SequentialBackend` is the reference path and never creates threads or
  processes. Parallelism adds pickling, synchronisation and per-shard overhead,
  which can outweigh speedups for small models or batches. Benchmark scripts
  live in `benchmarks/` (`bench_parallel.py`, `run_all.py`); those results
  were run locally on one machine — re-run them for your hardware.

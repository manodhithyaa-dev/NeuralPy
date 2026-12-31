"""Data-parallel gradient computation and training.

The batch is split into ``num_workers`` shards.  Each shard computes the loss
and gradients on a model replica, and the master model receives the
sample-weighted sum of the shard gradients::

    grad = sum_i (n_i / N) * grad_i          (N = total samples, n_i = shard size)

Because each shard loss is a *mean* over its samples, this weighting produces
exactly the full-batch gradient for any **sample-decomposable** objective
(mean MSE, cross-entropy, ...).  Objectives whose value depends on batch
statistics (BatchNorm batch moments, MoE load-balancing loss, dropout/VAE
random streams, denoising noise) are not identical to single-process training
on the full batch; in particular BatchNorm running statistics are not updated
from worker replicas.  See the package documentation for details.
"""

from __future__ import annotations

import copy
import pickle

import numpy as np

from ..utils.validation import check_finite_number, check_positive_int
from .backend import SequentialBackend, ThreadBackend, MultiprocessingBackend
from .worker import init_worker_model, worker_shard_gradients


def shard_indices(num_samples: int, num_shards: int) -> list[np.ndarray]:
    """Split ``range(num_samples)`` into contiguous near-equal index arrays."""
    if num_samples <= 0:
        raise ValueError("Cannot shard an empty batch")
    num_shards = max(1, min(int(num_shards), int(num_samples)))
    base, remainder = divmod(int(num_samples), num_shards)
    out, start = [], 0
    for i in range(num_shards):
        size = base + (1 if i < remainder else 0)
        out.append(np.arange(start, start + size, dtype=np.intp))
        start += size
    return out


def _shard_loss_and_grads(module, x, y):
    """Run one forward/backward pass on a module and return detached stats."""
    module.zero_grad()
    output = module.forward(x, training=True)
    data_loss, grad = module.compute_loss(output, y)
    module.backward(grad)
    aux_loss = float(module.total_auxiliary_loss())
    grads = {name: param.grad.copy() for name, param in module.named_parameters()}
    return {"data_loss": float(data_loss), "aux_loss": aux_loss, "grads": grads}


class DataParallelRunner:
    """Data-parallel trainer / gradient engine around a compiled model.

    Parameters
    ----------
    model : Model
        Master model (must be compiled).  Parameters are updated in place by
        :meth:`train_step` and gradients are written to its ``.grad`` arrays by
        :meth:`compute_gradients` / :meth:`accumulate_gradients`.
    num_workers : int, optional
        Number of shards / workers (defaults to the CPU count; capped at the
        batch size at call time).
    backend : {"sequential", "thread", "process"}
        ``"sequential"`` reproduces single-process training; ``"thread"``
        runs deep-copied replicas on a thread pool; ``"process"`` runs
        unpickled replicas in spawned worker processes.  Both parallel
        backends synchronise weights from the master before every call and
        return gradients only — the optimizer step always happens on the
        master.

    Notes
    -----
    Process pools require the model to be picklable by value (standard layers
    and built-in architectures are).  Custom expert factories implemented as
    local functions/lambdas cannot be pickled; use ``backend="thread"`` or
    ``"sequential"`` for those.
    """

    def __init__(self, model, num_workers: int | None = None, backend: str = "thread"):
        if model is None:
            raise TypeError("DataParallelRunner requires a model")
        self.model = model
        if not isinstance(backend, str):
            raise TypeError(
                f"backend must be 'sequential', 'thread' or 'process', got {type(backend).__name__}"
            )
        key = backend.strip().lower().replace("-", "_")
        aliases = {
            "sequential": "sequential",
            "serial": "sequential",
            "single": "sequential",
            "thread": "thread",
            "threads": "thread",
            "threading": "thread",
            "process": "process",
            "processes": "process",
            "multiprocessing": "process",
            "mp": "process",
        }
        if key not in aliases:
            raise ValueError(
                f"Unknown backend {backend!r}. Use 'sequential', 'thread' or 'process'."
            )
        self.backend_name = aliases[key]
        self._requested_workers = (
            1 if num_workers is None and self.backend_name == "sequential"
            else check_positive_int(num_workers, "num_workers") if num_workers is not None
            else None
        )
        if self.backend_name == "sequential":
            self._requested_workers = 1
        self._replicas = []
        self._closed = False

        if self.backend_name == "sequential":
            self._backend = SequentialBackend(1)
        elif self.backend_name == "thread":
            self._backend = ThreadBackend(self._requested_workers)
            self.num_workers = self._backend.num_workers
            self._replicas = [copy.deepcopy(model) for _ in range(self.num_workers)]
        else:
            try:
                model_bytes = pickle.dumps(model)
            except Exception as exc:  # pragma: no cover - depends on custom model
                raise RuntimeError(
                    "backend='process' requires a picklable model "
                    f"({type(model).__name__} could not be pickled: {exc}). "
                    "Use backend='thread' or 'sequential' for models with unpicklable custom code."
                ) from exc
            self._model_bytes = model_bytes
            self._backend = MultiprocessingBackend(
                self._requested_workers,
                initializer=init_worker_model,
                initargs=(model_bytes,),
            )
            self.num_workers = self._backend.num_workers
        if self.backend_name == "sequential":
            self.num_workers = 1

    # ---------------------------------------------------------------- helpers
    def _state_copy(self) -> dict:
        return {name: np.array(value, copy=True) for name, value in self.model.state_dict().items()}

    def _sync_replicas(self) -> dict:
        # Thread replicas read these master views only while loading them (the
        # load copies into replica storage), so the extra snapshot copy is
        # unnecessary.
        state = self.model.state_dict()
        for replica in self._replicas:
            replica.load_state_dict(state, strict=True)
        return state

    def _prepare_batch(self, x, y):
        X = np.asarray(x)
        if X.ndim == 0:
            raise ValueError("DataParallelRunner inputs must have at least one dimension")
        if y is None:
            if not getattr(self.model, "self_supervised", False):
                raise ValueError("y is required (this model is not self-supervised)")
            y = x
        Y = np.asarray(y)
        if X.shape[0] != Y.shape[0]:
            raise ValueError(
                f"inputs and targets must have the same number of samples, got {X.shape[0]} and {Y.shape[0]}"
            )
        if X.shape[0] == 0:
            raise ValueError("DataParallelRunner received an empty batch")
        return X, Y

    def _shard_stats(self, X, Y):
        """Return ``[(weight, stats_dict), ...]`` for all shards."""
        n = X.shape[0]
        splits = shard_indices(n, self.num_workers)
        shards = [(X[idx], Y[idx]) for idx in splits]
        weights = [len(idx) / n for idx in splits]

        if self.backend_name == "sequential":
            results = [_shard_loss_and_grads(self.model, xs, ys) for xs, ys in shards]
        elif self.backend_name == "thread":
            self._sync_replicas()
            items = list(zip(self._replicas, [s[0] for s in shards], [s[1] for s in shards]))

            def task(item):
                replica, xs, ys = item
                return _shard_loss_and_grads(replica, xs, ys)

            results = self._backend.execute(task, items)
        else:
            state = self.model.state_dict()
            items = [(state, xs, ys) for xs, ys in shards]
            results = self._backend.execute(worker_shard_gradients, items)
        return weights, results

    def _accumulate(self, X, Y, scale: float) -> dict:
        if self.backend_name == "sequential":
            # Sequential shard runs execute on the master and overwrite its
            # gradients; snapshot any pre-existing gradients so they are kept.
            prior_grads = {name: p.grad.copy() for name, p in self.model.named_parameters()}
        weights, results = self._shard_stats(X, Y)
        if self.backend_name == "sequential":
            for name, param in self.model.named_parameters():
                param.grad[...] = prior_grads[name]
        data_loss = 0.0
        aux_loss = 0.0
        grads = None
        for weight, result in zip(weights, results):
            data_loss += weight * float(result["data_loss"])
            aux_loss += weight * float(result["aux_loss"])
            if grads is None:
                grads = {name: weight * g for name, g in result["grads"].items()}
            else:
                for name, g in result["grads"].items():
                    grads[name] += weight * g
        for name, param in self.model.named_parameters():
            param.grad += scale * grads[name]
        return {"data_loss": float(data_loss), "aux_loss": float(aux_loss)}

    # ------------------------------------------------------------- public API
    def accumulate_gradients(self, x, y=None, scale: float = 1.0) -> dict:
        """Add ``scale`` times the data-parallel gradients to the master model.

        Gradients already on the master are **kept** (useful for gradient
        accumulation across micro-batches).  Returns sample-weighted data and
        auxiliary losses for the supplied batch (not multiplied by ``scale``).
        """
        if self._closed:
            raise RuntimeError("DataParallelRunner is closed")
        self.model._require_compiled()
        scale = check_finite_number(scale, "scale")
        X, Y = self._prepare_batch(x, y)
        return self._accumulate(X, Y, scale)

    def compute_gradients(self, x, y=None) -> dict:
        """Zero master gradients, compute data-parallel gradients, add regularisation.

        Returns ``{"loss", "data_loss", "aux_loss", "reg_loss"}`` where
        ``loss = data_loss + aux_loss + reg_loss``.
        """
        self.model._require_compiled()
        if self._closed:
            raise RuntimeError("DataParallelRunner is closed")
        self.model.zero_grad()
        stats = self.accumulate_gradients(x, y, scale=1.0)
        reg = float(self.model.regularization_loss(add_grads=True))
        return {
            "loss": stats["data_loss"] + stats["aux_loss"] + reg,
            "data_loss": stats["data_loss"],
            "aux_loss": stats["aux_loss"],
            "reg_loss": reg,
        }

    def train_step(self, x, y=None, clip_norm: float | None = None, clip_value: float | None = None) -> float:
        """Compute parallel gradients, optionally clip, apply one optimizer step."""
        from ..optimizers.base import clip_grad_norm_, clip_grad_value_

        if self._closed:
            raise RuntimeError("DataParallelRunner is closed")
        stats = self.compute_gradients(x, y)
        if clip_norm is not None:
            clip_grad_norm_(self.model.parameters(), clip_norm)
        if clip_value is not None:
            clip_grad_value_(self.model.parameters(), clip_value)
        self.model.optimizer.step(self.model)
        return stats["loss"]

    def fit(self, X, y=None, epochs: int = 100, batch_size: int = 32, validation_data=None, **kwargs):
        """Train with :class:`~neuralpy.training.Trainer` using this runner.

        All other keyword arguments (``validation_split``, ``callbacks``,
        ``scheduler``, ``early_stopping``, ``checkpoint_dir``, ...) are
        forwarded to :class:`Trainer`.
        """
        from ..training.trainer import Trainer

        trainer = Trainer(
            self.model,
            epochs=epochs,
            batch_size=batch_size,
            parallel=self,
            **kwargs,
        )
        return trainer.train(X, y, validation_data=validation_data)

    def close(self) -> None:
        """Shut down the worker pool (idempotent)."""
        if not self._closed:
            self._backend.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


__all__ = ["DataParallelRunner", "shard_indices"]

"""Parallel inference with output order preserved."""

from __future__ import annotations

import copy
import pickle

import numpy as np

from ..utils.validation import check_positive_int
from .backend import SequentialBackend, ThreadBackend, MultiprocessingBackend
from .data_parallel import shard_indices
from .worker import init_worker_model, worker_predict_shard


class InferenceParallel:
    """Run a model's ``predict`` over sharded batches in parallel.

    Parameters
    ----------
    model : Model
    num_workers : int, optional
        Shards / workers (defaults to CPU count, capped at the number of
        samples at call time).
    backend : {"sequential", "thread", "process"}
        ``"thread"`` keeps deep-copied replicas in memory; ``"process"`` uses
        spawned workers holding unpickled copies.  Worker weights are
        synchronised from the model before every call.  Outputs are always
        concatenated in the original sample order.
    """

    def __init__(self, model, num_workers: int | None = None, backend: str = "thread"):
        if model is None:
            raise TypeError("InferenceParallel requires a model")
        if not isinstance(backend, str):
            raise TypeError(f"backend must be a string, got {type(backend).__name__}")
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
            raise ValueError(f"Unknown backend {backend!r}. Use 'sequential', 'thread' or 'process'.")
        self.backend_name = aliases[key]
        if num_workers is not None:
            num_workers = check_positive_int(num_workers, "num_workers")
        self._replicas = []
        self._closed = False
        if self.backend_name == "sequential":
            self._backend = SequentialBackend(1)
            self.num_workers = 1
        elif self.backend_name == "thread":
            self._backend = ThreadBackend(num_workers)
            self.num_workers = self._backend.num_workers
            self._replicas = [copy.deepcopy(model) for _ in range(self.num_workers)]
        else:
            try:
                model_bytes = pickle.dumps(model)
            except Exception as exc:  # pragma: no cover - depends on custom model
                raise RuntimeError(
                    "backend='process' requires a picklable model "
                    f"({type(model).__name__} could not be pickled: {exc}). "
                    "Use backend='thread' or 'sequential' for unpicklable custom models."
                ) from exc
            self._backend = MultiprocessingBackend(
                num_workers, initializer=init_worker_model, initargs=(model_bytes,)
            )
            self.num_workers = self._backend.num_workers
        self.model = model

    def predict(self, x, batch_size: int | None = None) -> np.ndarray:
        """Predict for ``x``; equivalent to ``model.predict(x, batch_size)``."""
        if self._closed:
            raise RuntimeError("InferenceParallel is closed")
        arr = np.asarray(x)
        if arr.ndim == 0:
            raise ValueError("InferenceParallel input must have at least one dimension")
        if batch_size is not None:
            batch_size = check_positive_int(batch_size, "batch_size")
        n = arr.shape[0]
        if n == 0:
            raise ValueError("InferenceParallel received an empty input")
        if self.backend_name == "sequential":
            return np.asarray(self.model.predict(arr, batch_size=batch_size))

        splits = shard_indices(n, self.num_workers)
        # ``state_dict`` returns views of the master parameters; replicas and
        # process workers copy values during loading/serialisation, so an
        # extra master-side deep copy would only add latency and memory churn.
        state = self.model.state_dict()
        if self.backend_name == "thread":
            for replica in self._replicas:
                replica.load_state_dict(state, strict=True)
            items = [(replica, arr[idx]) for replica, idx in zip(self._replicas, splits)]

            def task(item):
                replica, xs = item
                return np.asarray(replica.predict(xs, batch_size=batch_size))

        else:
            items = [(state, arr[idx], batch_size) for idx in splits]
            task = worker_predict_shard
        outputs = self._backend.execute(task, items)
        return np.concatenate(outputs, axis=0)

    def __call__(self, x, batch_size: int | None = None) -> np.ndarray:
        return self.predict(x, batch_size=batch_size)

    def close(self) -> None:
        if not self._closed:
            self._backend.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


__all__ = ["InferenceParallel"]

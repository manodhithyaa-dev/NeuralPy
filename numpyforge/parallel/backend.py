"""Execution backends shared by the parallel helpers.

A backend exposes a single method::

    execute(fn, items) -> list

which applies ``fn`` to every item and returns the results **in input
order**.  ``SequentialBackend`` runs everything inline, ``ThreadBackend``
uses a thread pool and ``MultiprocessingBackend`` uses a spawn-based process
pool (required for deterministic, fork-safe NumPy/BLAS behaviour and Windows
compatibility).  Process pools require ``fn`` to be importable at module level
and all items to be picklable.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

from ..utils.validation import check_positive_int


def default_num_workers(num_workers: int | None = None) -> int:
    """Return a validated worker count (defaults to the CPU count)."""
    if num_workers is None:
        return max(1, os.cpu_count() or 1)
    return check_positive_int(num_workers, "num_workers")


class Backend:
    """Base class for execution backends."""

    name = "backend"

    def __init__(self, num_workers: int | None = None):
        self.num_workers = default_num_workers(num_workers)
        self._closed = False

    def execute(self, fn, items):
        raise NotImplementedError

    def close(self) -> None:
        pass

    def _require_open(self):
        if getattr(self, "_closed", False):
            raise RuntimeError(f"{type(self).__name__} is closed")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __repr__(self):
        return f"{type(self).__name__}(num_workers={self.num_workers})"


class SequentialBackend(Backend):
    """Run all tasks inline on the calling thread (no parallelism)."""

    name = "sequential"

    def execute(self, fn, items):
        self._require_open()
        return [fn(item) for item in items]

    def close(self) -> None:
        self._closed = True


class ThreadBackend(Backend):
    """Run tasks on a persistent thread pool (shares memory with the caller)."""

    name = "thread"

    def __init__(self, num_workers: int | None = None):
        super().__init__(num_workers)
        self._pool = ThreadPoolExecutor(max_workers=self.num_workers, thread_name_prefix="numpyforge")

    def execute(self, fn, items):
        self._require_open()
        items = list(items)
        if not items:
            return []
        return list(self._pool.map(fn, items))

    def close(self) -> None:
        if not getattr(self, "_closed", False):
            self._pool.shutdown(wait=True)
            self._closed = True

    def __repr__(self):
        return f"ThreadBackend(num_workers={self.num_workers})"


class MultiprocessingBackend(Backend):
    """Run tasks on a spawn-based process pool.

    Parameters
    ----------
    num_workers : int, optional
        Worker processes (defaults to the CPU count).
    initializer, initargs : optional
        Passed to :class:`concurrent.futures.ProcessPoolExecutor` to set up
        per-process state (e.g. an unpickled model copy).
    """

    name = "process"

    def __init__(self, num_workers: int | None = None, initializer=None, initargs=()):
        super().__init__(num_workers)
        self._initializer = initializer
        self._initargs = tuple(initargs)
        self._pool = ProcessPoolExecutor(
            max_workers=self.num_workers,
            mp_context=mp.get_context("spawn"),
            initializer=initializer,
            initargs=self._initargs,
        )

    def execute(self, fn, items):
        self._require_open()
        items = list(items)
        if not items:
            return []
        return list(self._pool.map(fn, items))

    def close(self) -> None:
        if not getattr(self, "_closed", False):
            self._pool.shutdown(wait=True)
            self._closed = True

    def __repr__(self):
        return f"MultiprocessingBackend(num_workers={self.num_workers})"


def make_backend(backend: str = "thread", num_workers: int | None = None, **kwargs) -> Backend:
    """Create a backend by name (``"sequential"``, ``"thread"`` or ``"process"``)."""
    if isinstance(backend, Backend):
        return backend
    if not isinstance(backend, str):
        raise TypeError(
            f"backend must be 'sequential', 'thread', 'process' or a Backend instance, got {type(backend).__name__}"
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
        raise ValueError(f"Unknown backend {backend!r}. Use 'sequential', 'thread' or 'process'.")
    kind = aliases[key]
    if kind == "sequential":
        return SequentialBackend(1)
    if kind == "thread":
        return ThreadBackend(num_workers)
    return MultiprocessingBackend(num_workers, **kwargs)


__all__ = [
    "Backend",
    "SequentialBackend",
    "ThreadBackend",
    "MultiprocessingBackend",
    "make_backend",
    "default_num_workers",
]

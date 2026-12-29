"""Mini-batch DataLoader for NumPy datasets."""

from __future__ import annotations

import numpy as np

from .dataset import ArrayDataset, Dataset


class DataLoader:
    """Iterate over a dataset in mini-batches.

    Parameters
    ----------
    dataset : Dataset, tuple ``(X, y)`` or ndarray
        Data source.  Arrays are wrapped in :class:`ArrayDataset`.
    batch_size : int
    shuffle : bool
        Reshuffle at the start of every epoch using a loader-owned RNG
        (seeded via ``seed`` for reproducibility).
    drop_last : bool
        Drop the final incomplete batch if its size is smaller than ``batch_size``.
    collate_fn : callable, optional
        Receives the list of samples and returns the batch.
    """

    def __init__(self, dataset, batch_size: int = 32, shuffle: bool = False, drop_last: bool = False, seed=None, collate_fn=None):
        if isinstance(dataset, tuple) and len(dataset) == 2:
            dataset = ArrayDataset(dataset[0], dataset[1])
        elif isinstance(dataset, np.ndarray):
            dataset = ArrayDataset(dataset)
        if not (hasattr(dataset, "__len__") and hasattr(dataset, "__getitem__")):
            raise TypeError("dataset must be a Dataset, (X, y) tuple or ndarray")
        if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
        if collate_fn is not None and not callable(collate_fn):
            raise TypeError("collate_fn must be callable or None")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.collate_fn = collate_fn
        self._rng = np.random.default_rng(seed)
        self._n = len(dataset)

    def __len__(self) -> int:
        if self.drop_last:
            return self._n // self.batch_size
        return (self._n + self.batch_size - 1) // self.batch_size if self._n > 0 else 0

    def _collate(self, indices):
        if self.collate_fn is not None:
            return self.collate_fn([self.dataset[int(i)] for i in indices])
        if isinstance(self.dataset, ArrayDataset):
            return self.dataset[np.asarray(indices, dtype=np.int64)]
        items = [self.dataset[int(i)] for i in indices]
        first = items[0]
        if isinstance(first, tuple):
            k = len(first)
            return tuple(np.stack([np.asarray(item[j]) for item in items], axis=0) for j in range(k))
        return np.stack([np.asarray(item) for item in items], axis=0)

    def __iter__(self):
        if self._n == 0:
            return
        order = self._rng.permutation(self._n) if self.shuffle else np.arange(self._n)
        for start in range(0, self._n, self.batch_size):
            idx = order[start : start + self.batch_size]
            if self.drop_last and idx.size < self.batch_size:
                break
            yield self._collate(idx)


__all__ = ["DataLoader"]

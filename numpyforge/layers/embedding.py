"""Embedding lookup layer."""

from __future__ import annotations

import numpy as np

from ..core.initialization import initialize_weights
from ..core.layer import Layer
from ..core.parameter import Parameter
from ..utils.random import get_rng
from ..utils.validation import check_positive_int


class Embedding(Layer):
    """Map integer token indices to dense vectors.

    Parameters
    ----------
    num_embeddings : int
        Vocabulary size (indices must be in ``[0, num_embeddings)``).
    embedding_dim : int
        Size of each embedding vector.
    init : str
        Initialization strategy (default ``"normal"`` with scale 0.01, or
        pass ``init_scale``).
    """

    def __init__(self, num_embeddings: int, embedding_dim: int, init: str = "normal", init_scale=0.01, rng=None, seed=None):
        super().__init__()
        self.num_embeddings = check_positive_int(num_embeddings, "num_embeddings")
        self.embedding_dim = check_positive_int(embedding_dim, "embedding_dim")
        self.init = init
        self.init_scale = init_scale
        rng = get_rng(seed) if seed is not None else rng
        w = initialize_weights((self.num_embeddings, self.embedding_dim), init=init, rng=rng, scale=init_scale)
        self.weight = Parameter(w, name="weight", decay=False)
        self._cache = None

    def forward(self, x, training=None):
        idx = np.asarray(x)
        if not np.issubdtype(idx.dtype, np.integer):
            if np.issubdtype(idx.dtype, np.floating) and np.all(np.equal(np.mod(idx, 1), 0)):
                idx = idx.astype(np.int64)
            else:
                raise TypeError(f"Embedding indices must be integers, got dtype {idx.dtype}")
        if idx.size and (idx.min() < 0 or idx.max() >= self.num_embeddings):
            raise IndexError(
                f"Embedding index out of range: valid range is [0, {self.num_embeddings}), "
                f"got [{idx.min()}, {idx.max()}]"
            )
        self._cache = (idx.shape, idx.reshape(-1))
        return self.weight.data[idx]

    def backward(self, grad):
        if self._cache is None:
            raise RuntimeError("Embedding.backward called before forward")
        shape, flat_idx = self._cache
        grad = np.asarray(grad)
        expected = shape + (self.embedding_dim,)
        if grad.shape != expected:
            raise ValueError(f"Embedding gradient shape mismatch: expected {expected}, got {grad.shape}")
        np.add.at(self.weight.grad, flat_idx, grad.reshape(-1, self.embedding_dim))
        self._cache = None
        # Inputs are integer indices and carry no gradient.
        return np.zeros(shape, dtype=grad.dtype)

    def get_config(self):
        return {
            "num_embeddings": self.num_embeddings,
            "embedding_dim": self.embedding_dim,
            "init": self.init,
            "init_scale": self.init_scale,
        }

    def extra_repr(self):
        return f"{self.num_embeddings} x {self.embedding_dim}"


__all__ = ["Embedding"]

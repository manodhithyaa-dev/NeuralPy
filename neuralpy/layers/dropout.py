"""Inverted dropout."""

from __future__ import annotations

import numpy as np

from ..core.layer import Layer
from ..utils.random import get_rng
from ..utils.validation import check_probability


class Dropout(Layer):
    """Inverted dropout: scales surviving activations by ``1 / (1 - p)``.

    * Training: each element is kept with probability ``1 - p`` and scaled.
    * Inference (``training=False`` / ``eval()``): identity, no randomness.

    ``p`` must satisfy ``0 <= p < 1``.  A dropout rate of exactly 1 is
    rejected because scaling by ``1 / 0`` is undefined.
    """

    def __init__(self, p: float = 0.5, rng=None, seed=None):
        super().__init__()
        self.p = check_probability(p, "p", allow_one=False)
        self._rng = get_rng(seed) if seed is not None else rng
        self.mask = None

    def forward(self, x, training=None):
        arr = np.asarray(x)
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        training = self._resolve_training(training)
        if not training or self.p == 0.0:
            self.mask = None
            return arr
        keep = 1.0 - self.p
        self.mask = self.rng.random(arr.shape) < keep
        return arr * self.mask / keep

    def backward(self, grad):
        if self.mask is None:
            return grad
        return grad * self.mask / (1.0 - self.p)

    def get_config(self):
        return {"p": self.p}

    def extra_repr(self):
        return f"p={self.p}"


__all__ = ["Dropout"]

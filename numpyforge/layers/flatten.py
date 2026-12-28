"""Flatten layer."""

from __future__ import annotations

import numpy as np

from ..core.layer import Layer
from ..utils.validation import check_int


class Flatten(Layer):
    """Flatten dimensions ``start_dim`` and onward into a single axis."""

    def __init__(self, start_dim: int = 1):
        super().__init__()
        self.start_dim = check_int(start_dim, "start_dim")
        if self.start_dim < 1:
            raise ValueError(f"start_dim must be >= 1 (batch dimension is kept), got {self.start_dim}")
        self._in_shape = None

    def forward(self, x, training=None):
        arr = np.asarray(x)
        if arr.ndim <= self.start_dim:
            raise ValueError(
                f"Flatten(start_dim={self.start_dim}) requires input with more than "
                f"{self.start_dim} dimensions, got shape {arr.shape}"
            )
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        self._in_shape = arr.shape
        outer = arr.shape[: self.start_dim]
        return arr.reshape(outer + (-1,))

    def backward(self, grad):
        if self._in_shape is None:
            raise RuntimeError("Flatten.backward called before forward")
        out = grad.reshape(self._in_shape)
        self._in_shape = None
        return out

    def get_config(self):
        return {"start_dim": self.start_dim}


__all__ = ["Flatten"]

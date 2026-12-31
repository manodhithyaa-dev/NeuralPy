"""Trainable parameter objects with dedicated gradient storage."""

from __future__ import annotations

import numpy as np


class Parameter:
    """A trainable (or frozen) tensor owned by a :class:`Module`.

    Parameters store their values in ``data`` and accumulate gradients in
    ``grad``.  Gradients are **accumulated** (``+=``) by layers; call
    ``zero_grad()`` before a new backward pass.

    Attributes
    ----------
    data : np.ndarray
        Parameter values.  Modified in place by optimizers.
    grad : np.ndarray
        Gradient of the loss with respect to ``data`` (same shape).
    requires_grad : bool
        If ``False`` the optimizer skips the parameter.
    decay : bool
        Whether weight decay / L2 regularization should be applied.  Biases
        and normalization scales are normally created with ``decay=False``.
    name : str
        Name given by the owning module (used in state dicts).
    mask : np.ndarray of bool or None
        Optional pruning mask (same shape as ``data``).  Optimizers zero out
        masked entries after every update, so pruned weights stay zero during
        continued training.  Set through :func:`neuralpy.utils.pruning.prune_parameter`.
    """

    def __init__(self, data, name: str = "", requires_grad: bool = True, decay: bool = True):
        arr = np.asarray(data)
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        self.data = arr
        self.grad = np.zeros_like(arr)
        self.requires_grad = bool(requires_grad)
        self.decay = bool(decay)
        self.name = str(name)
        self.mask = None

    # -- convenience properties ------------------------------------------------
    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def size(self):
        return self.data.size

    @property
    def dtype(self):
        return self.data.dtype

    def zero_grad(self) -> None:
        self.grad.fill(0.0)

    def astype(self, dtype) -> "Parameter":
        """Cast ``data`` and ``grad`` to a floating ``dtype`` in place.

        Used by :meth:`neuralpy.core.layer.Module.astype` to switch a whole
        model between float32 and float64.  Non-floating dtypes are rejected so
        parameters always stay differentiable.
        """
        dtype = np.dtype(dtype)
        if not np.issubdtype(dtype, np.floating):
            raise TypeError(f"Parameter dtype must be floating point, got {dtype}")
        if self.data.dtype != dtype:
            self.data = self.data.astype(dtype)
        if self.grad.dtype != dtype:
            self.grad = self.grad.astype(dtype)
        return self

    def apply_mask(self) -> None:
        """Zero out entries where ``mask`` is ``False`` (no-op when no mask is set)."""
        if self.mask is not None:
            self.data[~self.mask] = 0.0

    def copy(self) -> "Parameter":
        clone = Parameter(
            self.data.copy(), name=self.name, requires_grad=self.requires_grad, decay=self.decay
        )
        clone.grad[...] = self.grad
        clone.mask = None if self.mask is None else self.mask.copy()
        return clone

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"Parameter(shape={self.shape}, dtype={self.dtype}, "
            f"requires_grad={self.requires_grad}, decay={self.decay})"
        )


__all__ = ["Parameter"]

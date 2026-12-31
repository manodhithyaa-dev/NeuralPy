"""Loss base class, shape helpers and loss registry."""

from __future__ import annotations

import numpy as np


class Loss:
    """Base class for losses.

    A loss is a callable ``loss(pred, y) -> (scalar_loss, grad_pred)`` where
    ``grad_pred`` has the same shape as ``pred`` and is the gradient of the
    *mean* loss with respect to ``pred``.
    """

    name = "loss"

    def __call__(self, pred, y):  # pragma: no cover - interface
        raise NotImplementedError

    def get_config(self) -> dict:
        return {}

    def __repr__(self) -> str:
        cfg = ", ".join(f"{k}={v!r}" for k, v in self.get_config().items())
        return f"{type(self).__name__}({cfg})"


def _native_dispatch():
    """Return ``(backend, UnsupportedOperationError)`` for an active native backend.

    Imported lazily to avoid a circular import between the backend package and
    the authoritative NumPy loss definitions.
    """
    from ..backends import current_backend
    from ..backends.base import UnsupportedOperationError

    backend = current_backend()
    if getattr(backend, "prefers_native_ops", False):
        return backend, UnsupportedOperationError
    return None, UnsupportedOperationError


def to_float_array(x, name: str) -> np.ndarray:
    arr = np.asarray(x)
    if arr.dtype == object:
        raise TypeError(f"{name} must be numeric, got object dtype")
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)
    return arr


def align_regression_targets(pred, y, name: str = "loss"):
    """Validate and align regression predictions/targets to identical shapes.

    ``y`` with shape ``pred.shape[:-1]`` is accepted when ``pred`` has a
    trailing singleton dimension (e.g. pred ``(N, 1)`` and y ``(N,)``); the
    target is reshaped and the gradient keeps the prediction's shape.
    """
    p = to_float_array(pred, "prediction")
    t = to_float_array(y, "target")
    if p.shape != t.shape:
        # Keep the prediction's shape so the returned gradient always matches
        # ``pred`` (a trailing singleton output dimension may omit it in ``y``).
        if p.ndim >= 2 and p.shape[-1] == 1 and t.shape == p.shape[:-1]:
            t = t.reshape(p.shape)
        else:
            raise ValueError(
                f"{name}: prediction shape {np.shape(pred)} does not match target shape {np.shape(y)}"
            )
    if p.size == 0:
        raise ValueError(f"{name}: empty batch is not allowed")
    return p, t


# --------------------------------------------------------------------- registry
_LOSS_NAMES = {}


def register_loss(name: str, factory):
    """Register a loss factory under ``name`` (lower-case)."""
    _LOSS_NAMES[name.strip().lower()] = factory


def list_losses():
    return sorted(_LOSS_NAMES)


def get_loss(name: str, **kwargs):
    """Create a loss from its registered name (e.g. ``"cross_entropy"``)."""
    if not isinstance(name, str):
        raise TypeError(f"loss name must be a string, got {type(name).__name__}")
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in _LOSS_NAMES:
        raise ValueError(f"Unknown loss '{name}'. Available: {list_losses()}")
    return _LOSS_NAMES[key](**kwargs)


def resolve_loss(spec):
    """Return a loss callable from a name, ``Loss`` instance or compatible callable."""
    if isinstance(spec, str):
        return get_loss(spec)
    if isinstance(spec, Loss):
        return spec
    if callable(spec):
        return spec
    raise TypeError(f"loss must be a str, Loss instance or callable, got {type(spec).__name__}")


__all__ = [
    "Loss",
    "to_float_array",
    "align_regression_targets",
    "register_loss",
    "list_losses",
    "get_loss",
    "resolve_loss",
]

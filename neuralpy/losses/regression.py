"""Regression losses: MSE, MAE and Huber."""

from __future__ import annotations

import numpy as np

from ..utils.validation import check_positive_finite
from .base import Loss, _native_dispatch, align_regression_targets


class MSE(Loss):
    """Mean squared error: ``mean((pred - y) ** 2)``."""

    name = "mse"

    def __call__(self, pred, y):
        p, t = align_regression_targets(pred, y, "MSE")
        backend, unsupported = _native_dispatch()
        if backend is not None:
            try:
                return backend.mse_loss(p, t)
            except unsupported:
                pass
        diff = p - t
        loss = float(np.mean(diff ** 2))
        diff *= 2.0
        diff /= diff.size
        return loss, diff

    def get_config(self):
        return {}


class MAE(Loss):
    """Mean absolute error: ``mean(|pred - y|)``."""

    name = "mae"

    def __call__(self, pred, y):
        p, t = align_regression_targets(pred, y, "MAE")
        backend, unsupported = _native_dispatch()
        if backend is not None:
            try:
                return backend.mae_loss(p, t)
            except unsupported:
                pass
        diff = p - t
        loss = float(np.mean(np.abs(diff)))
        np.sign(diff, out=diff)
        diff /= diff.size
        return loss, diff

    def get_config(self):
        return {}


class Huber(Loss):
    """Huber loss (quadratic for ``|d| <= delta``, linear beyond)."""

    name = "huber"

    def __init__(self, delta: float = 1.0):
        delta = check_positive_finite(delta, "delta")
        self.delta = delta

    def __call__(self, pred, y):
        p, t = align_regression_targets(pred, y, "Huber")
        backend, unsupported = _native_dispatch()
        if backend is not None:
            try:
                return backend.huber_loss(p, t, self.delta)
            except unsupported:
                pass
        diff = p - t
        abs_d = np.abs(diff)
        quad = abs_d <= self.delta
        quad_loss = diff ** 2
        quad_loss *= 0.5
        abs_d -= 0.5 * self.delta
        abs_d *= self.delta
        np.copyto(abs_d, quad_loss, where=quad)
        loss = float(np.mean(abs_d))
        # Reuse ``quad`` values for the gradient before mutating ``diff``.
        quad_grad = diff.copy()
        np.sign(diff, out=diff)
        diff *= self.delta
        np.copyto(diff, quad_grad, where=quad)
        diff /= diff.size
        return loss, diff

    def get_config(self):
        return {"delta": self.delta}


__all__ = ["MSE", "MAE", "Huber"]

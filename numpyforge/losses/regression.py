"""Regression losses: MSE, MAE and Huber."""

from __future__ import annotations

import numpy as np

from .base import Loss, align_regression_targets


class MSE(Loss):
    """Mean squared error: ``mean((pred - y) ** 2)``."""

    name = "mse"

    def __call__(self, pred, y):
        p, t = align_regression_targets(pred, y, "MSE")
        diff = p - t
        loss = float(np.mean(diff ** 2))
        grad = 2.0 * diff / diff.size
        return loss, grad

    def get_config(self):
        return {}


class MAE(Loss):
    """Mean absolute error: ``mean(|pred - y|)``."""

    name = "mae"

    def __call__(self, pred, y):
        p, t = align_regression_targets(pred, y, "MAE")
        diff = p - t
        loss = float(np.mean(np.abs(diff)))
        grad = np.sign(diff) / diff.size
        return loss, grad

    def get_config(self):
        return {}


class Huber(Loss):
    """Huber loss (quadratic for ``|d| <= delta``, linear beyond)."""

    name = "huber"

    def __init__(self, delta: float = 1.0):
        delta = float(delta)
        if not np.isfinite(delta) or delta <= 0:
            raise ValueError(f"delta must be a positive finite number, got {delta}")
        self.delta = delta

    def __call__(self, pred, y):
        p, t = align_regression_targets(pred, y, "Huber")
        diff = p - t
        abs_d = np.abs(diff)
        quad = abs_d <= self.delta
        loss_elem = np.where(quad, 0.5 * diff ** 2, self.delta * (abs_d - 0.5 * self.delta))
        loss = float(np.mean(loss_elem))
        grad_elem = np.where(quad, diff, self.delta * np.sign(diff))
        return loss, grad_elem / diff.size

    def get_config(self):
        return {"delta": self.delta}


__all__ = ["MSE", "MAE", "Huber"]

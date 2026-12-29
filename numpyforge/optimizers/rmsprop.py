"""RMSProp optimizer."""

from __future__ import annotations

import numpy as np

from .base import Optimizer, _validate_nonnegative_finite, _validate_positive_finite


class RMSProp(Optimizer):
    """RMSProp with optional momentum and centered variance estimate."""

    def __init__(
        self,
        lr: float = 0.01,
        alpha: float = 0.99,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum: float = 0.0,
        centered: bool = False,
    ):
        super().__init__(lr=lr, weight_decay=weight_decay)
        alpha = _validate_nonnegative_finite(alpha, "alpha")
        if alpha >= 1.0:
            raise ValueError(f"alpha must be in [0, 1), got {alpha}")
        eps = _validate_positive_finite(eps, "eps")
        momentum = _validate_nonnegative_finite(momentum, "momentum")
        self.alpha = alpha
        self.eps = eps
        self.momentum = momentum
        self.centered = bool(centered)

    def _update(self, name, param, grad, state):
        sq = state.get("square_avg")
        if sq is None:
            sq = np.zeros_like(param.data)
        sq *= self.alpha
        sq += (1.0 - self.alpha) * grad * grad
        state["square_avg"] = sq
        if self.centered:
            grad_avg = state.get("grad_avg")
            if grad_avg is None:
                grad_avg = np.zeros_like(param.data)
            grad_avg *= self.alpha
            grad_avg += (1.0 - self.alpha) * grad
            state["grad_avg"] = grad_avg
            denom = np.sqrt(np.maximum(sq - grad_avg * grad_avg, 0.0)) + self.eps
        else:
            denom = np.sqrt(sq) + self.eps
        update = grad / denom
        if self.momentum > 0.0:
            buf = state.get("momentum_buffer")
            if buf is None:
                buf = np.zeros_like(param.data)
            buf *= self.momentum
            buf += update
            state["momentum_buffer"] = buf
            update = buf
        param.data -= self.lr * update

    def get_config(self):
        cfg = super().get_config()
        cfg.update(
            {"alpha": self.alpha, "eps": self.eps, "momentum": self.momentum, "centered": self.centered}
        )
        return cfg

    @property
    def state_slots(self) -> int:
        # square_avg (+ grad_avg when centered) (+ momentum_buffer when momentum > 0).
        return 1 + (1 if self.centered else 0) + (1 if self.momentum > 0.0 else 0)


__all__ = ["RMSProp"]

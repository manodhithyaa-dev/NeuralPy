"""Stochastic gradient descent with optional momentum and Nesterov acceleration."""

from __future__ import annotations

import numpy as np

from .base import Optimizer, _validate_nonnegative_finite


class SGD(Optimizer):
    """SGD with (Nesterov) momentum and coupled L2 weight decay."""

    def __init__(
        self,
        lr: float = 0.1,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        dampening: float = 0.0,
        nesterov: bool = False,
    ):
        super().__init__(lr=lr, weight_decay=weight_decay)
        momentum = _validate_nonnegative_finite(momentum, "momentum")
        dampening = _validate_nonnegative_finite(dampening, "dampening")
        if dampening > 1.0:
            raise ValueError(f"dampening must be in [0, 1], got {dampening}")
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum requires momentum > 0 and dampening == 0")
        self.momentum = momentum
        self.dampening = dampening
        self.nesterov = bool(nesterov)

    def _update(self, name, param, grad, state):
        if self.momentum != 0.0:
            buf = state.get("momentum_buffer")
            if buf is None:
                buf = grad.copy()
            else:
                buf *= self.momentum
                buf += (1.0 - self.dampening) * grad
            state["momentum_buffer"] = buf
            if self.nesterov:
                update = grad + self.momentum * buf
            else:
                update = buf
        else:
            update = grad
        param.data -= self.lr * update

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"momentum": self.momentum, "dampening": self.dampening, "nesterov": self.nesterov})
        return cfg

    @property
    def state_slots(self) -> int:
        return 1 if self.momentum != 0.0 else 0


__all__ = ["SGD"]

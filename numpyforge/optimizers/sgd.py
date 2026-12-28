"""Stochastic gradient descent with optional momentum and Nesterov acceleration."""

from __future__ import annotations

import numpy as np

from .base import Optimizer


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
        momentum = float(momentum)
        dampening = float(dampening)
        if momentum < 0:
            raise ValueError(f"momentum must be non-negative, got {momentum}")
        if not 0.0 <= dampening <= 1.0:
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


__all__ = ["SGD"]

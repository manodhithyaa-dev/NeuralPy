"""Adam optimizer (Kingma & Ba, 2015) with optional AMSGrad."""

from __future__ import annotations

import numpy as np

from .base import Optimizer, _validate_positive_finite


class Adam(Optimizer):
    """Adam with coupled L2 weight decay.

    Use :class:`AdamW` for decoupled weight decay.
    """

    def __init__(
        self,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
    ):
        super().__init__(lr=lr, weight_decay=weight_decay)
        if isinstance(betas, (str, bytes, bool, np.bool_)):
            raise ValueError(f"betas must be a pair of floats, got {betas!r}")
        try:
            if len(betas) != 2:
                raise ValueError(f"betas must be a pair of floats, got {betas!r}")
            raw_beta1, raw_beta2 = betas[0], betas[1]
        except (TypeError, KeyError, IndexError) as exc:
            raise ValueError(f"betas must be a pair of floats, got {betas!r}") from exc
        parsed = []
        for raw_beta in (raw_beta1, raw_beta2):
            if isinstance(raw_beta, (bool, np.bool_)):
                raise TypeError(f"betas must contain real numbers, got {betas!r}")
            try:
                parsed.append(float(raw_beta))
            except (TypeError, ValueError) as exc:
                raise TypeError(f"betas must contain real numbers, got {betas!r}") from exc
        beta1, beta2 = parsed
        if not (np.isfinite(beta1) and np.isfinite(beta2) and 0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError(f"betas must be in [0, 1), got {betas!r}")
        eps = _validate_positive_finite(eps, "eps")
        self.betas = (beta1, beta2)
        self.eps = eps
        self.amsgrad = bool(amsgrad)

    def _update(self, name, param, grad, state):
        beta1, beta2 = self.betas
        step = int(state.get("step", 0)) + 1
        state["step"] = step
        m = state.get("exp_avg")
        v = state.get("exp_avg_sq")
        if m is None:
            m = np.zeros_like(param.data)
            v = np.zeros_like(param.data)
        m *= beta1
        m += (1.0 - beta1) * grad
        v *= beta2
        v += (1.0 - beta2) * grad * grad
        state["exp_avg"] = m
        state["exp_avg_sq"] = v
        bias1 = 1.0 - beta1 ** step
        bias2 = 1.0 - beta2 ** step
        if self.amsgrad:
            vmax = state.get("max_exp_avg_sq")
            vmax = v.copy() if vmax is None else np.maximum(vmax, v)
            state["max_exp_avg_sq"] = vmax
            denom = np.sqrt(vmax) / np.sqrt(bias2) + self.eps
            update = (m / bias1) / denom
        else:
            update = (m / bias1) / (np.sqrt(v / bias2) + self.eps)
        param.data -= self.lr * update

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"betas": list(self.betas), "eps": self.eps, "amsgrad": self.amsgrad})
        return cfg

    @property
    def state_slots(self) -> int:
        # exp_avg + exp_avg_sq (+ max_exp_avg_sq when amsgrad).
        return 3 if self.amsgrad else 2


__all__ = ["Adam"]

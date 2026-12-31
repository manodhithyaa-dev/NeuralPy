"""AdamW: Adam with decoupled weight decay (Loshchilov & Hutter, 2019)."""

from __future__ import annotations

from .adam import Adam


class AdamW(Adam):
    """Adam with decoupled weight decay.

    Weight decay is applied as ``p <- p - lr * weight_decay * p`` (only to
    parameters with ``decay=True``) independently of the adaptive gradient
    update.  Default ``weight_decay`` is 0.01.
    """

    _coupled_weight_decay = False

    def __init__(
        self,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        amsgrad: bool = False,
    ):
        super().__init__(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad)

    def step(self, target, *, backend=None):
        # Ensure the decoupled flag is respected even if a subclass toggles it.
        self._coupled_weight_decay = False
        return super().step(target, backend=backend)

    def _update(self, name, param, grad, state):
        factor = 1.0
        if self.weight_decay > 0.0 and param.decay:
            factor = 1.0 - self.lr * self.weight_decay
        self._adam_update(name, param, grad, state, decay_factor=factor)


__all__ = ["AdamW"]

"""Optimizers and gradient clipping helpers."""

from .adam import Adam
from .adamw import AdamW
from .base import (
    Optimizer,
    clip_grad_norm_,
    clip_grad_value_,
    compute_grad_norm,
    get_optimizer,
    list_optimizers,
    register_optimizer,
    resolve_optimizer,
)
from .rmsprop import RMSProp
from .sgd import SGD

register_optimizer("sgd", SGD)
register_optimizer("rmsprop", RMSProp)
register_optimizer("rms_prop", RMSProp)
register_optimizer("adam", Adam)
register_optimizer("adamw", AdamW)

__all__ = [
    "Optimizer",
    "SGD",
    "RMSProp",
    "Adam",
    "AdamW",
    "clip_grad_norm_",
    "clip_grad_value_",
    "compute_grad_norm",
    "register_optimizer",
    "list_optimizers",
    "get_optimizer",
    "resolve_optimizer",
]

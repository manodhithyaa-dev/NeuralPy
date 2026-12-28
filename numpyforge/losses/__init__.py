"""Loss functions and the loss registry."""

from .base import Loss, get_loss, list_losses, register_loss, resolve_loss
from .classification import BinaryCrossEntropy, CrossEntropy
from .regression import MAE, MSE, Huber
from .regularization import L1Regularizer, L2Regularizer, WeightDecay, l1_penalty, l2_penalty

register_loss("mse", MSE)
register_loss("mean_squared_error", MSE)
register_loss("l2_loss", MSE)
register_loss("mae", MAE)
register_loss("mean_absolute_error", MAE)
register_loss("l1_loss", MAE)
register_loss("huber", Huber)
register_loss("cross_entropy", CrossEntropy)
register_loss("categorical_cross_entropy", CrossEntropy)
register_loss("ce", CrossEntropy)
register_loss("binary_cross_entropy", BinaryCrossEntropy)
register_loss("bce", BinaryCrossEntropy)
register_loss("bce_with_logits", BinaryCrossEntropy)

__all__ = [
    "Loss",
    "MSE",
    "MAE",
    "Huber",
    "CrossEntropy",
    "BinaryCrossEntropy",
    "L1Regularizer",
    "L2Regularizer",
    "WeightDecay",
    "l1_penalty",
    "l2_penalty",
    "register_loss",
    "list_losses",
    "get_loss",
    "resolve_loss",
]

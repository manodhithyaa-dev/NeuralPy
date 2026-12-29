"""Classification losses operating on raw logits."""

from __future__ import annotations

import numpy as np

from ..core.operations import log_softmax, one_hot, sigmoid, softmax
from ..utils.validation import check_probability
from .base import Loss, to_float_array


def _as_logits(pred, name):
    z = to_float_array(pred, "prediction")
    if z.ndim != 2:
        raise ValueError(f"{name} expects 2-D logits of shape (batch, classes), got shape {z.shape}")
    if z.shape[0] == 0 or z.shape[1] == 0:
        raise ValueError(f"{name} received an empty logits array of shape {z.shape}")
    return z


class CrossEntropy(Loss):
    """Softmax cross-entropy on raw logits (no softmax layer before it).

    Parameters
    ----------
    label_smoothing : float
        Smoothing factor ``eps`` in ``[0, 1)``: targets become
        ``(1 - eps) * onehot + eps / num_classes``.
    class_weights : array-like of shape (num_classes,), optional
        Non-negative per-class weights.  The loss is the weighted mean
        ``sum_n w_n * loss_n / sum_n w_n``.
    ignore_index : int, optional
        Target label ignored in the loss (integer labels only).

    Targets
    -------
    * Integer labels of shape ``(batch,)`` with values in ``[0, num_classes)``.
    * Soft targets / class probabilities of shape ``(batch, num_classes)``
      whose rows sum to 1.
    """

    name = "cross_entropy"

    def __init__(self, label_smoothing: float = 0.0, class_weights=None, ignore_index: int | None = None):
        self.label_smoothing = check_probability(label_smoothing, "label_smoothing", allow_one=False)
        if class_weights is not None:
            w = np.asarray(class_weights, dtype=np.float64)
            if w.ndim != 1 or w.size == 0:
                raise ValueError("class_weights must be a non-empty 1-D array")
            if not np.all(np.isfinite(w)) or np.any(w < 0):
                raise ValueError("class_weights must be finite and non-negative")
            self.class_weights = w
        else:
            self.class_weights = None
        if ignore_index is not None and (
            isinstance(ignore_index, (bool, np.bool_)) or not isinstance(ignore_index, (int, np.integer))
        ):
            raise TypeError(f"ignore_index must be an int or None, got {type(ignore_index).__name__}")
        self.ignore_index = None if ignore_index is None else int(ignore_index)

    def _targets(self, y, num_classes: int, batch: int):
        y_arr = np.asarray(y)
        eps = self.label_smoothing
        if y_arr.ndim == 2:
            if y_arr.shape != (batch, num_classes):
                raise ValueError(
                    f"CrossEntropy: soft targets must have shape {(batch, num_classes)}, got {y_arr.shape}"
                )
            targets = to_float_array(y_arr, "target")
            if not np.all(np.isfinite(targets)) or np.any(targets < -1e-12):
                raise ValueError("soft targets must be finite and non-negative")
            if not np.allclose(targets.sum(axis=1), 1.0, atol=1e-3):
                raise ValueError("soft targets must sum to 1 along the class axis")
            targets = targets / targets.sum(axis=1, keepdims=True)
            if eps > 0:
                targets = (1.0 - eps) * targets + eps / num_classes
            return targets, None
        if y_arr.ndim != 1 or y_arr.shape[0] != batch:
            raise ValueError(
                f"CrossEntropy: integer labels must have shape ({batch},), got {y_arr.shape}"
            )
        if np.issubdtype(y_arr.dtype, np.integer):
            labels = y_arr.astype(np.int64)
        elif np.issubdtype(y_arr.dtype, np.floating) and np.all(np.equal(np.mod(y_arr, 1), 0)):
            labels = y_arr.astype(np.int64)
        else:
            raise TypeError("CrossEntropy: labels must be integers (or pass soft targets as a (N, C) matrix)")
        valid = np.ones(batch, dtype=bool)
        if self.ignore_index is not None:
            valid = labels != self.ignore_index
            checked = labels[valid]
        else:
            checked = labels
        if checked.size and (checked.min() < 0 or checked.max() >= num_classes):
            raise ValueError(
                f"CrossEntropy: labels must be in [0, {num_classes}), got range "
                f"[{checked.min()}, {checked.max()}]"
            )
        targets = one_hot(labels, num_classes) if valid.all() else one_hot(np.where(valid, labels, 0), num_classes)
        if eps > 0:
            targets = np.where(valid[:, None], (1.0 - eps) * targets + eps / num_classes, 0.0)
        return targets, valid

    def __call__(self, pred, y):
        z = _as_logits(pred, "CrossEntropy")
        batch, num_classes = z.shape
        if self.class_weights is not None and self.class_weights.size != num_classes:
            raise ValueError(
                f"class_weights has length {self.class_weights.size}, expected num_classes={num_classes}"
            )
        targets, valid = self._targets(y, num_classes, batch)
        integer_labels = valid is not None
        log_p = log_softmax(z, axis=1)
        probs = np.exp(log_p)
        per_sample = -np.sum(targets * log_p, axis=1)
        if valid is None:
            valid = np.ones(batch, dtype=bool)
        if self.class_weights is not None:
            if integer_labels:
                # Consult the valid mask before indexing so an ignored label
                # outside [0, num_classes) (e.g. -100) is safe.
                labels = np.where(valid, np.asarray(y).astype(np.int64), 0)
                weights = self.class_weights[labels]
            else:
                weights = targets @ self.class_weights
            weights = np.where(valid, weights, 0.0)
        else:
            weights = valid.astype(np.float64)
        denom = float(weights.sum())
        if denom <= 0:
            raise ValueError("CrossEntropy: no valid (non-ignored) samples in batch or weights sum to zero")
        loss = float(np.sum(weights * per_sample) / denom)
        grad = (probs - targets) * weights[:, None] / denom
        return loss, grad

    def get_config(self):
        return {
            "label_smoothing": self.label_smoothing,
            "class_weights": None if self.class_weights is None else self.class_weights.tolist(),
            "ignore_index": self.ignore_index,
        }


class BinaryCrossEntropy(Loss):
    """Binary cross-entropy on raw logits with targets in ``[0, 1]``.

    Targets may be hard labels (0/1) or probabilities.  Inputs with shape
    ``(N, 1)`` and targets ``(N,)`` are aligned automatically.
    """

    name = "binary_cross_entropy"

    def __call__(self, pred, y):
        z = to_float_array(pred, "prediction")
        t = to_float_array(y, "target")
        if z.shape != t.shape:
            if z.ndim >= 2 and z.shape[-1] == 1 and t.shape == z.shape[:-1]:
                t = t.reshape(z.shape)
            else:
                raise ValueError(
                    f"BinaryCrossEntropy: prediction shape {np.shape(pred)} does not match target shape {np.shape(y)}"
                )
        if z.size == 0:
            raise ValueError("BinaryCrossEntropy received an empty batch")
        if not np.all(np.isfinite(t)) or np.any(t < 0.0) or np.any(t > 1.0):
            raise ValueError("BinaryCrossEntropy targets must be finite and within [0, 1]")
        loss = float(np.mean(np.logaddexp(0.0, z) - t * z))
        grad = (sigmoid(z) - t) / z.size
        return loss, grad

    def get_config(self):
        return {}


__all__ = ["CrossEntropy", "BinaryCrossEntropy"]

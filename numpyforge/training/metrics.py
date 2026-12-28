"""Metrics and the evaluation routine used by models and the trainer."""

from __future__ import annotations

import numpy as np

from ..core.operations import sigmoid
from ..losses.classification import BinaryCrossEntropy, CrossEntropy


# ------------------------------------------------------------ functional API
def _labels_from_logits(y_pred) -> np.ndarray:
    arr = np.asarray(y_pred)
    if arr.ndim == 2:
        return np.argmax(arr, axis=1)
    return arr


def accuracy_score(y_true, y_pred) -> float:
    """Classification accuracy.

    ``y_pred`` may be labels (1-D) or class scores/logits/probabilities
    (2-D, argmax over the last axis).
    """
    y_true = np.asarray(y_true)
    pred = _labels_from_logits(y_pred)
    if y_true.ndim != 1 or pred.ndim != 1 or y_true.shape[0] != pred.shape[0]:
        raise ValueError(
            f"accuracy_score expects matching 1-D labels, got y_true {y_true.shape} and y_pred {np.shape(y_pred)}"
        )
    if y_true.size == 0:
        raise ValueError("accuracy_score received empty inputs")
    return float(np.mean(pred == y_true))


def confusion_matrix(y_true, y_pred, num_classes: int | None = None) -> np.ndarray:
    """Integer confusion matrix ``[true, predicted]``."""
    y_true = np.asarray(y_true).astype(np.int64).reshape(-1)
    pred = _labels_from_logits(y_pred).astype(np.int64).reshape(-1)
    if y_true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same number of samples")
    if num_classes is None:
        num_classes = int(max(y_true.max(), pred.max())) + 1
    if np.any(y_true < 0) or np.any(y_true >= num_classes) or np.any(pred < 0) or np.any(pred >= num_classes):
        raise ValueError("labels out of range for confusion matrix")
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, pred), 1)
    return cm


def precision_recall_f1(y_true, y_pred, average: str = "macro"):
    """Precision, recall and F1 for binary or multiclass label predictions."""
    y_true = np.asarray(y_true).astype(np.int64).reshape(-1)
    pred = _labels_from_logits(y_pred).astype(np.int64).reshape(-1)
    cm = confusion_matrix(y_true, pred)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    if average == "binary":
        if cm.shape[0] != 2:
            raise ValueError("average='binary' requires exactly two classes")
        p = tp[1] / max(tp[1] + fp[1], 1.0)
        r = tp[1] / max(tp[1] + fn[1], 1.0)
        f1 = 2 * p * r / max(p + r, 1e-12)
        return float(p), float(r), float(f1)
    if average == "macro":
        p = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        r = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
        f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)
        return float(p.mean()), float(r.mean()), float(f1.mean())
    if average == "weighted":
        support = cm.sum(axis=1).astype(np.float64)
        p = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        r = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
        f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)
        w = support / max(support.sum(), 1.0)
        return float((p * w).sum()), float((r * w).sum()), float((f1 * w).sum())
    raise ValueError("average must be 'macro', 'weighted' or 'binary'")


# --------------------------------------------------------------- metric classes
class Metric:
    name = "metric"

    def __call__(self, y_true, y_pred, loss_fn=None) -> float:
        raise NotImplementedError

    def __repr__(self):
        return f"{type(self).__name__}()"


class Accuracy(Metric):
    """Accuracy from labels or class logits/probabilities."""

    name = "accuracy"

    def __call__(self, y_true, y_pred, loss_fn=None) -> float:
        return accuracy_score(y_true, y_pred)


class BinaryAccuracy(Metric):
    """Binary accuracy thresholding predictions at ``threshold``."""

    name = "binary_accuracy"

    def __init__(self, threshold: float = 0.5):
        self.threshold = float(threshold)

    def __call__(self, y_true, y_pred, loss_fn=None) -> float:
        t = np.asarray(y_true)
        p = np.asarray(y_pred)
        if p.shape != t.shape and p.ndim >= 2 and p.shape[-1] == 1 and t.shape == p.shape[:-1]:
            p = p.reshape(t.shape)
        if p.shape != t.shape:
            raise ValueError(f"BinaryAccuracy: shapes {t.shape} and {p.shape} do not match")
        if isinstance(loss_fn, BinaryCrossEntropy):
            p = sigmoid(p)  # model outputs logits for BCE
        return float(np.mean((p >= self.threshold).astype(np.float64) == t))


class MeanSquaredError(Metric):
    name = "mse"

    def __call__(self, y_true, y_pred, loss_fn=None) -> float:
        t = np.asarray(y_true, dtype=np.float64)
        p = np.asarray(y_pred, dtype=np.float64)
        if p.shape != t.shape and p.ndim >= 2 and p.shape[-1] == 1 and t.shape == p.shape[:-1]:
            p = p.reshape(t.shape)
        if p.shape != t.shape:
            raise ValueError(f"MSE metric: shapes {t.shape} and {p.shape} do not match")
        return float(np.mean((p - t) ** 2))


class MeanAbsoluteError(Metric):
    name = "mae"

    def __call__(self, y_true, y_pred, loss_fn=None) -> float:
        t = np.asarray(y_true, dtype=np.float64)
        p = np.asarray(y_pred, dtype=np.float64)
        if p.shape != t.shape and p.ndim >= 2 and p.shape[-1] == 1 and t.shape == p.shape[:-1]:
            p = p.reshape(t.shape)
        if p.shape != t.shape:
            raise ValueError(f"MAE metric: shapes {t.shape} and {p.shape} do not match")
        return float(np.mean(np.abs(p - t)))


class R2Score(Metric):
    name = "r2"

    def __call__(self, y_true, y_pred, loss_fn=None) -> float:
        t = np.asarray(y_true, dtype=np.float64)
        p = np.asarray(y_pred, dtype=np.float64)
        if p.shape != t.shape and p.ndim >= 2 and p.shape[-1] == 1 and t.shape == p.shape[:-1]:
            p = p.reshape(t.shape)
        if p.shape != t.shape:
            raise ValueError(f"R2Score: shapes {t.shape} and {p.shape} do not match")
        ss_res = float(np.sum((t - p) ** 2))
        ss_tot = float(np.sum((t - t.mean()) ** 2))
        if ss_tot == 0.0:
            return 1.0 if ss_res == 0.0 else 0.0
        return 1.0 - ss_res / ss_tot


_METRICS = {
    "accuracy": Accuracy,
    "acc": Accuracy,
    "binary_accuracy": BinaryAccuracy,
    "bin_acc": BinaryAccuracy,
    "mse": MeanSquaredError,
    "mae": MeanAbsoluteError,
    "r2": R2Score,
    "r2_score": R2Score,
}


def get_metric(spec) -> Metric:
    if isinstance(spec, Metric):
        return spec
    if callable(spec) and not isinstance(spec, str):
        return spec
    if isinstance(spec, str):
        key = spec.strip().lower().replace("-", "_").replace(" ", "_")
        if key not in _METRICS:
            raise ValueError(f"Unknown metric '{spec}'. Available: {sorted(_METRICS)}")
        return _METRICS[key]()
    raise TypeError(f"metric must be a string, Metric instance or callable, got {type(spec).__name__}")


def default_metrics_for_loss(loss_fn) -> list:
    """Metrics tracked automatically for a given loss."""
    if isinstance(loss_fn, CrossEntropy):
        return [Accuracy()]
    if isinstance(loss_fn, BinaryCrossEntropy):
        return [BinaryAccuracy()]
    return []


def compute_metrics(y_true, y_pred, loss_fn=None, metrics=None) -> dict:
    """Compute metric values for full prediction arrays."""
    if metrics is None:
        metric_objs = default_metrics_for_loss(loss_fn)
    else:
        if isinstance(metrics, (str, Metric)) or callable(metrics) and not isinstance(metrics, (list, tuple)):
            metrics = [metrics]
        metric_objs = [get_metric(m) for m in metrics]
    results = {}
    for m in metric_objs:
        name = getattr(m, "name", None) or getattr(m, "__name__", "metric")
        if name in results:
            name = f"{name}_2"
        results[name] = float(m(y_true, y_pred, loss_fn))
    return results


# ---------------------------------------------------------------- evaluation
def evaluate_predictions(model, x, y, batch_size=None, metrics=None, return_dict=True):
    """Shared evaluation loop used by ``Model.evaluate`` and ``Trainer.evaluate``."""
    from ..utils.validation import check_positive_int

    if model.loss_fn is None:
        raise RuntimeError("Model has no loss configured; call compile(optimizer=..., loss=...) first")
    x = np.asarray(x)
    y = np.asarray(y)
    if x.ndim == 0 or y.ndim == 0:
        raise ValueError("x and y must have at least one dimension")
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"x and y must have the same number of samples, got {x.shape[0]} and {y.shape[0]}")
    if x.shape[0] == 0:
        raise ValueError("Cannot evaluate on an empty dataset")
    if batch_size is not None:
        batch_size = check_positive_int(batch_size, "batch_size")
    if not np.issubdtype(x.dtype, np.floating):
        x = x.astype(np.float64)
    n = x.shape[0]
    bs = batch_size or n

    modes = [(m, m.training) for m in model.modules()]
    model.eval()
    try:
        outputs = []
        data_total = 0.0
        aux_total = 0.0
        for start in range(0, n, bs):
            xb = x[start : start + bs]
            yb = y[start : start + bs]
            pred = model.forward(xb, training=False)
            loss_value, _ = model.compute_loss(pred, yb)
            data_total += float(loss_value) * xb.shape[0]
            aux_total += float(model.total_auxiliary_loss()) * xb.shape[0]
            outputs.append(np.asarray(pred))
    finally:
        for m, mode in modes:
            object.__setattr__(m, "_training", mode)
    y_pred = np.concatenate(outputs, axis=0) if len(outputs) > 1 else outputs[0]
    data_loss = data_total / n
    aux_loss = aux_total / n
    total_loss = data_loss + aux_loss
    if not return_dict:
        return float(total_loss)
    result = {"loss": float(total_loss), "data_loss": float(data_loss), "aux_loss": float(aux_loss)}
    result.update(compute_metrics(y, y_pred, model.loss_fn, metrics))
    return result


__all__ = [
    "accuracy_score",
    "confusion_matrix",
    "precision_recall_f1",
    "Metric",
    "Accuracy",
    "BinaryAccuracy",
    "MeanSquaredError",
    "MeanAbsoluteError",
    "R2Score",
    "get_metric",
    "default_metrics_for_loss",
    "compute_metrics",
    "evaluate_predictions",
]

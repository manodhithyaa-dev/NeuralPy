"""Metrics and the evaluation routine used by models and the trainer."""

from __future__ import annotations

import numpy as np

from ..core.operations import sigmoid
from ..losses.classification import BinaryCrossEntropy, CrossEntropy
from ..utils.validation import check_probability


# ------------------------------------------------------------ functional API
def _labels_from_logits(y_pred) -> np.ndarray:
    arr = np.asarray(y_pred)
    if arr.ndim == 2:
        if arr.shape[1] == 0:
            raise ValueError("y_pred class dimension must be non-empty")
        return np.argmax(arr, axis=1)
    return arr


def _as_integer_labels(values, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D label array, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if arr.dtype == object or arr.dtype.kind in ("U", "S", "V"):
        raise TypeError(f"{name} must contain integer labels, got dtype {arr.dtype}")
    if np.issubdtype(arr.dtype, np.bool_):
        raise TypeError(f"{name} must contain integer labels, got bool")
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.int64, copy=False)
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite labels")
        if not np.all(arr == np.floor(arr)):
            raise ValueError(f"{name} must contain integer-valued labels, got fractional values")
        return arr.astype(np.int64)
    raise TypeError(f"{name} must contain integer labels, got dtype {arr.dtype}")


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
    y_true = _as_integer_labels(y_true, "y_true")
    pred = _as_integer_labels(_labels_from_logits(y_pred), "y_pred")
    if y_true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same number of samples")
    if num_classes is None:
        num_classes = int(max(y_true.max(), pred.max())) + 1
    else:
        if (
            isinstance(num_classes, (bool, np.bool_))
            or not isinstance(num_classes, (int, np.integer))
            or num_classes <= 0
        ):
            raise ValueError(f"num_classes must be a positive integer or None, got {num_classes!r}")
        num_classes = int(num_classes)
    if np.any(y_true < 0) or np.any(y_true >= num_classes) or np.any(pred < 0) or np.any(pred >= num_classes):
        raise ValueError("labels out of range for confusion matrix")
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, pred), 1)
    return cm


def precision_recall_f1(y_true, y_pred, average: str = "macro"):
    """Precision, recall and F1 for binary or multiclass label predictions."""
    cm = confusion_matrix(y_true, y_pred)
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
        self.threshold = check_probability(threshold, "threshold")

    def __call__(self, y_true, y_pred, loss_fn=None) -> float:
        t = np.asarray(y_true)
        p = np.asarray(y_pred)
        if p.shape != t.shape and p.ndim >= 2 and p.shape[-1] == 1 and t.shape == p.shape[:-1]:
            p = p.reshape(t.shape)
        if p.shape != t.shape:
            raise ValueError(f"BinaryAccuracy: shapes {t.shape} and {p.shape} do not match")
        if t.size == 0:
            raise ValueError("BinaryAccuracy received empty inputs")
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
        if t.size == 0:
            raise ValueError("MeanSquaredError received empty inputs")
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
        if t.size == 0:
            raise ValueError("MeanAbsoluteError received empty inputs")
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
        if t.size == 0:
            raise ValueError("R2Score received empty inputs")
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
        base = getattr(m, "name", None) or getattr(m, "__name__", "metric")
        name = base
        suffix = 1
        while name in results:
            suffix += 1
            name = f"{base}_{suffix}"
        results[name] = float(m(y_true, y_pred, loss_fn))
    return results



def _try_streaming_metric_plan(metrics, loss_fn):
    """Return resolved metrics when every one can be accumulated per batch.

    Accuracy/BinaryAccuracy only need the per-batch correct count, so the
    evaluation loop can avoid retaining the full prediction matrix (which can
    be gigabytes for wide classifiers).  Return ``None`` for any other metric
    specification so the caller falls back to the exact full-concatenation
    path and preserves custom metric semantics and errors.
    """
    try:
        if metrics is None:
            objs = default_metrics_for_loss(loss_fn)
        elif isinstance(metrics, (str, Metric)) or (
            callable(metrics) and not isinstance(metrics, (list, tuple))
        ):
            objs = [get_metric(metrics)]
        elif isinstance(metrics, (list, tuple)):
            objs = [get_metric(m) for m in metrics]
        else:
            return None
    except Exception:
        return None
    if all(type(m) is Accuracy or type(m) is BinaryAccuracy for m in objs):
        return objs
    return None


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

    # For return_dict=False predictions are not needed at all; for common
    # classification metrics only per-batch match counts are needed.  Avoid
    # materialising/conatenating the full (N, C) prediction matrix in both
    # cases (it can be tens of gigabytes for wide classifiers).
    plan = _try_streaming_metric_plan(metrics, model.loss_fn) if return_dict else None
    streaming = bool(return_dict and plan is not None)
    outputs = [] if (return_dict and not streaming) else None
    if streaming:
        metric_counts = [0] * len(plan)

    modes = [(m, m.training) for m in model.modules()]
    model.eval()
    try:
        data_total = 0.0
        aux_total = 0.0
        for start in range(0, n, bs):
            xb = x[start : start + bs]
            yb = y[start : start + bs]
            pred = model.forward(xb, training=False)
            loss_value, _ = model.compute_loss(pred, yb)
            data_total += float(loss_value) * xb.shape[0]
            aux_total += float(model.total_auxiliary_loss()) * xb.shape[0]
            if return_dict:
                pred_arr = np.asarray(pred)
                if streaming:
                    for i, metric in enumerate(plan):
                        if type(metric) is Accuracy:
                            pred_labels = _labels_from_logits(pred_arr)
                            yb_arr = np.asarray(yb)
                            if (
                                yb_arr.ndim != 1
                                or pred_labels.ndim != 1
                                or yb_arr.shape[0] != pred_labels.shape[0]
                            ):
                                raise ValueError(
                                    f"accuracy_score expects matching 1-D labels, got y_true "
                                    f"{yb_arr.shape} and y_pred {np.shape(pred_arr)}"
                                )
                            metric_counts[i] += int(np.count_nonzero(pred_labels == yb_arr))
                        else:
                            t_batch = np.asarray(yb)
                            p_batch = pred_arr
                            if (
                                p_batch.shape != t_batch.shape
                                and p_batch.ndim >= 2
                                and p_batch.shape[-1] == 1
                                and t_batch.shape == p_batch.shape[:-1]
                            ):
                                p_batch = p_batch.reshape(t_batch.shape)
                            if p_batch.shape != t_batch.shape:
                                raise ValueError(
                                    f"BinaryAccuracy: shapes {t_batch.shape} and {p_batch.shape} do not match"
                                )
                            if t_batch.size == 0:
                                raise ValueError("BinaryAccuracy received empty inputs")
                            if isinstance(model.loss_fn, BinaryCrossEntropy):
                                p_batch = sigmoid(p_batch)
                            metric_counts[i] += int(
                                np.count_nonzero(
                                    (p_batch >= metric.threshold).astype(np.float64) == t_batch
                                )
                            )
                else:
                    outputs.append(pred_arr)
    finally:
        for m, mode in modes:
            object.__setattr__(m, "_training", mode)
    data_loss = data_total / n
    aux_loss = aux_total / n
    # Regularization is a global (non-per-sample) penalty; include it once so
    # that ``loss`` matches the training objective and the documented behaviour
    # (``loss == data_loss + aux_loss + regularization``).  ``add_grads=False``
    # keeps evaluation free of side effects.
    reg_loss = float(model.regularization_loss(add_grads=False))
    total_loss = data_loss + aux_loss + reg_loss
    if not return_dict:
        return float(total_loss)
    result = {"loss": float(total_loss), "data_loss": float(data_loss), "aux_loss": float(aux_loss)}
    if streaming:
        metric_results = {}
        for metric, count in zip(plan, metric_counts):
            base = getattr(metric, "name", None) or getattr(metric, "__name__", "metric")
            name = base
            suffix = 1
            while name in metric_results:
                suffix += 1
                name = f"{base}_{suffix}"
            metric_results[name] = float(count / n)
        result.update(metric_results)
    else:
        y_pred = np.concatenate(outputs, axis=0) if len(outputs) > 1 else outputs[0]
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

"""Classification losses operating on raw logits."""

from __future__ import annotations

import numpy as np

from ..core.operations import log_softmax, one_hot, sigmoid, softmax
from ..utils.validation import check_probability
from .base import Loss, _native_dispatch, to_float_array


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

    def _integer_labels(self, y, num_classes: int, batch: int):
        """Validate integer labels and return ``(labels, valid_mask)``."""
        y_arr = np.asarray(y)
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
        return labels, valid

    def __call__(self, pred, y):
        z = _as_logits(pred, "CrossEntropy")
        batch, num_classes = z.shape
        if self.class_weights is not None and self.class_weights.size != num_classes:
            raise ValueError(
                f"class_weights has length {self.class_weights.size}, expected num_classes={num_classes}"
            )
        y_arr = np.asarray(y)
        if y_arr.ndim == 1:
            # Validate integer labels first (preserves error ordering).
            labels, valid = self._integer_labels(y, num_classes, batch)
            backend, unsupported = _native_dispatch()
            if (
                backend is not None
                and z.dtype == np.float64
                and z.flags.c_contiguous
                and np.isfinite(z).all()
            ):
                try:
                    return backend.cross_entropy_loss(
                        z,
                        labels,
                        label_smoothing=self.label_smoothing,
                        class_weights=self.class_weights,
                        ignore_index=self.ignore_index,
                    )
                except unsupported:
                    pass
            row_max = np.max(z, axis=1, keepdims=True)
            row_min = np.min(z, axis=1, keepdims=True)
            # Keep the exact dense-target math for -inf/NaN/+inf logits
            # (including its 0 * -inf conventions); the fused path below is
            # mathematically identical and warning-free for finite logits.
            if (
                np.isneginf(row_min).any()
                or np.isnan(row_max).any()
                or np.isposinf(row_max).any()
            ):
                labels = None
            if labels is not None:
                # Sparse-integer fast path: avoid materialising the (N, C)
                # float64 one-hot target matrix and its full-size temporaries,
                # while computing the same log-softmax probabilities in place.
                all_valid = bool(valid.all())
                safe_labels = labels if all_valid else np.where(valid, labels, 0)
                rows = np.arange(batch)
                if self.class_weights is not None:
                    weights = self.class_weights[safe_labels]
                    if not all_valid:
                        weights = np.where(valid, weights, 0.0)
                    denom = float(weights.sum())
                    if denom <= 0:
                        raise ValueError(
                            "CrossEntropy: no valid (non-ignored) samples in batch or weights sum to zero"
                        )
                    row_scale = weights / denom
                elif all_valid:
                    weights = None
                    denom = float(batch)
                    row_scale = 1.0 / denom
                else:
                    weights = valid.astype(np.float64)
                    denom = float(weights.sum())
                    if denom <= 0:
                        raise ValueError(
                            "CrossEntropy: no valid (non-ignored) samples in batch or weights sum to zero"
                        )
                    row_scale = weights / denom

                eps = self.label_smoothing
                row_scale_is_scalar = np.isscalar(row_scale)
                if not row_scale_is_scalar:
                    row_scale = np.asarray(row_scale)
                eps_over_classes = eps / num_classes if eps > 0.0 else 0.0
                if z.dtype == np.float64:
                    # float64 inputs: reuse the shifted buffer itself as the
                    # returned gradient so only one full-size allocation is
                    # needed for the whole fused pass sequence.
                    with np.errstate(over="ignore"):
                        probs = z - row_max
                    shifted_selected = probs[rows, safe_labels]
                    if eps > 0.0:
                        sum_shifted = np.sum(probs, axis=1, dtype=np.float64)
                    np.exp(probs, out=probs)
                    denom_exp = np.sum(probs, axis=1, keepdims=True)
                    log_denom = np.log(denom_exp).reshape(batch)
                    log_selected = (shifted_selected - log_denom).astype(np.float64)
                    if eps > 0.0:
                        sum_log_p = sum_shifted - num_classes * log_denom.astype(np.float64)
                        per_sample = (
                            -(1.0 - eps) * log_selected
                            - eps_over_classes * sum_log_p
                        )
                    else:
                        per_sample = -log_selected
                    row_scale_col = row_scale if row_scale_is_scalar else row_scale[:, None]
                    probs *= row_scale_col / denom_exp
                    if eps > 0.0:
                        probs -= eps_over_classes * row_scale_col
                        label_scale = (1.0 - eps) * row_scale
                    else:
                        label_scale = row_scale
                    probs[rows, safe_labels] -= label_scale
                    grad = probs
                else:
                    # float32/float16 inputs: process a few rows at a time so
                    # the temporary probability buffer stays resident in cache
                    # and no full-batch temporary is allocated.  Each row is
                    # independent and the arithmetic is identical.
                    grad = np.empty((batch, num_classes), dtype=np.float64)
                    per_sample = np.empty(batch, dtype=np.float64)
                    # Target roughly a 4 MiB working set for the temporary
                    # probabilities plus the destination gradient slice.
                    bytes_per_row = max(1, (z.dtype.itemsize + 8) * num_classes)
                    rows_per_chunk = max(1, min(batch, (4 * 1024 * 1024) // bytes_per_row))
                    for start in range(0, batch, rows_per_chunk):
                        stop = min(start + rows_per_chunk, batch)
                        chunk_len = stop - start
                        z_chunk = z[start:stop]
                        chunk_rows = np.arange(chunk_len)
                        chunk_labels = safe_labels[start:stop]
                        with np.errstate(over="ignore"):
                            probs = z_chunk - row_max[start:stop]
                        shifted_selected = probs[chunk_rows, chunk_labels]
                        if eps > 0.0:
                            sum_shifted = np.sum(probs, axis=1, dtype=np.float64)
                        np.exp(probs, out=probs)
                        denom_exp = np.sum(probs, axis=1, keepdims=True)
                        log_denom = np.log(denom_exp).reshape(chunk_len)
                        log_selected = (shifted_selected - log_denom).astype(np.float64)
                        if eps > 0.0:
                            sum_log_p = (
                                sum_shifted
                                - num_classes * log_denom.astype(np.float64)
                            )
                            per_sample[start:stop] = (
                                -(1.0 - eps) * log_selected
                                - eps_over_classes * sum_log_p
                            )
                        else:
                            per_sample[start:stop] = -log_selected
                        if row_scale_is_scalar:
                            chunk_scale = row_scale
                            chunk_scale_col = row_scale
                        else:
                            chunk_scale = row_scale[start:stop]
                            chunk_scale_col = chunk_scale[:, None]
                        inv = chunk_scale_col / denom_exp
                        grad_chunk = grad[start:stop]
                        np.multiply(probs, inv, out=grad_chunk, dtype=np.float64)
                        if eps > 0.0:
                            grad_chunk -= eps_over_classes * chunk_scale_col
                            label_scale = (1.0 - eps) * chunk_scale
                        else:
                            label_scale = chunk_scale
                        grad_chunk[chunk_rows, chunk_labels] -= label_scale

                if weights is None:
                    loss = float(np.sum(per_sample) / denom)
                else:
                    loss = float(np.sum(weights * per_sample) / denom)
                return loss, grad

        # Dense-target path: soft targets and edge-case (-inf/NaN/+inf) logits.
        targets, valid = self._targets(y, num_classes, batch)
        log_p = log_softmax(z, axis=1)
        probs = np.exp(log_p)
        per_sample = -np.sum(targets * log_p, axis=1)
        if valid is None:
            valid = np.ones(batch, dtype=bool)
        if self.class_weights is not None:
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
        backend, unsupported = _native_dispatch()
        if (
            backend is not None
            and z.dtype == np.float64
            and z.flags.c_contiguous
            and np.isfinite(z).all()
        ):
            try:
                return backend.binary_cross_entropy_loss(z, t)
            except unsupported:
                pass
        grad_dtype = np.result_type(z, np.float64)
        chunk = 65536
        if (
            z.flags.c_contiguous
            and t.flags.c_contiguous
            and z.size > chunk
        ):
            # Fuse stable log-sigmoid and sigmoid into one pass per cache-sized
            # chunk: both share exp(-|z|), and the chunk workspace avoids
            # full-size ``logaddexp`` and ``t*z`` temporaries.  Arithmetic is
            # identical to the reference formulas for every finite logit.
            grad = np.empty(z.shape, dtype=grad_dtype)
            gf = grad.reshape(-1)
            zf = z.reshape(-1)
            tf = t.reshape(-1)
            size = z.size
            total = 0.0
            for start in range(0, size, chunk):
                stop = min(start + chunk, size)
                zc = zf[start:stop]
                tc = tf[start:stop]
                ex = np.exp(-np.abs(zc))
                terms = np.maximum(zc, 0.0)
                terms += np.log1p(ex)
                terms -= tc * zc
                total += float(np.sum(terms, dtype=np.float64))
                sig = np.where(
                    zc >= 0.0,
                    1.0 / (1.0 + ex),
                    ex / (1.0 + ex),
                )
                gchunk = sig.astype(grad_dtype, copy=False)
                gchunk -= tc
                gchunk /= size
                gf[start:stop] = gchunk
            loss = total / size
            return loss, grad
        ex = np.exp(-np.abs(z))
        terms = np.maximum(z, 0.0)
        terms += np.log1p(ex)
        terms -= t * z
        loss = float(np.mean(terms))
        sig = np.where(z >= 0.0, 1.0 / (1.0 + ex), ex / (1.0 + ex))
        grad = sig.astype(grad_dtype, copy=False)
        grad -= t
        grad /= z.size
        return loss, grad

    def get_config(self):
        return {}


__all__ = ["CrossEntropy", "BinaryCrossEntropy"]

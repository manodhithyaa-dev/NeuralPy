"""Preprocessing transformers and train/validation/test splitting."""

from __future__ import annotations

import numpy as np

from ..utils.validation import check_positive_int
from .dataset import ArrayDataset


def _check_2d(X, name="X"):
    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} cannot be empty, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"{name} must be numeric, got dtype {arr.dtype}")
    return arr.astype(np.float64, copy=False)


class StandardScaler:
    """Standardize features to zero mean and unit variance."""

    def __init__(self, with_mean: bool = True, with_std: bool = True):
        self.with_mean = bool(with_mean)
        self.with_std = bool(with_std)
        self.mean_ = None
        self.scale_ = None

    def fit(self, X):
        X = _check_2d(X)
        self.n_features_in_ = X.shape[1]
        self.mean_ = X.mean(axis=0) if self.with_mean else np.zeros(X.shape[1])
        if self.with_std:
            std = X.std(axis=0)
            std[std == 0.0] = 1.0
            self.scale_ = std
        else:
            self.scale_ = np.ones(X.shape[1])
        return self

    def transform(self, X):
        if self.mean_ is None:
            raise RuntimeError("StandardScaler must be fitted before transform()")
        X = _check_2d(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}")
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X):
        if self.mean_ is None:
            raise RuntimeError("StandardScaler must be fitted before inverse_transform()")
        X = _check_2d(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}")
        return X * self.scale_ + self.mean_

    def state_dict(self):
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("StandardScaler must be fitted before state_dict()")
        return {"mean": self.mean_.copy(), "scale": self.scale_.copy()}

    def load_state_dict(self, state):
        if not isinstance(state, dict):
            raise TypeError(f"state must be a dict, got {type(state).__name__}")
        if "mean" not in state or "scale" not in state:
            raise ValueError("StandardScaler state must contain 'mean' and 'scale'")
        try:
            mean = np.asarray(state["mean"], dtype=np.float64)
            scale = np.asarray(state["scale"], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise TypeError("StandardScaler state values must be numeric arrays") from exc
        if mean.ndim != 1 or scale.ndim != 1:
            raise ValueError("StandardScaler state 'mean' and 'scale' must be 1-D arrays")
        if mean.size == 0:
            raise ValueError("StandardScaler state arrays cannot be empty")
        if mean.shape != scale.shape:
            raise ValueError(
                f"StandardScaler state shape mismatch: mean has shape {mean.shape}, scale has shape {scale.shape}"
            )
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(scale)):
            raise ValueError("StandardScaler state values must be finite")
        if np.any(scale == 0.0):
            raise ValueError("StandardScaler state 'scale' cannot contain zeros")
        # Assign only after full validation.
        self.mean_ = mean.copy()
        self.scale_ = scale.copy()
        self.n_features_in_ = int(mean.size)
        return self


class MinMaxScaler:
    """Scale each feature to ``feature_range`` (default ``[0, 1]``)."""

    def __init__(self, feature_range=(0.0, 1.0)):
        if isinstance(feature_range, (str, bytes, bool, np.bool_)):
            raise TypeError("feature_range must be a pair of real numbers")
        try:
            if len(feature_range) != 2:
                raise ValueError(f"feature_range must contain exactly two values, got {feature_range!r}")
            raw_lo, raw_hi = feature_range[0], feature_range[1]
        except (TypeError, KeyError) as exc:
            raise TypeError("feature_range must be a pair of real numbers") from exc
        bounds = []
        for raw in (raw_lo, raw_hi):
            if isinstance(raw, (bool, np.bool_, str, bytes)):
                raise TypeError("feature_range values must be real numbers")
            try:
                value = float(raw)
            except (TypeError, ValueError) as exc:
                raise TypeError("feature_range values must be real numbers") from exc
            if not np.isfinite(value):
                raise ValueError(f"feature_range values must be finite, got {feature_range!r}")
            bounds.append(value)
        lo, hi = bounds
        if lo >= hi:
            raise ValueError(f"feature_range must satisfy low < high, got {feature_range}")
        self.feature_range = (lo, hi)
        self.data_min_ = None
        self.data_max_ = None
        self.scale_ = None

    def fit(self, X):
        X = _check_2d(X)
        lo, hi = self.feature_range
        self.data_min_ = X.min(axis=0)
        self.data_max_ = X.max(axis=0)
        data_range = self.data_max_ - self.data_min_
        data_range[data_range == 0.0] = 1.0
        self.scale_ = (hi - lo) / data_range
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        if self.data_min_ is None:
            raise RuntimeError("MinMaxScaler must be fitted before transform()")
        X = _check_2d(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}")
        return (X - self.data_min_) * self.scale_ + self.feature_range[0]

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X):
        if self.data_min_ is None:
            raise RuntimeError("MinMaxScaler must be fitted before inverse_transform()")
        X = _check_2d(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}")
        return (X - self.feature_range[0]) / self.scale_ + self.data_min_


class LabelEncoder:
    """Encode string/integer labels as integer class indices (sorted order)."""

    def __init__(self):
        self.classes_ = None
        self._mapping = None

    def fit(self, y):
        y_arr = np.asarray(y).reshape(-1)
        if y_arr.size == 0:
            raise ValueError("LabelEncoder received empty labels")
        self.classes_ = np.unique(y_arr)
        self._mapping = {v: i for i, v in enumerate(self.classes_.tolist())}
        return self

    def transform(self, y):
        if self._mapping is None:
            raise RuntimeError("LabelEncoder must be fitted before transform()")
        y_arr = np.asarray(y).reshape(-1)
        out = np.empty(y_arr.shape[0], dtype=np.int64)
        for i, v in enumerate(y_arr.tolist()):
            if v not in self._mapping:
                raise ValueError(f"Unknown label {v!r}; known classes: {self.classes_.tolist()}")
            out[i] = self._mapping[v]
        return out

    def fit_transform(self, y):
        return self.fit(y).transform(y)

    def inverse_transform(self, codes):
        if self._mapping is None:
            raise RuntimeError("LabelEncoder must be fitted before inverse_transform()")
        codes = np.asarray(codes).reshape(-1)
        if codes.size and not np.issubdtype(codes.dtype, np.integer):
            raise TypeError("Label codes must be integers")
        if codes.size and (codes.min() < 0 or codes.max() >= len(self.classes_)):
            raise ValueError("Label codes out of range")
        return self.classes_[codes.astype(np.int64, copy=False)]


class OneHotEncoder:
    """One-hot encode integer class labels."""

    def __init__(self, num_classes: int | None = None):
        if num_classes is not None and (
            isinstance(num_classes, (bool, np.bool_))
            or not isinstance(num_classes, (int, np.integer))
            or num_classes <= 0
        ):
            raise ValueError("num_classes must be a positive integer or None")
        self.num_classes = None if num_classes is None else int(num_classes)
        self.n_classes_ = None

    def fit(self, y):
        y_arr = np.asarray(y).reshape(-1)
        if y_arr.size == 0:
            raise ValueError("OneHotEncoder received empty labels")
        if not np.issubdtype(y_arr.dtype, np.integer):
            raise TypeError("OneHotEncoder expects integer labels (use LabelEncoder first)")
        if y_arr.min() < 0:
            raise ValueError("labels must be non-negative")
        n = int(y_arr.max()) + 1
        if self.num_classes is not None:
            if n > self.num_classes:
                raise ValueError(f"label {n - 1} out of range for num_classes={self.num_classes}")
            n = self.num_classes
        elif self.n_classes_ is not None:
            n = max(n, self.n_classes_)
        self.n_classes_ = n
        return self

    def transform(self, y):
        if self.n_classes_ is None:
            raise RuntimeError("OneHotEncoder must be fitted before transform()")
        y_arr = np.asarray(y).reshape(-1)
        if not np.issubdtype(y_arr.dtype, np.integer):
            raise TypeError("OneHotEncoder expects integer labels (use LabelEncoder first)")
        if y_arr.size and (y_arr.min() < 0 or y_arr.max() >= self.n_classes_):
            raise ValueError(f"labels out of range for {self.n_classes_} classes")
        out = np.zeros((y_arr.shape[0], self.n_classes_), dtype=np.float64)
        out[np.arange(y_arr.shape[0]), y_arr.astype(np.int64)] = 1.0
        return out

    def fit_transform(self, y):
        return self.fit(y).transform(y)

    def inverse_transform(self, onehot):
        if self.n_classes_ is None:
            raise RuntimeError("OneHotEncoder must be fitted before inverse_transform()")
        arr = np.asarray(onehot)
        if arr.ndim != 2 or arr.shape[1] != self.n_classes_:
            raise ValueError(f"Expected shape (n, {self.n_classes_}), got {arr.shape}")
        return np.argmax(arr, axis=1)


class Normalizer:
    """Row-wise normalization (``"l2"``, ``"l1"`` or ``"max"``)."""

    def __init__(self, norm: str = "l2"):
        if norm not in ("l1", "l2", "max"):
            raise ValueError(f"norm must be 'l1', 'l2' or 'max', got {norm!r}")
        self.norm = norm

    def fit(self, X):
        _check_2d(X)
        return self

    def transform(self, X):
        X = _check_2d(X)
        if self.norm == "l1":
            denom = np.sum(np.abs(X), axis=1, keepdims=True)
        elif self.norm == "l2":
            denom = np.sqrt(np.sum(X * X, axis=1, keepdims=True))
        else:
            denom = np.max(np.abs(X), axis=1, keepdims=True)
        denom[denom == 0.0] = 1.0
        return X / denom

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def compute_class_weights(y, num_classes: int | None = None, normalize: bool = True) -> np.ndarray:
    """Balanced class weights ``n_samples / (n_classes * class_count)``.

    Suitable for ``CrossEntropy(class_weights=...)``.  If ``normalize`` is true
    the weights are rescaled to have mean 1.
    """
    y = np.asarray(y).reshape(-1)
    if y.size == 0:
        raise ValueError("y is empty")
    if not np.issubdtype(y.dtype, np.integer):
        raise TypeError("compute_class_weights expects integer labels")
    if y.min() < 0:
        raise ValueError("labels must be non-negative")
    n_classes = int(y.max()) + 1 if num_classes is None else check_positive_int(num_classes, "num_classes")
    if y.max() >= n_classes:
        raise ValueError(f"labels exceed num_classes={n_classes}")
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(
            f"cannot compute balanced class weights: classes {np.flatnonzero(counts == 0).tolist()} have no samples"
        )
    weights = counts.sum() / (n_classes * counts)
    if normalize:
        weights = weights / weights.mean()
    return weights


# ----------------------------------------------------------------------- split
def _allocate_quota(counts: np.ndarray, total: int) -> np.ndarray:
    """Allocate ``total`` items across classes proportionally (largest remainder method)."""
    n = counts.sum()
    if total <= 0:
        return np.zeros_like(counts, dtype=np.int64)
    # Exact integer arithmetic for the largest-remainder method: the fractional
    # part of ``counts[i] * total / n`` is ``remainders[i] / n``.  Comparing the
    # integer remainders avoids floating-point ties being broken incorrectly.
    numerator = counts * total
    base = np.minimum(numerator // n, counts).astype(np.int64)
    remainders = numerator % n
    remainder = int(total - base.sum())
    if remainder > 0:
        order = np.argsort(-remainders, kind="stable")
        for idx in order:
            if remainder == 0:
                break
            if base[idx] < counts[idx]:
                base[idx] += 1
                remainder -= 1
    return base


def _resolve_size(size, n: int, name: str, remaining: int) -> int:
    if size is None:
        return 0
    if isinstance(size, (bool, np.bool_)):
        raise TypeError(f"{name} must be a float in (0, 1) or a positive integer")
    if isinstance(size, (float, np.floating)):
        if not 0.0 < float(size) < 1.0:
            raise ValueError(f"{name} as a float must be in (0, 1), got {size}")
        k = int(np.floor(n * float(size)))
        return max(1, k)
    if isinstance(size, (int, np.integer)):
        k = int(size)
        if k <= 0 or k >= remaining:
            raise ValueError(f"{name}={k} leaves no samples for the other splits (n={n})")
        return k
    raise TypeError(f"{name} must be a float or int, got {type(size).__name__}")


def train_test_split(
    *arrays,
    test_size=0.2,
    val_size=None,
    shuffle: bool = True,
    stratify=None,
    seed=None,
):
    """Split arrays into train / (validation) / test subsets.

    Returns a list in the order ``[train, (val,) test]`` per array: with one
    array ``[X_train, X_test]``; with ``val_size`` ``[X_train, X_val, X_test]``;
    with two arrays ``[X_train, X_test, y_train, y_test]`` (and analogously
    with validation).

    ``test_size`` and ``val_size`` may be fractions in ``(0, 1)`` or absolute
    counts.  ``stratify`` accepts class labels to preserve class proportions.
    """
    if not arrays:
        raise ValueError("train_test_split requires at least one array")
    arrs = [np.asarray(a) for a in arrays]
    for i, a in enumerate(arrs):
        if a.ndim == 0:
            raise ValueError(f"all arrays must have at least one dimension; array {i} is 0-D")
    n = arrs[0].shape[0]
    if n == 0:
        raise ValueError("cannot split empty arrays")
    for i, a in enumerate(arrs):
        if a.shape[0] != n:
            raise ValueError(f"all arrays must have the same length; array 0 has {n}, array {i} has {a.shape[0]}")
    n_test = _resolve_size(test_size, n, "test_size", n)
    n_val = _resolve_size(val_size, n, "val_size", n - n_test)
    if n_test + n_val >= n:
        raise ValueError(f"test_size + val_size ({n_test + n_val}) must be smaller than n ({n})")
    rng = np.random.default_rng(seed)

    if stratify is not None:
        y = np.asarray(stratify).reshape(-1)
        if y.shape[0] != n:
            raise ValueError("stratify must have the same length as the arrays")
        classes, counts = np.unique(y, return_counts=True)
        q_test = _allocate_quota(counts, n_test)
        # Validation quotas must be drawn from the samples left after the
        # test split; allocating both independently from ``counts`` can
        # over-assign the same small class and lose validation samples.
        q_val = _allocate_quota(counts - q_test, n_val)
        tr_idx, va_idx, te_idx = [], [], []
        for c, ct, cv in zip(classes, q_test, q_val):
            idx = np.flatnonzero(y == c)
            if shuffle:
                idx = rng.permutation(idx)
            te_idx.append(idx[:ct])
            va_idx.append(idx[ct : ct + cv])
            tr_idx.append(idx[ct + cv :])
        train_idx = np.concatenate(tr_idx) if tr_idx else np.array([], dtype=np.int64)
        val_idx = np.concatenate(va_idx) if va_idx else np.array([], dtype=np.int64)
        test_idx = np.concatenate(te_idx) if te_idx else np.array([], dtype=np.int64)
        if shuffle:
            train_idx = rng.permutation(train_idx)
            val_idx = rng.permutation(val_idx)
            test_idx = rng.permutation(test_idx)
    else:
        order = rng.permutation(n) if shuffle else np.arange(n)
        test_idx = order[:n_test]
        val_idx = order[n_test : n_test + n_val]
        train_idx = order[n_test + n_val :]

    splits_idx = [train_idx] + ([val_idx] if n_val > 0 else []) + [test_idx]
    out = []
    for a in arrs:
        for idx in splits_idx:
            out.append(a[idx])
    return out


__all__ = [
    "StandardScaler",
    "MinMaxScaler",
    "LabelEncoder",
    "OneHotEncoder",
    "Normalizer",
    "compute_class_weights",
    "train_test_split",
    "ArrayDataset",
]

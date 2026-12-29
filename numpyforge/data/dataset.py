"""Dataset abstractions: arrays, CSV files, subsets and splitting."""

from __future__ import annotations

import csv

import numpy as np


class Dataset:
    """Minimal map-style dataset interface."""

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, index):
        raise NotImplementedError

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


class ArrayDataset(Dataset):
    """Dataset backed by in-memory NumPy arrays."""

    def __init__(self, X, y=None):
        X = np.asarray(X)
        if X.ndim == 0:
            raise ValueError("X must have at least one dimension")
        self.X = X
        if y is not None:
            y = np.asarray(y)
            if y.ndim == 0:
                raise ValueError("y must have at least one dimension")
            if y.shape[0] != X.shape[0]:
                raise ValueError(f"X and y must have the same number of samples, got {X.shape[0]} and {y.shape[0]}")
        self.y = y

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, index):
        if isinstance(index, (int, np.integer)):
            idx = int(index)
            if idx < 0:
                idx += len(self)
            if not 0 <= idx < len(self):
                raise IndexError("ArrayDataset index out of range")
            return self.X[idx] if self.y is None else (self.X[idx], self.y[idx])
        idx = np.asarray(index)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        if self.y is None:
            return self.X[idx]
        return self.X[idx], self.y[idx]

    def split(self, test_size=0.2, val_size=None, shuffle=True, stratify=None, seed=None):
        """Convenience wrapper around :func:`numpyforge.data.preprocessing.train_test_split`."""
        from .preprocessing import train_test_split

        if self.y is None:
            if stratify is True:
                raise ValueError("stratify=True requires labels (this ArrayDataset has no y)")
            strat = None if stratify is None or stratify is False else stratify
            splits = train_test_split(
                self.X,
                test_size=test_size,
                val_size=val_size,
                shuffle=shuffle,
                stratify=strat,
                seed=seed,
            )
            return [ArrayDataset(s) for s in splits]
        strat = self.y if stratify is True else stratify
        parts = train_test_split(
            self.X, self.y, test_size=test_size, val_size=val_size, shuffle=shuffle, stratify=strat, seed=seed
        )
        k = 2 if val_size is None else 3
        xs, ys = parts[:k], parts[k:]
        return [ArrayDataset(x, y) for x, y in zip(xs, ys)]


class Subset(Dataset):
    """A view of ``dataset`` restricted to ``indices``."""

    def __init__(self, dataset: Dataset, indices):
        if not hasattr(dataset, "__len__") or not hasattr(dataset, "__getitem__"):
            raise TypeError("dataset must support __len__ and __getitem__")
        idx = np.asarray(indices)
        if idx.ndim != 1:
            raise ValueError("indices must be 1-D")
        if idx.dtype == bool:
            # A boolean mask selects the ``True`` positions.
            idx = np.flatnonzero(idx)
        elif not np.issubdtype(idx.dtype, np.integer):
            if idx.size == 0:
                idx = idx.astype(np.int64)
            else:
                raise TypeError(
                    f"indices must be an integer array, got dtype {idx.dtype}"
                )
        if idx.size and (idx.min() < 0 or idx.max() >= len(dataset)):
            raise IndexError("Subset indices out of range")
        self.dataset = dataset
        self.indices = idx.astype(np.int64)

    def __len__(self):
        return int(self.indices.size)

    def __getitem__(self, index):
        if isinstance(index, (int, np.integer)):
            return self.dataset[int(self.indices[int(index)])]
        return [self.dataset[int(self.indices[i])] for i in np.asarray(index).reshape(-1)]


def load_csv(
    path,
    target_column=-1,
    feature_columns=None,
    delimiter: str = ",",
    has_header: bool = True,
    categorical_target: bool | None = None,
    dtype=np.float64,
):
    """Load a CSV file into ``(X, y, feature_names, target_classes)``.

    Parameters
    ----------
    path : str or PathLike
    target_column : int or str
        Column used as the target (negative indices allowed, or header name).
    feature_columns : list of int/str, optional
        Columns to use as features (default: every column except the target).
    has_header : bool
        Whether the first row contains column names.
    categorical_target : bool, optional
        ``None`` (default) auto-detects: non-numeric targets become integer
        class labels (sorted alphabetically), numeric targets stay floats.
        ``True`` always label-encodes as integers; ``False`` requires numeric.

    Returns
    -------
    X : ndarray (n, d) float64
    y : ndarray (n,) int64 (categorical) or float64 (numeric)
    feature_names : list of str
    target_classes : list or None
        Class names when the target is categorical.
    """
    with open(path, "r", newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter=delimiter)
        rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        raise ValueError(f"CSV file '{path}' is empty")
    if has_header:
        header = [c.strip() for c in rows[0]]
        data_rows = rows[1:]
    else:
        width = len(rows[0])
        header = [str(i) for i in range(width)]
        data_rows = rows
    if not data_rows:
        raise ValueError(f"CSV file '{path}' has a header but no data rows")
    width = len(header)
    for i, row in enumerate(data_rows):
        if len(row) != width:
            raise ValueError(f"CSV row {i + 2 if has_header else i + 1} has {len(row)} columns, expected {width}")

    def resolve(col, what):
        if isinstance(col, str):
            if col not in header:
                raise ValueError(f"{what} '{col}' not found in columns {header}")
            return header.index(col)
        if isinstance(col, (int, np.integer)):
            c = int(col)
            if c < 0:
                c += width
            if not 0 <= c < width:
                raise IndexError(f"{what} index {col} out of range for {width} columns")
            return c
        raise TypeError(f"{what} must be an int or column name, got {type(col).__name__}")

    t_idx = resolve(target_column, "target_column")
    if feature_columns is None:
        f_idx = [i for i in range(width) if i != t_idx]
    else:
        f_idx = [resolve(c, "feature_columns entry") for c in feature_columns]
        if t_idx in f_idx:
            raise ValueError("target_column must not also be a feature column")
    if not f_idx:
        raise ValueError("at least one feature column is required")

    raw_targets = [row[t_idx].strip() for row in data_rows]
    try:
        X = np.array([[float(row[i]) for i in f_idx] for row in data_rows], dtype=dtype)
    except ValueError as exc:
        raise ValueError(f"Non-numeric feature value in CSV '{path}': {exc}") from exc

    numeric_target = None
    if categorical_target is not True:
        try:
            numeric_target = np.array([float(v) for v in raw_targets], dtype=np.float64)
        except ValueError:
            if categorical_target is False:
                raise ValueError(f"Target column in '{path}' contains non-numeric values")

    if categorical_target is True or numeric_target is None:
        classes = sorted(set(raw_targets))
        mapping = {name: i for i, name in enumerate(classes)}
        y = np.array([mapping[v] for v in raw_targets], dtype=np.int64)
        target_classes = classes
    else:
        y = numeric_target
        target_classes = None
    feature_names = [header[i] for i in f_idx]
    return X, y, feature_names, target_classes


class CSVDataset(ArrayDataset):
    """Dataset loaded from a CSV file (see :func:`load_csv`)."""

    def __init__(self, path, target_column=-1, feature_columns=None, delimiter: str = ",", has_header: bool = True, categorical_target: bool | None = None):
        X, y, feature_names, target_classes = load_csv(
            path,
            target_column=target_column,
            feature_columns=feature_columns,
            delimiter=delimiter,
            has_header=has_header,
            categorical_target=categorical_target,
        )
        super().__init__(X, y)
        self.feature_names = feature_names
        self.target_classes = target_classes
        self.path = str(path)


__all__ = ["Dataset", "ArrayDataset", "Subset", "CSVDataset", "load_csv"]

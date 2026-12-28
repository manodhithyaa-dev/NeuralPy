"""Basic image/batch augmentation helpers (channels-last images)."""

from __future__ import annotations

import numpy as np

from ..core.operations import one_hot
from ..utils.random import get_global_rng


def _rng(rng):
    return get_global_rng() if rng is None else rng


def _validate_images(images) -> np.ndarray:
    arr = np.asarray(images)
    if arr.ndim != 4:
        raise ValueError(f"images must be 4-D (N, H, W, C), got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)
    return arr


def random_horizontal_flip(images, labels=None, p: float = 0.5, rng=None):
    """Flip each image left-right independently with probability ``p``."""
    arr = _validate_images(images)
    if not 0.0 <= float(p) <= 1.0:
        raise ValueError(f"p must be in [0, 1], got {p}")
    rng = _rng(rng)
    out = arr.copy()
    flips = rng.random(arr.shape[0]) < float(p)
    out[flips] = out[flips][:, :, ::-1, :]
    return (out, labels) if labels is not None else out


def _shift_image(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    h, w = img.shape[:2]
    out = np.zeros_like(img)
    src_y0, src_y1 = max(0, -dy), min(h, h - dy)
    src_x0, src_x1 = max(0, -dx), min(w, w - dx)
    dst_y0, dst_y1 = max(0, dy), min(h, h + dy)
    dst_x0, dst_x1 = max(0, dx), min(w, w + dx)
    if src_y1 > src_y0 and src_x1 > src_x0:
        out[dst_y0:dst_y1, dst_x0:dst_x1] = img[src_y0:src_y1, src_x0:src_x1]
    return out


def random_translate(images, labels=None, max_shift: int = 2, rng=None):
    """Translate each image by a random integer offset in ``[-max_shift, max_shift]`` (zero fill)."""
    arr = _validate_images(images)
    if isinstance(max_shift, bool) or not isinstance(max_shift, (int, np.integer)) or max_shift < 0:
        raise ValueError(f"max_shift must be a non-negative integer, got {max_shift!r}")
    max_shift = int(max_shift)
    rng = _rng(rng)
    out = np.empty_like(arr)
    for i in range(arr.shape[0]):
        dy = int(rng.integers(-max_shift, max_shift + 1))
        dx = int(rng.integers(-max_shift, max_shift + 1))
        out[i] = _shift_image(arr[i], dy, dx) if (dy or dx) else arr[i]
    return (out, labels) if labels is not None else out


def gaussian_noise(images, labels=None, std: float = 0.01, rng=None):
    """Add zero-mean Gaussian noise with standard deviation ``std``."""
    arr = _validate_images(images)
    std = float(std)
    if std < 0:
        raise ValueError(f"std must be non-negative, got {std}")
    out = arr + _rng(rng).normal(0.0, std, size=arr.shape)
    return (out, labels) if labels is not None else out


def mixup(x, y, alpha: float = 0.2, num_classes: int | None = None, rng=None):
    """Mixup augmentation (Zhang et al., 2018).

    Returns ``(mixed_x, mixed_y)`` where ``mixed_y`` contains soft targets.
    Integer labels ``y`` are converted to one-hot vectors (``num_classes``
    inferred from ``y.max() + 1`` when not given); already-2-D targets are used
    as-is.  With ``alpha <= 0`` the inputs are returned unchanged (y as float).
    """
    X = np.asarray(x, dtype=np.float64)
    if X.ndim < 1:
        raise ValueError("x must have at least one dimension")
    y_arr = np.asarray(y)
    if y_arr.shape[0] != X.shape[0]:
        raise ValueError("x and y must have the same number of samples")
    if y_arr.ndim == 1:
        if not np.issubdtype(y_arr.dtype, np.integer):
            raise TypeError("mixup expects integer labels or 2-D soft targets")
        n_classes = int(y_arr.max()) + 1 if num_classes is None else int(num_classes)
        if y_arr.min() < 0 or y_arr.max() >= n_classes:
            raise ValueError("labels out of range for mixup")
        Y = one_hot(y_arr, n_classes)
    elif y_arr.ndim == 2:
        Y = y_arr.astype(np.float64)
    else:
        raise ValueError(f"y must be 1-D labels or 2-D soft targets, got shape {y_arr.shape}")
    alpha = float(alpha)
    if alpha <= 0:
        return X.copy(), Y
    rng = _rng(rng)
    lam = float(rng.beta(alpha, alpha))
    perm = rng.permutation(X.shape[0])
    return lam * X + (1.0 - lam) * X[perm], lam * Y + (1.0 - lam) * Y[perm]


def augment_batch(images, labels=None, horizontal_flip: float = 0.0, max_shift: int = 0, noise_std: float = 0.0, rng=None):
    """Apply horizontal flip, random translation and Gaussian noise in sequence."""
    rng = _rng(rng)
    out = images
    if horizontal_flip > 0:
        out = random_horizontal_flip(out, p=horizontal_flip, rng=rng)
    if max_shift > 0:
        out = random_translate(out, max_shift=max_shift, rng=rng)
    if noise_std > 0:
        out = gaussian_noise(out, std=noise_std, rng=rng)
    return (out, labels) if labels is not None else out


__all__ = [
    "random_horizontal_flip",
    "random_translate",
    "gaussian_noise",
    "mixup",
    "augment_batch",
]

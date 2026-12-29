"""Small input-validation helpers used across the framework."""

from __future__ import annotations

import numpy as np


def check_positive_int(value, name: str, allow_zero: bool = False) -> int:
    """Validate that ``value`` is an integer (not bool) and positive."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    value = int(value)
    if allow_zero:
        if value < 0:
            raise ValueError(f"{name} must be non-negative, got {value}")
    elif value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def check_int(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    return int(value)


def check_finite_number(value, name: str) -> float:
    """Validate a real (non-bool, non-string) scalar and return it as a finite float."""
    if isinstance(value, (bool, np.bool_, str, bytes, complex, np.complexfloating)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def check_nonnegative_finite(value, name: str) -> float:
    """Validate a finite real scalar >= 0."""
    number = check_finite_number(value, name)
    if number < 0.0:
        raise ValueError(f"{name} must be a non-negative finite number, got {value!r}")
    return number


def check_positive_finite(value, name: str) -> float:
    """Validate a strictly positive finite real scalar."""
    number = check_nonnegative_finite(value, name)
    if number <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return number


def check_probability(value, name: str, allow_one: bool = True) -> float:
    """Validate a probability-like scalar in [0, 1]."""
    if (
        isinstance(value, (bool, np.bool_, str, bytes))
        or not np.isscalar(value)
    ):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    upper_ok = value <= 1.0 if allow_one else value < 1.0
    if value < 0.0 or not upper_ok:
        bound = "1.0" if allow_one else "1.0 (exclusive)"
        raise ValueError(f"{name} must be in [0, {bound}], got {value}")
    return value


def check_array(x, name: str = "input", ndim: int | None = None, dtype=float) -> np.ndarray:
    """Convert ``x`` to an ndarray (casting to ``dtype`` when given) and validate rank.

    With ``dtype=None`` the array's numeric dtype is preserved and object
    arrays are rejected.
    """
    if dtype is not None:
        target = np.dtype(dtype)
        try:
            arr = np.asarray(x, dtype=target)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"{name} could not be converted to a numeric array of dtype {target}: {exc}"
            ) from exc
        x = arr
    else:
        arr = np.asarray(x)
        if arr.dtype == object:
            raise TypeError(f"{name} must be a numeric array, got object dtype")
        x = arr
    if x.ndim == 0:
        raise ValueError(f"{name} must have at least one dimension")
    if ndim is not None and x.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional, got shape {x.shape}")
    return x


def check_same_shape(a: np.ndarray, b: np.ndarray, name_a: str = "a", name_b: str = "b") -> None:
    if a.shape != b.shape:
        raise ValueError(f"{name_a} and {name_b} must have the same shape, got {a.shape} and {b.shape}")


def check_finite(x: np.ndarray, name: str = "array") -> None:
    if not np.all(np.isfinite(x)):
        raise FloatingPointError(f"{name} contains NaN or infinite values")


__all__ = [
    "check_positive_int",
    "check_int",
    "check_finite_number",
    "check_nonnegative_finite",
    "check_positive_finite",
    "check_probability",
    "check_array",
    "check_same_shape",
    "check_finite",
]

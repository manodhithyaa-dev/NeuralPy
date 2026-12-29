"""2-D pooling layers for channels-last (NHWC) inputs."""

from __future__ import annotations

import numpy as np

from ..core.layer import Layer
from ..utils.validation import check_positive_int


def _pair(value, name: str, allow_zero: bool = False) -> tuple[int, int]:
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        v = int(value)
        if allow_zero and v < 0:
            raise ValueError(f"{name} must be non-negative, got {v}")
        if not allow_zero:
            check_positive_int(v, name)
        return v, v
    if isinstance(value, (tuple, list)) and len(value) == 2:
        for entry in value:
            if isinstance(entry, (bool, np.bool_)) or not isinstance(entry, (int, np.integer)):
                raise TypeError(f"{name} entries must be integers, got {value!r}")
        a, b = int(value[0]), int(value[1])
        if (allow_zero and (a < 0 or b < 0)) or (not allow_zero and (a <= 0 or b <= 0)):
            raise ValueError(f"{name} has invalid value {value!r}")
        return a, b
    raise TypeError(f"{name} must be an int or a pair of ints, got {value!r}")


class _Pool2D(Layer):
    mode = "max"

    def __init__(self, pool_size=2, stride=None, padding=0):
        super().__init__()
        self.pool_size = _pair(pool_size, "pool_size")
        self.stride = self.pool_size if stride is None else _pair(stride, "stride")
        self.padding = _pair(padding, "padding", allow_zero=True)
        self._cache = None

    def _output_dims(self, h, w):
        kh, kw = self.pool_size
        sh, sw = self.stride
        ph, pw = self.padding
        oh = (h + 2 * ph - kh) // sh + 1
        ow = (w + 2 * pw - kw) // sw + 1
        if oh <= 0 or ow <= 0:
            raise ValueError(
                f"pool kernel {self.pool_size} does not fit input spatial shape {(h, w)} "
                f"with padding={self.padding}, stride={self.stride}"
            )
        return oh, ow

    def _validate(self, x):
        arr = np.asarray(x)
        if arr.ndim != 4:
            raise ValueError(f"{type(self).__name__} expects a 4-D NHWC input, got shape {arr.shape}")
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        return arr

    def extra_repr(self):
        return f"pool_size={self.pool_size}, stride={self.stride}, padding={self.padding}"


class MaxPool2D(_Pool2D):
    """Max pooling over ``(kh, kw)`` windows; ties send the gradient to the first max."""

    mode = "max"

    def forward(self, x, training=None):
        arr = self._validate(x)
        n, h, w, c = arr.shape
        kh, kw = self.pool_size
        sh, sw = self.stride
        ph, pw = self.padding
        oh, ow = self._output_dims(h, w)
        if ph or pw:
            xp = np.pad(arr, ((0, 0), (ph, ph), (pw, pw), (0, 0)), constant_values=-np.inf)
        else:
            xp = arr
        out = np.full((n, oh, ow, c), -np.inf, dtype=arr.dtype)
        argmax = np.zeros((n, oh, ow, c), dtype=np.int32)
        for i in range(kh):
            for j in range(kw):
                window = xp[:, i : i + oh * sh : sh, j : j + ow * sw : sw, :]
                mask = window > out
                out[mask] = window[mask]
                argmax[mask] = i * kw + j
        self._cache = (arr.shape, argmax)
        return out

    def backward(self, grad):
        if self._cache is None:
            raise RuntimeError("MaxPool2D.backward called before forward")
        shape, argmax = self._cache
        n, h, w, c = shape
        kh, kw = self.pool_size
        sh, sw = self.stride
        ph, pw = self.padding
        oh, ow = argmax.shape[1], argmax.shape[2]
        grad = np.asarray(grad)
        if grad.shape != argmax.shape:
            raise ValueError(f"MaxPool2D gradient shape mismatch: expected {argmax.shape}, got {grad.shape}")
        dxp = np.zeros((n, h + 2 * ph, w + 2 * pw, c), dtype=np.result_type(grad, np.float64))
        for i in range(kh):
            for j in range(kw):
                mask = argmax == (i * kw + j)
                if np.any(mask):
                    dxp[:, i : i + oh * sh : sh, j : j + ow * sw : sw, :] += grad * mask
        self._cache = None
        if ph or pw:
            return dxp[:, ph : ph + h, pw : pw + w, :]
        return dxp

    def get_config(self):
        return {
            "pool_size": list(self.pool_size),
            "stride": list(self.stride),
            "padding": list(self.padding),
        }


class AvgPool2D(_Pool2D):
    """Average pooling. Padded positions are excluded from the average."""

    mode = "avg"

    def forward(self, x, training=None):
        arr = self._validate(x)
        n, h, w, c = arr.shape
        kh, kw = self.pool_size
        sh, sw = self.stride
        ph, pw = self.padding
        oh, ow = self._output_dims(h, w)
        if ph or pw:
            xp = np.pad(arr, ((0, 0), (ph, ph), (pw, pw), (0, 0)), mode="constant")
            ones = np.pad(np.ones((1, h, w, 1), dtype=arr.dtype), ((0, 0), (ph, ph), (pw, pw), (0, 0)))
        else:
            xp = arr
            ones = None
        total = np.zeros((n, oh, ow, c), dtype=np.float64)
        if ones is not None:
            count = np.zeros((1, oh, ow, 1), dtype=np.float64)
        else:
            count = None
        for i in range(kh):
            for j in range(kw):
                total += xp[:, i : i + oh * sh : sh, j : j + ow * sw : sw, :]
                if count is not None:
                    count += ones[:, i : i + oh * sh : sh, j : j + ow * sw : sw, :]
        if count is None:
            count = kh * kw
        out_shape = (n, oh, ow, c)
        out = (total / count).astype(arr.dtype, copy=False)
        self._cache = (arr.shape, out_shape, count, arr.dtype)
        return out

    def backward(self, grad):
        if self._cache is None:
            raise RuntimeError("AvgPool2D.backward called before forward")
        shape, out_shape, count, dtype = self._cache
        n, h, w, c = shape
        kh, kw = self.pool_size
        sh, sw = self.stride
        ph, pw = self.padding
        grad = np.asarray(grad)
        if grad.shape != out_shape:
            raise ValueError(
                f"AvgPool2D gradient shape mismatch: expected {out_shape}, got {grad.shape}"
            )
        oh, ow = out_shape[1], out_shape[2]
        scaled = grad / count
        dxp = np.zeros((n, h + 2 * ph, w + 2 * pw, c), dtype=np.result_type(grad, np.float64))
        for i in range(kh):
            for j in range(kw):
                dxp[:, i : i + oh * sh : sh, j : j + ow * sw : sw, :] += scaled
        self._cache = None
        if ph or pw:
            return dxp[:, ph : ph + h, pw : pw + w, :].astype(dtype, copy=False)
        return dxp.astype(dtype, copy=False)

    def get_config(self):
        return {
            "pool_size": list(self.pool_size),
            "stride": list(self.stride),
            "padding": list(self.padding),
        }


class GlobalAveragePooling2D(Layer):
    """Average over spatial axes: ``(N, H, W, C) -> (N, C)``."""

    def __init__(self):
        super().__init__()
        self._shape = None

    def forward(self, x, training=None):
        arr = np.asarray(x)
        if arr.ndim != 4:
            raise ValueError(f"GlobalAveragePooling2D expects a 4-D NHWC input, got shape {arr.shape}")
        if arr.shape[1] == 0 or arr.shape[2] == 0:
            raise ValueError(
                f"GlobalAveragePooling2D requires positive spatial dimensions, got shape {arr.shape}"
            )
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        self._shape = arr.shape
        return arr.mean(axis=(1, 2))

    def backward(self, grad):
        if self._shape is None:
            raise RuntimeError("GlobalAveragePooling2D.backward called before forward")
        shape = self._shape
        _, h, w, c = shape
        grad = np.asarray(grad)
        expected = (shape[0], c)
        if grad.shape != expected:
            raise ValueError(
                f"GlobalAveragePooling2D gradient shape mismatch: expected {expected}, got {grad.shape}"
            )
        return np.broadcast_to(grad[:, None, None, :] / (h * w), shape).astype(grad.dtype, copy=True)

    def get_config(self):
        return {}


__all__ = ["MaxPool2D", "AvgPool2D", "GlobalAveragePooling2D"]

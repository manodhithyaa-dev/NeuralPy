"""Layer normalization over the trailing ``normalized_shape`` axes."""

from __future__ import annotations

import numpy as np

from ..core.layer import Layer
from ..core.parameter import Parameter
from ..utils.validation import check_positive_finite, check_positive_int


class LayerNorm(Layer):
    """Layer normalization (Ba et al., 2016).

    ``normalized_shape`` is an int or tuple describing the trailing axes that
    are normalized independently for every leading (batch) position.
    """

    def __init__(self, normalized_shape, eps: float = 1e-5, elementwise_affine: bool = True):
        super().__init__()
        if isinstance(normalized_shape, (bool, np.bool_)):
            raise TypeError("normalized_shape must be an int or a tuple of ints")
        if isinstance(normalized_shape, (int, np.integer)):
            normalized_shape = (int(normalized_shape),)
        elif isinstance(normalized_shape, (tuple, list)):
            normalized_shape = tuple(normalized_shape)
        else:
            raise TypeError("normalized_shape must be an int or a tuple of ints")
        if not normalized_shape:
            raise ValueError("normalized_shape cannot be empty")
        for s in normalized_shape:
            check_positive_int(s, "normalized_shape entry")
        eps = check_positive_finite(eps, "eps")
        self.normalized_shape = tuple(int(s) for s in normalized_shape)
        self.eps = eps
        self.elementwise_affine = bool(elementwise_affine)
        if self.elementwise_affine:
            self.gamma = Parameter(np.ones(self.normalized_shape), name="gamma", decay=False)
            self.beta = Parameter(np.zeros(self.normalized_shape), name="beta", decay=False)
        else:
            self.gamma = None
            self.beta = None
        self._cache = None

    def forward(self, x, training=None):
        arr = np.asarray(x)
        k = len(self.normalized_shape)
        if arr.ndim < k or arr.shape[arr.ndim - k :] != self.normalized_shape:
            raise ValueError(
                f"LayerNorm expected trailing shape {self.normalized_shape}, got input shape {arr.shape}"
            )
        if arr.size == 0:
            raise ValueError(f"LayerNorm received an empty input of shape {arr.shape}")
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        axes = tuple(range(arr.ndim - k, arr.ndim))
        reduce_axes = tuple(range(0, arr.ndim - k))
        mean = arr.mean(axis=axes, keepdims=True)
        var = arr.var(axis=axes, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + self.eps)
        x_hat = (arr - mean) * inv_std
        out = x_hat
        if self.elementwise_affine:
            out = x_hat * self.gamma.data + self.beta.data
        self._cache = (x_hat, inv_std, axes, reduce_axes)
        return out

    def backward(self, grad):
        if self._cache is None:
            raise RuntimeError("LayerNorm.backward called before forward")
        x_hat, inv_std, axes, reduce_axes = self._cache
        if grad.shape != x_hat.shape:
            raise ValueError(f"LayerNorm gradient shape mismatch: expected {x_hat.shape}, got {grad.shape}")
        if self.elementwise_affine:
            self.gamma.grad += np.sum(grad * x_hat, axis=reduce_axes)
            self.beta.grad += np.sum(grad, axis=reduce_axes)
            dx_hat = grad * self.gamma.data
        else:
            dx_hat = grad
        dx = inv_std * (
            dx_hat
            - dx_hat.mean(axis=axes, keepdims=True)
            - x_hat * (dx_hat * x_hat).mean(axis=axes, keepdims=True)
        )
        self._cache = None
        return dx

    def get_config(self):
        return {
            "normalized_shape": list(self.normalized_shape),
            "eps": self.eps,
            "elementwise_affine": self.elementwise_affine,
        }

    def extra_repr(self):
        return f"normalized_shape={self.normalized_shape}, eps={self.eps}"


__all__ = ["LayerNorm"]

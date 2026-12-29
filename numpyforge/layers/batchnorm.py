"""Batch normalization over the trailing (channel/feature) axis."""

from __future__ import annotations

import numpy as np

from ..core.layer import Layer
from ..core.parameter import Parameter
from ..utils.validation import check_finite_number, check_positive_finite, check_positive_int


class BatchNorm(Layer):
    """Batch normalization for inputs shaped ``(N, C)`` or ``(..., C)``.

    Normalization statistics are computed over every axis except the last for
    training.  Running statistics are exponential moving averages updated as
    ``running = momentum * running + (1 - momentum) * batch_stat`` using the
    biased batch variance (``ddof=0``).

    Parameters
    ----------
    num_features : int
        Size of the last input axis.
    momentum : float
        Weight of the previous running estimate (must be in ``[0, 1]``).
    eps : float
        Numerical stability constant added to the variance.
    affine : bool
        Learn ``gamma`` (scale) and ``beta`` (shift).
    track_running_stats : bool
        If ``False`` batch statistics are always used, even in eval mode.
    """

    def __init__(
        self,
        num_features: int,
        momentum: float = 0.9,
        eps: float = 1e-5,
        affine: bool = True,
        track_running_stats: bool = True,
    ):
        super().__init__()
        self.num_features = check_positive_int(num_features, "num_features")
        momentum = check_finite_number(momentum, "momentum")
        if not 0.0 <= momentum <= 1.0:
            raise ValueError(f"momentum must be in [0, 1], got {momentum}")
        eps = check_positive_finite(eps, "eps")
        self.momentum = momentum
        self.eps = eps
        self.affine = bool(affine)
        self.track_running_stats = bool(track_running_stats)
        if self.affine:
            self.gamma = Parameter(np.ones(self.num_features), name="gamma", decay=False)
            self.beta = Parameter(np.zeros(self.num_features), name="beta", decay=False)
        else:
            self.gamma = None
            self.beta = None
        if self.track_running_stats:
            self.register_buffer("running_mean", np.zeros(self.num_features))
            self.register_buffer("running_var", np.ones(self.num_features))
        else:
            self.running_mean = None
            self.running_var = None
        self._cache = None

    def forward(self, x, training=None):
        arr = np.asarray(x)
        if arr.ndim < 2:
            raise ValueError(
                f"BatchNorm expects input with at least 2 dimensions (batch, features), got shape {arr.shape}"
            )
        if arr.shape[-1] != self.num_features:
            raise ValueError(
                f"BatchNorm expected {self.num_features} features on the last axis, got input shape {arr.shape}"
            )
        if arr.size == 0:
            raise ValueError(f"BatchNorm received an empty input of shape {arr.shape}")
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        training = self._resolve_training(training)
        in_shape = arr.shape
        c = self.num_features
        x2d = arr.reshape(-1, c)
        n = x2d.shape[0]
        use_batch_stats = training or not self.track_running_stats
        if use_batch_stats:
            mean = x2d.mean(axis=0)
            var = x2d.var(axis=0)
            if self.track_running_stats:
                m = self.momentum
                self.running_mean *= m
                self.running_mean += (1.0 - m) * mean
                self.running_var *= m
                self.running_var += (1.0 - m) * var
            if n < 2:
                # A single sample carries no batch variance; still well defined via eps.
                pass
        else:
            mean = self.running_mean
            var = self.running_var
        std = np.sqrt(var + self.eps)
        x_hat = (x2d - mean) / std
        out = x_hat
        if self.affine:
            out = x_hat * self.gamma.data + self.beta.data
        self._cache = (x_hat, std, in_shape, use_batch_stats, n)
        return out.reshape(in_shape)

    def backward(self, grad):
        if self._cache is None:
            raise RuntimeError("BatchNorm.backward called before forward")
        x_hat, std, in_shape, use_batch_stats, n = self._cache
        if grad.shape != in_shape:
            raise ValueError(f"BatchNorm gradient shape mismatch: expected {in_shape}, got {grad.shape}")
        g = grad.reshape(-1, self.num_features)
        if self.affine:
            self.gamma.grad += np.sum(g * x_hat, axis=0)
            self.beta.grad += np.sum(g, axis=0)
            dx_hat = g * self.gamma.data
        else:
            dx_hat = g
        if use_batch_stats:
            dx = (
                dx_hat
                - dx_hat.mean(axis=0)
                - x_hat * (dx_hat * x_hat).mean(axis=0)
            ) / std
        else:
            dx = dx_hat / std
        self._cache = None
        return dx.reshape(in_shape)

    def get_config(self):
        return {
            "num_features": self.num_features,
            "momentum": self.momentum,
            "eps": self.eps,
            "affine": self.affine,
            "track_running_stats": self.track_running_stats,
        }

    def extra_repr(self):
        return f"num_features={self.num_features}, eps={self.eps}, momentum={self.momentum}"


__all__ = ["BatchNorm"]

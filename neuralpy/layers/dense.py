"""Fully-connected (dense) layer."""

from __future__ import annotations

import numpy as np

from ..backends import current_backend
from ..backends.base import UnsupportedOperationError
from ..core.initialization import initialize_weights
from ..core.layer import Layer
from ..core.parameter import Parameter
from ..utils.random import get_rng
from ..utils.validation import check_finite_number, check_positive_int


class Dense(Layer):
    """Affine transformation ``y = x @ W + b`` applied to the last axis.

    Parameters
    ----------
    n_in, n_out : int
        Input and output feature sizes.  Inputs may have arbitrary leading
        dimensions (e.g. ``(batch, seq, n_in)``); the linear map is applied to
        the last axis and the leading shape is preserved.
    init : str
        Weight initialization (``"he"``, ``"xavier"``, ``"lecun"``,
        ``"orthogonal"``, ``"zeros"``, ``"constant"``, ...).
    bias : bool
        Whether to include a bias term.
    rng : numpy.random.Generator, optional
    seed : int, optional
        Convenience seed used to create a private generator.
    gain, init_scale, init_value :
        Forwarded to :func:`neuralpy.core.initialization.initialize_weights`.
    """

    def __init__(
        self,
        n_in: int,
        n_out: int,
        init: str = "he",
        bias: bool = True,
        rng=None,
        seed=None,
        gain: float = 1.0,
        init_scale=None,
        init_value=None,
    ):
        super().__init__()
        self.n_in = check_positive_int(n_in, "n_in")
        self.n_out = check_positive_int(n_out, "n_out")
        self.init = init
        self.use_bias = bool(bias)
        self.gain = check_finite_number(gain, "gain")
        self.init_scale = None if init_scale is None else check_finite_number(init_scale, "init_scale")
        self.init_value = None if init_value is None else check_finite_number(init_value, "init_value")
        rng = get_rng(seed) if seed is not None else rng
        weights = initialize_weights(
            (self.n_in, self.n_out),
            init=init,
            rng=rng,
            gain=self.gain,
            scale=init_scale,
            value=init_value,
        )
        self.W = Parameter(weights, name="W", decay=True)
        if self.use_bias:
            self.b = Parameter(np.zeros(self.n_out), name="b", decay=False)
        else:
            self.b = None
        self._cache = None

    def forward(self, x, training=None):
        arr = np.asarray(x)
        if arr.ndim < 1:
            raise ValueError("Dense input must have at least one dimension")
        if arr.shape[-1] != self.n_in:
            raise ValueError(
                f"Dense expected last dimension {self.n_in}, got input shape {arr.shape}"
            )
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        if arr.shape[-1] == 0:
            raise ValueError("Dense input cannot have zero features")
        x2d = arr.reshape(-1, self.n_in)
        backend = self.execution_backend
        if backend.prefers_native_ops:
            try:
                out = backend.dense_forward(
                    x2d, self.W.data, self.b.data if self.use_bias else None
                )
                self._cache = (x2d, arr.shape)
                return out.reshape(arr.shape[:-1] + (self.n_out,))
            except UnsupportedOperationError:
                pass
        # For 2-D operands ``np.dot`` takes the direct BLAS dgemm path; it is
        # substantially faster than the ``@``/matmul gufunc here, especially
        # for the large output projection, while producing identical values.
        out = np.dot(x2d, self.W.data)
        if self.use_bias:
            # The matmul result is a fresh, C-contiguous array owned here, so
            # broadcasting the bias in-place avoids a full output-sized copy
            # when (as with normal parameters) no dtype promotion is needed.
            bias = self.b.data
            if np.result_type(out.dtype, bias.dtype) == out.dtype:
                out += bias
            else:
                out = out + bias
        self._cache = (x2d, arr.shape)
        return out.reshape(arr.shape[:-1] + (self.n_out,))

    def backward(self, grad):
        if self._cache is None:
            raise RuntimeError("Dense.backward called before forward")
        grad = np.asarray(grad)
        x2d, in_shape = self._cache
        if grad.shape != in_shape[:-1] + (self.n_out,):
            raise ValueError(
                f"Dense gradient shape mismatch: expected {in_shape[:-1] + (self.n_out,)}, got {grad.shape}"
            )
        g2d = grad.reshape(-1, self.n_out)
        # ``np.dot`` is the direct 2-D BLAS path (see forward).
        prod_dtype = np.result_type(x2d, g2d)
        overwrite = self.W.grad.dtype == prod_dtype and not np.any(self.W.grad)
        backend = self.execution_backend
        if backend.prefers_native_ops:
            try:
                dx = backend.dense_backward(
                    g2d,
                    x2d,
                    self.W.data,
                    self.W.grad,
                    self.b.grad if self.use_bias else None,
                    overwrite_weight_grad=overwrite,
                )
                self._cache = None
                return dx.reshape(in_shape)
            except UnsupportedOperationError:
                pass
        if overwrite:
            # The common fresh-gradient case: write the weight gradient
            # straight into the preallocated parameter buffer instead of
            # allocating a full-size temporary and adding it in a second pass.
            np.matmul(x2d.T, g2d, out=self.W.grad)
        else:
            self.W.grad += np.dot(x2d.T, g2d)
        if self.use_bias:
            self.b.grad += g2d.sum(axis=0)
        dx = np.dot(g2d, self.W.data.T)
        self._cache = None
        return dx.reshape(in_shape)

    def get_config(self) -> dict:
        return {
            "n_in": self.n_in,
            "n_out": self.n_out,
            "init": self.init,
            "bias": self.use_bias,
            "gain": self.gain,
            "init_scale": self.init_scale,
            "init_value": self.init_value,
        }

    def extra_repr(self) -> str:
        return f"n_in={self.n_in}, n_out={self.n_out}, init='{self.init}', bias={self.use_bias}"


__all__ = ["Dense"]

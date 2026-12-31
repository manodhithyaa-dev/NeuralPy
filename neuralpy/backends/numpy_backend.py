"""Authoritative NumPy reference backend.

The layer, loss and optimizer implementations in ``neuralpy`` remain the
canonical reference code.  This class exposes the same primitive operations
through the unified backend protocol so capability tests and the C++ backend
can be compared against a single reference implementation.
"""

from __future__ import annotations

import numpy as np

from ..core.operations import sigmoid as _sigmoid
from ..core.operations import softmax as _softmax
from ..losses.base import align_regression_targets
from .base import ExecutionBackend
from .config import ExecutionConfig


class NumPyBackend(ExecutionBackend):
    """Pure-NumPy reference backend (always available)."""

    name = "numpy"
    device = "numpy"
    is_reference = True
    prefers_native_ops = False

    def __init__(
        self,
        config: ExecutionConfig | None = None,
        *,
        fallback_reason: str | None = None,
        selection_reason: str | None = None,
    ):
        super().__init__(config or ExecutionConfig(device="numpy"))
        self._fallback_reason = fallback_reason
        self._selection_reason = selection_reason
        self._resolved_device = "numpy"

    def capabilities(self) -> dict:
        info = {
            "kind": "reference",
            "accelerated": False,
            "native_extension": False,
            "dtypes": ["float16", "float32", "float64"],
            "operations": [
                "dense", "relu", "leaky_relu", "sigmoid", "tanh", "gelu", "softmax",
                "mse", "mae", "huber", "cross_entropy", "binary_cross_entropy",
                "optimizers",
            ],
        }
        if self._fallback_reason:
            info["fallback_reason"] = self._fallback_reason
        return info

    # ---------------------------------------------------------------- dense
    def dense_forward(self, x, weight, bias=None):
        out = np.dot(x, weight)
        if bias is not None:
            out = out + bias
        return out

    def dense_backward(self, grad, x, weight, weight_grad, bias_grad=None, overwrite_weight_grad=False):
        if overwrite_weight_grad:
            np.matmul(x.T, grad, out=weight_grad)
        else:
            weight_grad += np.dot(x.T, grad)
        if bias_grad is not None:
            bias_grad += grad.sum(axis=0)
        return np.dot(grad, weight.T)

    # ----------------------------------------------------------- activations
    def relu_forward(self, x):
        mask = x > 0
        return x * mask, mask

    def relu_backward(self, grad, mask):
        return grad * mask

    def leaky_relu_forward(self, x, alpha):
        slope = np.where(x > 0, 1.0, alpha)
        return x * slope, slope

    def leaky_relu_backward(self, grad, slope):
        return grad * slope

    def sigmoid_forward(self, x):
        return _sigmoid(x)

    def sigmoid_backward(self, grad, out):
        return grad * out * (1.0 - out)

    def tanh_forward(self, x):
        return np.tanh(x)

    def tanh_backward(self, grad, out):
        return grad * (1.0 - out ** 2)

    def gelu_forward(self, x):
        c = np.sqrt(2.0 / np.pi)
        a = 0.044715
        u = c * (x + a * x ** 3)
        t = np.tanh(u)
        return 0.5 * x * (1.0 + t), t

    def gelu_backward(self, grad, x, tanh_u):
        c = np.sqrt(2.0 / np.pi)
        a = 0.044715
        du_dx = c * (1.0 + 3.0 * a * x ** 2)
        dy_dx = 0.5 * (1.0 + tanh_u) + 0.5 * x * (1.0 - tanh_u ** 2) * du_dx
        return grad * dy_dx

    def softmax_forward(self, x, axis=-1):
        return _softmax(x, axis=axis)

    def softmax_backward(self, grad, out, axis=-1):
        return out * (grad - np.sum(grad * out, axis=axis, keepdims=True))

    # ---------------------------------------------------------------- losses
    @staticmethod
    def _flat64(arr, name="array"):
        arr = np.asarray(arr)
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        return arr

    def mse_loss(self, pred, target):
        p, t = align_regression_targets(pred, target, "MSE")
        diff = p - t
        loss = float(np.mean(diff ** 2))
        grad = diff * (2.0 / diff.size)
        return loss, grad

    def mae_loss(self, pred, target):
        p, t = align_regression_targets(pred, target, "MAE")
        diff = p - t
        loss = float(np.mean(np.abs(diff)))
        grad = np.sign(diff) / diff.size
        return loss, grad

    def huber_loss(self, pred, target, delta):
        p, t = align_regression_targets(pred, target, "Huber")
        diff = p - t
        abs_d = np.abs(diff)
        quad = abs_d <= delta
        loss = float(np.mean(np.where(quad, 0.5 * diff ** 2, delta * (abs_d - 0.5 * delta))))
        grad = np.where(quad, diff, delta * np.sign(diff)) / diff.size
        return loss, grad

    def cross_entropy_loss(
        self,
        logits,
        labels,
        label_smoothing: float = 0.0,
        class_weights=None,
        ignore_index=None,
    ):
        # Delegate to the authoritative loss object so the reference protocol
        # keeps every option (label smoothing, class weights, ignore index,
        # soft targets and non-finite logits) exactly consistent with
        # ``CrossEntropy.__call__``.
        from ..losses.classification import CrossEntropy
        from .device import use_backend

        loss = CrossEntropy(
            label_smoothing=label_smoothing,
            class_weights=class_weights,
            ignore_index=ignore_index,
        )
        # Call through the reference backend context so delegation cannot be
        # redirected to a native backend that happens to be active globally.
        with use_backend(self):
            return loss(logits, labels)

    def binary_cross_entropy_loss(self, logits, targets):
        z = self._flat64(logits, "prediction")
        t = self._flat64(targets, "target")
        if z.shape != t.shape:
            raise ValueError(
                f"BinaryCrossEntropy: prediction shape {np.shape(logits)} does not match target shape {np.shape(targets)}"
            )
        if z.size == 0:
            raise ValueError("BinaryCrossEntropy received an empty batch")
        if not np.all(np.isfinite(t)) or np.any(t < 0.0) or np.any(t > 1.0):
            raise ValueError("BinaryCrossEntropy targets must be finite and within [0, 1]")
        terms = np.logaddexp(0.0, z) - t * z
        loss = float(np.mean(terms))
        grad = (_sigmoid(z) - t) / z.size
        return loss, grad

    def compute_loss(self, loss_fn, pred, y):
        # The reference path is intentionally left to the loss object itself,
        # preserving all its fast paths, dtype promotion and error ordering.
        return None


__all__ = ["NumPyBackend"]

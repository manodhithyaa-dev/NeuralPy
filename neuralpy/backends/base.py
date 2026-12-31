"""Abstract execution backend interface, errors and operation protocol.

The backend layer is deliberately small and explicit.  NeuralPy keeps its
NumPy layer/loss/optimizer implementations as the reference semantics; a
backend advertises whether it can accelerate a set of operations and exposes
those operations as methods.  The default reference backend is always
available, while the optional C++ backend uses a compiled extension.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .config import ExecutionConfig


class BackendError(RuntimeError):
    """Base class for backend-related failures."""


class BackendUnavailableError(BackendError):
    """A backend is known but cannot be used in this environment."""


class DeviceUnavailableError(BackendUnavailableError):
    """An explicitly requested device is not available."""


class UnsupportedOperationError(BackendError):
    """An operation is not implemented by the selected backend."""


class NativeExtensionError(BackendUnavailableError):
    """The compiled native extension failed to import or initialize."""


class ExecutionBackend(ABC):
    """Abstract execution backend.

    Backends are immutable value objects (safe to share between models and
    deep copies).  Concrete implementations implement the operations they
    support; callers can query :attr:`prefers_native_ops` to decide whether to
    use the optimized dispatch path or the authoritative reference path.
    """

    name = "base"
    device = "base"
    is_reference = False
    prefers_native_ops = False

    def __init__(self, config: ExecutionConfig | None = None):
        self.config = ExecutionConfig(device="numpy") if config is None else config

    # --------------------------------------------------------------- metadata
    @abstractmethod
    def capabilities(self) -> dict:
        """Return a JSON-serializable capability dictionary."""

    @property
    def available(self) -> bool:
        return True

    @property
    def fallback_reason(self) -> str | None:
        """Why the requested device fell back to this backend, if it did."""
        return getattr(self, "_fallback_reason", None)

    def execution_summary(self) -> dict:
        info = {
            "backend": self.name,
            "device": self.device,
            "resolved_device": getattr(self, "_resolved_device", self.device),
            "is_reference": self.is_reference,
            "prefers_native_ops": self.prefers_native_ops,
            "config": self.config.to_dict(),
        }
        if self.fallback_reason:
            info["fallback_reason"] = self.fallback_reason
        reason = getattr(self, "_selection_reason", None)
        if reason:
            info["selection_reason"] = reason
        info.update(self.capabilities())
        return info

    # -------------------------------------------------------- serialization
    def __deepcopy__(self, memo):
        # Backends are stateless/immutable value objects; sharing the same
        # object keeps model deep-copies (e.g. data-parallel replicas) cheap.
        return self

    def __reduce__(self):
        from .device import _rebuild_backend

        return (
            _rebuild_backend,
            (
                self.config.to_dict(),
                self.name,
                self.fallback_reason,
                getattr(self, "_selection_reason", None),
            ),
        )

    # -------------------------------------------------------------- operations
    # The methods below define the common protocol used by accelerated
    # backends.  Unsupported operations raise UnsupportedOperationError;
    # callers then keep using the reference implementation.
    def dense_forward(self, x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None):
        raise UnsupportedOperationError(f"{self.name} does not implement dense_forward")

    def dense_backward(
        self,
        grad,
        x,
        weight,
        weight_grad,
        bias_grad=None,
        overwrite_weight_grad=False,
    ):
        raise UnsupportedOperationError(f"{self.name} does not implement dense_backward")

    def relu_forward(self, x):
        raise UnsupportedOperationError(f"{self.name} does not implement relu_forward")

    def relu_backward(self, grad, mask):
        raise UnsupportedOperationError(f"{self.name} does not implement relu_backward")

    def leaky_relu_forward(self, x, alpha: float):
        raise UnsupportedOperationError(f"{self.name} does not implement leaky_relu_forward")

    def leaky_relu_backward(self, grad, slope):
        raise UnsupportedOperationError(f"{self.name} does not implement leaky_relu_backward")

    def sigmoid_forward(self, x):
        raise UnsupportedOperationError(f"{self.name} does not implement sigmoid_forward")

    def sigmoid_backward(self, grad, out):
        raise UnsupportedOperationError(f"{self.name} does not implement sigmoid_backward")

    def tanh_forward(self, x):
        raise UnsupportedOperationError(f"{self.name} does not implement tanh_forward")

    def tanh_backward(self, grad, out):
        raise UnsupportedOperationError(f"{self.name} does not implement tanh_backward")

    def gelu_forward(self, x):
        raise UnsupportedOperationError(f"{self.name} does not implement gelu_forward")

    def gelu_backward(self, grad, x, tanh_u):
        raise UnsupportedOperationError(f"{self.name} does not implement gelu_backward")

    def softmax_forward(self, x, axis: int = -1):
        raise UnsupportedOperationError(f"{self.name} does not implement softmax_forward")

    def softmax_backward(self, grad, out, axis: int = -1):
        raise UnsupportedOperationError(f"{self.name} does not implement softmax_backward")

    def mse_loss(self, pred, target):
        raise UnsupportedOperationError(f"{self.name} does not implement mse_loss")

    def mae_loss(self, pred, target):
        raise UnsupportedOperationError(f"{self.name} does not implement mae_loss")

    def huber_loss(self, pred, target, delta: float):
        raise UnsupportedOperationError(f"{self.name} does not implement huber_loss")

    def cross_entropy_loss(
        self,
        logits,
        labels,
        label_smoothing: float = 0.0,
        class_weights=None,
        ignore_index=None,
    ):
        raise UnsupportedOperationError(f"{self.name} does not implement cross_entropy_loss")

    def binary_cross_entropy_loss(self, logits, targets):
        raise UnsupportedOperationError(f"{self.name} does not implement binary_cross_entropy_loss")

    def compute_loss(self, loss_fn, pred, y):
        """Try an accelerated loss dispatch; ``None`` means use reference."""
        return None

    def optimizer_step(self, optimizer, eligible):
        """Try an accelerated optimizer step on validated parameter tuples.

        ``eligible`` is a list of ``(name, parameter, gradient)`` entries that
        have already passed shape validation.  Return ``True`` when the update
        was performed, ``False`` to fall back to the reference loop.  A
        backend must pre-validate everything before mutating any array.
        """
        return False

    def optimizer_step_for_model(self, model, optimizer, eligible):
        """Optimizer step with model context (for device-resident executors).

        Defaults to :meth:`optimizer_step`.  Backends with a device-resident
        model executor override this so optimizer state stays on the device.
        """
        return self.optimizer_step(optimizer, eligible)

    def model_executor(self, model):
        """Return a device-resident executor for ``model``, or ``None``.

        Backends that can run a whole sequential model without per-op host
        round-trips (CUDA, hybrid, auto) override this.  Returning ``None``
        means the model should use the per-layer op dispatch instead.
        """
        return None

    def invalidate_model_executor(self, model) -> None:
        """Drop any cached device-resident executor for ``model``.

        Called when a model's host parameters change out from under a device
        executor (``astype``, ``load_state_dict``).  The default is a no-op.
        """
        return None

    def close(self) -> None:
        """Release backend resources (no-op for stateless backends)."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}(device={self.device!r}, config={self.config!r})"


# Historical internal name kept as an alias for documentation snippets.
Backend = ExecutionBackend


__all__ = [
    "ExecutionBackend",
    "BackendError",
    "BackendUnavailableError",
    "DeviceUnavailableError",
    "UnsupportedOperationError",
    "NativeExtensionError",
]

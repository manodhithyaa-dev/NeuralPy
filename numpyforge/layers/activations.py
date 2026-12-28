"""Element-wise activation layers and an activation factory."""

from __future__ import annotations

import numpy as np

from ..core.layer import Layer
from ..core.operations import sigmoid, softmax


def _as_float(x, name="activation input"):
    arr = np.asarray(x)
    if arr.dtype == object:
        raise TypeError(f"{name} must be numeric")
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)
    return arr


class ReLU(Layer):
    def forward(self, x, training=None):
        arr = _as_float(x)
        self.mask = arr > 0
        return arr * self.mask

    def backward(self, grad):
        return grad * self.mask

    def get_config(self):
        return {}


class LeakyReLU(Layer):
    def __init__(self, alpha: float = 0.01):
        super().__init__()
        alpha = float(alpha)
        if not np.isfinite(alpha):
            raise ValueError(f"alpha must be finite, got {alpha}")
        self.alpha = alpha

    def forward(self, x, training=None):
        arr = _as_float(x)
        self.slope = np.where(arr > 0, 1.0, self.alpha)
        return arr * self.slope

    def backward(self, grad):
        return grad * self.slope

    def get_config(self):
        return {"alpha": self.alpha}


class Sigmoid(Layer):
    def forward(self, x, training=None):
        arr = _as_float(x)
        self.out = sigmoid(arr)
        return self.out

    def backward(self, grad):
        return grad * self.out * (1.0 - self.out)

    def get_config(self):
        return {}


class Tanh(Layer):
    def forward(self, x, training=None):
        arr = _as_float(x)
        self.out = np.tanh(arr)
        return self.out

    def backward(self, grad):
        return grad * (1.0 - self.out ** 2)

    def get_config(self):
        return {}


class Softmax(Layer):
    """Softmax over the last axis.

    Note: :class:`~numpyforge.losses.CrossEntropy` expects *logits*, so do not
    place a Softmax layer before it.
    """

    def __init__(self, axis: int = -1):
        super().__init__()
        if not isinstance(axis, (int, np.integer)):
            raise TypeError("axis must be an integer")
        self.axis = int(axis)

    def forward(self, x, training=None):
        arr = _as_float(x)
        self.out = softmax(arr, axis=self.axis)
        return self.out

    def backward(self, grad):
        return self.out * (grad - np.sum(grad * self.out, axis=self.axis, keepdims=True))

    def get_config(self):
        return {"axis": self.axis}


class GELU(Layer):
    """Gaussian Error Linear Unit (tanh approximation)."""

    _C = np.sqrt(2.0 / np.pi)
    _A = 0.044715

    def forward(self, x, training=None):
        arr = _as_float(x)
        self.x = arr
        u = self._C * (arr + self._A * arr ** 3)
        self.tanh_u = np.tanh(u)
        return 0.5 * arr * (1.0 + self.tanh_u)

    def backward(self, grad):
        x = self.x
        t = self.tanh_u
        du_dx = self._C * (1.0 + 3.0 * self._A * x ** 2)
        dy_dx = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t ** 2) * du_dx
        return grad * dy_dx

    def get_config(self):
        return {}


class Identity(Layer):
    """No-op activation (useful as a linear output activation)."""

    def forward(self, x, training=None):
        return _as_float(x)

    def backward(self, grad):
        return grad

    def get_config(self):
        return {}


_ACTIVATIONS = {
    "relu": ReLU,
    "leaky_relu": lambda: LeakyReLU(0.01),
    "sigmoid": Sigmoid,
    "tanh": Tanh,
    "softmax": Softmax,
    "gelu": GELU,
    "linear": Identity,
    "identity": Identity,
    "none": lambda: None,
}


def get_activation(spec):
    """Resolve an activation specification to a layer instance.

    ``spec`` may be ``None``/``"linear"``/``"none"`` (identity), a string
    (``"relu"``, ``"leaky_relu"``, ``"sigmoid"``, ``"tanh"``, ``"softmax"``,
    ``"gelu"``) or an already constructed :class:`Layer` instance.
    """
    if spec is None:
        return None
    if isinstance(spec, Layer):
        return spec
    if isinstance(spec, str):
        key = spec.strip().lower().replace("-", "_").replace(" ", "_")
        if key not in _ACTIVATIONS:
            raise ValueError(
                f"Unknown activation '{spec}'. Available: {sorted(_ACTIVATIONS)}"
            )
        return _ACTIVATIONS[key]()
    raise TypeError(f"activation must be a string, Layer or None, got {type(spec).__name__}")


__all__ = [
    "ReLU",
    "LeakyReLU",
    "Sigmoid",
    "Tanh",
    "Softmax",
    "GELU",
    "Identity",
    "get_activation",
]

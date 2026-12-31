"""Router network producing per-expert routing probabilities."""

from __future__ import annotations

import numpy as np

from ..core.initialization import initialize_weights
from ..core.layer import Module
from ..core.operations import softmax
from ..core.parameter import Parameter
from ..utils.random import get_rng
from ..utils.validation import check_positive_int


class Router(Module):
    """Linear router followed by a softmax over experts.

    ``forward(x)`` accepts inputs of shape ``(..., input_dim)`` and returns
    routing probabilities of shape ``(..., num_experts)``.  Gradients are
    accumulated into ``W``/``b`` on every :meth:`backward` call; the cached
    forward state is kept until the next forward pass so that the main gate
    gradient and the load-balancing gradient can be back-propagated in one
    combined call.
    """

    def __init__(
        self,
        input_dim: int,
        num_experts: int,
        bias: bool = True,
        init: str = "xavier",
        temperature: float = 1.0,
        rng=None,
        seed=None,
    ):
        super().__init__()
        self.input_dim = check_positive_int(input_dim, "input_dim")
        self.num_experts = check_positive_int(num_experts, "num_experts")
        self.use_bias = bool(bias)
        self.init = init
        temperature = float(temperature)
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"temperature must be a positive finite number, got {temperature}")
        self.temperature = temperature
        rng = get_rng(seed) if seed is not None else rng
        w = initialize_weights((self.input_dim, self.num_experts), init=init, rng=rng)
        self.W = Parameter(w, name="W", decay=True)
        if self.use_bias:
            self.b = Parameter(np.zeros(self.num_experts), name="b", decay=False)
        else:
            self.b = None
        self._cache = None

    def compute_logits(self, x):
        arr = np.asarray(x)
        if arr.ndim == 0 or arr.shape[-1] != self.input_dim:
            raise ValueError(
                f"Router expected input with last dimension {self.input_dim}, got shape {arr.shape}"
            )
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        x2d = arr.reshape(-1, self.input_dim)
        logits = np.dot(x2d, self.W.data)
        if self.use_bias:
            logits = logits + self.b.data
        return logits

    def forward(self, x, training=None):
        arr = np.asarray(x)
        if arr.ndim == 0 or arr.shape[-1] != self.input_dim:
            raise ValueError(
                f"Router expected input with last dimension {self.input_dim}, got shape {arr.shape}"
            )
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        x2d = arr.reshape(-1, self.input_dim)
        logits = np.dot(x2d, self.W.data)
        if self.use_bias:
            bias = self.b.data
            if np.result_type(logits.dtype, bias.dtype) == logits.dtype:
                logits += bias
            else:
                logits = logits + bias
        if self.temperature != 1.0:
            logits /= self.temperature
        probs = softmax(logits, axis=-1)
        self._cache = (x2d, probs, arr.shape)
        return probs.reshape(arr.shape[:-1] + (self.num_experts,))

    def backward(self, grad_probs):
        if self._cache is None:
            raise RuntimeError("Router.backward called before forward")
        x2d, probs, in_shape = self._cache
        grad = np.asarray(grad_probs)
        expected = in_shape[:-1] + (self.num_experts,)
        if grad.shape != expected:
            raise ValueError(f"Router gradient shape mismatch: expected {expected}, got {grad.shape}")
        g = grad.reshape(-1, self.num_experts)
        # Softmax Jacobian-vector product with temperature scaling.
        dlogits = probs * (g - np.sum(g * probs, axis=1, keepdims=True)) / self.temperature
        self.W.grad += np.dot(x2d.T, dlogits)
        if self.use_bias:
            self.b.grad += dlogits.sum(axis=0)
        dx = np.dot(dlogits, self.W.data.T)
        return dx.reshape(in_shape)

    def get_config(self):
        return {
            "input_dim": self.input_dim,
            "num_experts": self.num_experts,
            "bias": self.use_bias,
            "init": self.init,
            "temperature": self.temperature,
        }

    def extra_repr(self):
        return f"input_dim={self.input_dim}, num_experts={self.num_experts}"


__all__ = ["Router"]

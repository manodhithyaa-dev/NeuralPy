"""Residual connections and residual MLP blocks."""

from __future__ import annotations

import numpy as np

from ..core.layer import Layer, Module
from ..utils.random import get_rng
from ..utils.validation import check_positive_int, check_probability
from .activations import get_activation
from .batchnorm import BatchNorm
from .dense import Dense
from .dropout import Dropout
from .layernorm import LayerNorm


def resolve_norm(norm, num_features: int):
    """Resolve a normalization spec (``None``, ``"batchnorm"``, ``"layernorm"`` or Layer)."""
    if norm is None:
        return None
    if isinstance(norm, Module):
        return norm
    if isinstance(norm, str):
        key = norm.strip().lower().replace("-", "_").replace(" ", "_")
        if key in ("none", ""):
            return None
        if key in ("batchnorm", "bn", "batch_norm"):
            return BatchNorm(num_features)
        if key in ("layernorm", "ln", "layer_norm"):
            return LayerNorm(num_features)
        raise ValueError(f"Unknown normalization '{norm}'. Use None, 'batchnorm' or 'layernorm'.")
    raise TypeError(f"norm must be None, str or Module, got {type(norm).__name__}")


class Residual(Layer):
    """Additive skip connection ``y = block(x) + shortcut(x)``.

    ``shortcut`` defaults to the identity.  Pass a projection (e.g.
    :class:`~numpyforge.layers.Dense`) when the block changes shape.
    """

    def __init__(self, block: Module, shortcut: Module | None = None):
        super().__init__()
        if not isinstance(block, Module):
            raise TypeError(f"block must be a Module, got {type(block).__name__}")
        if shortcut is not None and not isinstance(shortcut, Module):
            raise TypeError(f"shortcut must be a Module or None, got {type(shortcut).__name__}")
        self.block = block
        self.shortcut = shortcut
        self._cache = None

    def forward(self, x, training=None):
        training = self._resolve_training(training)
        main = self.block(x, training=training)
        skip = self.shortcut(x, training=training) if self.shortcut is not None else x
        main_arr, skip_arr = np.asarray(main), np.asarray(skip)
        if main_arr.shape != skip_arr.shape:
            raise ValueError(
                f"Residual shapes do not match: block output {main_arr.shape} vs shortcut {skip_arr.shape}. "
                "Provide a projection shortcut."
            )
        self._cache = True
        return main_arr + skip_arr

    def backward(self, grad):
        if self._cache is None:
            raise RuntimeError("Residual.backward called before forward")
        dx = self.block.backward(grad)
        if self.shortcut is not None:
            dx = dx + self.shortcut.backward(grad)
        else:
            dx = dx + grad
        self._cache = None
        return dx

    def get_config(self):
        from ..core.serialization import layer_to_config

        return {
            "block": layer_to_config(self.block),
            "shortcut": None if self.shortcut is None else layer_to_config(self.shortcut),
        }

    def extra_repr(self):
        return f"projection={self.shortcut is not None}"


class ResidualMLPBlock(Layer):
    """Pre-normalized residual MLP block (He et al., 2016 style).

    ``y = x + dropout(Dense(act(Dense(norm(x)))))``
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        activation: str = "relu",
        dropout: float = 0.0,
        norm: str | None = "layernorm",
        init: str = "he",
        rng=None,
        seed=None,
    ):
        super().__init__()
        self.dim = check_positive_int(dim, "dim")
        default_hidden = 2 * self.dim
        self.hidden_dim = check_positive_int(
            default_hidden if hidden_dim is None else hidden_dim, "hidden_dim"
        )
        self.activation = activation
        self.dropout = check_probability(dropout, "dropout", allow_one=False)
        # JSON-friendly spec for get_config(): ``None`` stays ``None`` so that
        # ``from_config`` rebuilds an un-normalised block, while string specs
        # and Module instances map to a resolvable name.
        self.norm_type = (
            None
            if norm is None
            else (norm.strip().lower() if isinstance(norm, str) else type(norm).__name__)
        )
        self.init = init
        rng = get_rng(seed) if seed is not None else rng
        self.norm = resolve_norm(norm, self.dim)
        self.fc1 = Dense(self.dim, self.hidden_dim, init=init, rng=rng)
        self.act = get_activation(activation)
        self.drop1 = Dropout(dropout, rng=rng) if self.dropout > 0 else None
        self.fc2 = Dense(self.hidden_dim, self.dim, init=init, rng=rng)
        self.drop2 = Dropout(dropout, rng=rng) if self.dropout > 0 else None
        self._cache = None

    def forward(self, x, training=None):
        arr = np.asarray(x)
        training = self._resolve_training(training)
        if arr.ndim < 2 or arr.shape[-1] != self.dim:
            raise ValueError(f"ResidualMLPBlock expected input with last dimension {self.dim}, got {arr.shape}")
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        h = self.norm(arr, training=training) if self.norm is not None else arr
        a = self.act(self.fc1(h, training=training), training=training) if self.act is not None else self.fc1(h, training=training)
        if self.drop1 is not None:
            a = self.drop1(a, training=training)
        a = self.fc2(a, training=training)
        if self.drop2 is not None:
            a = self.drop2(a, training=training)
        self._cache = True
        return arr + a

    def backward(self, grad):
        if self._cache is None:
            raise RuntimeError("ResidualMLPBlock.backward called before forward")
        d = self.drop2.backward(grad) if self.drop2 is not None else grad
        d = self.fc2.backward(d)
        if self.drop1 is not None:
            d = self.drop1.backward(d)
        if self.act is not None:
            d = self.act.backward(d)
        d = self.fc1.backward(d)
        if self.norm is not None:
            d = self.norm.backward(d)
        self._cache = None
        return grad + d

    def get_config(self):
        return {
            "dim": self.dim,
            "hidden_dim": self.hidden_dim,
            "activation": self.activation,
            "dropout": self.dropout,
            "norm": self.norm_type,
            "init": self.init,
        }


__all__ = ["Residual", "ResidualMLPBlock", "resolve_norm"]

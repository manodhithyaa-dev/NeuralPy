"""Expert network used by mixture-of-experts layers."""

from __future__ import annotations

import copy

import numpy as np

from ..core.initialization import resolve_init_name
from ..core.layer import Layer, Module, ModuleList
from ..layers.activations import get_activation
from ..layers.dense import Dense
from ..layers.dropout import Dropout
from ..utils.random import get_rng
from ..utils.validation import check_positive_int


def _fresh_activation(spec):
    """Return an independent activation instance for one hidden layer.

    ``get_activation`` returns a ``Layer`` instance unchanged, so a caller that
    passes a pre-built activation would otherwise have the *same* object shared
    across every hidden layer.  Stateful activations (``ReLU``, ``LeakyReLU``,
    ``Sigmoid``, ...) cache their forward mask on ``self``, so sharing one
    instance corrupts the backward pass.  Deep-copying gives each layer its own
    instance; string specs already produce a new instance per call.
    """
    if isinstance(spec, Layer):
        return copy.deepcopy(spec)
    return get_activation(spec)


def _as_tuple_dims(dims):
    if isinstance(dims, (int, np.integer)) and not isinstance(dims, bool):
        dims = (int(dims),)
    try:
        out = tuple(int(d) for d in dims)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"hidden_dims must be an int or iterable of ints, got {dims!r}") from exc
    for d in out:
        check_positive_int(d, "hidden_dims entry")
    return out


class Expert(Module):
    """A feed-forward expert network: ``input_dim -> hidden_dims... -> output_dim``.

    Each hidden layer is ``Dense -> activation -> optional Dropout``; the final
    layer is a linear :class:`~numpyforge.layers.Dense`.  Experts are ordinary
    modules, so their parameters are trained by the enclosing model and their
    gradients accumulate only when the expert is actually executed.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims=(128,),
        activation: str = "relu",
        dropout: float = 0.0,
        init: str = "he",
        rng=None,
        seed=None,
    ):
        super().__init__()
        self.input_dim = check_positive_int(input_dim, "input_dim")
        self.output_dim = check_positive_int(output_dim, "output_dim")
        self.hidden_dims = _as_tuple_dims((input_dim,) if hidden_dims is None else hidden_dims)
        dropout = float(dropout)
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        self.dropout = dropout
        self.activation = activation if isinstance(activation, str) else type(activation).__name__
        self.init = init
        layers = []
        rng = get_rng(seed) if seed is not None else rng
        prev = self.input_dim
        for i, width in enumerate(self.hidden_dims):
            layers.append(Dense(prev, width, init=init, rng=rng))
            act = _fresh_activation(activation)
            if act is not None:
                layers.append(act)
            if dropout > 0.0:
                # Share the expert's own generator so dropout is reproducible
                # from ``seed`` and never consumes the process-global RNG.
                layers.append(Dropout(dropout, rng=rng))
            prev = width
        # Output layer uses a gentler scale so initial expert outputs are not saturated.
        layers.append(Dense(prev, self.output_dim, init="xavier", rng=rng))
        self.layers = ModuleList(layers)

    def forward(self, x, training=None):
        training = self._resolve_training(training)
        arr = np.asarray(x)
        if arr.ndim == 0 or arr.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expert expected input with last dimension {self.input_dim}, got shape {arr.shape}"
            )
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        out = arr
        for layer in self.layers:
            out = layer(out, training=training)
        return out

    def backward(self, grad):
        g = np.asarray(grad)
        for layer in reversed(self.layers):
            g = layer.backward(g)
        return g

    def get_config(self):
        return {
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "hidden_dims": list(self.hidden_dims),
            "activation": self.activation,
            "dropout": self.dropout,
            "init": self.init,
        }

    def extra_repr(self):
        return (
            f"input_dim={self.input_dim}, output_dim={self.output_dim}, "
            f"hidden_dims={self.hidden_dims}"
        )


def build_expert_factory(
    input_dim: int,
    output_dim: int,
    hidden_dims,
    activation="relu",
    dropout: float = 0.0,
    init: str = "he",
):
    """Return a callable ``factory(index, seed) -> Module`` building :class:`Expert`s."""
    resolve_init_name(init)

    def factory(index: int, seed=None):
        return Expert(
            input_dim,
            output_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            dropout=dropout,
            init=init,
            seed=seed,
        )

    return factory


__all__ = ["Expert", "build_expert_factory"]

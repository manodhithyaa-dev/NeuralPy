"""Fully-connected architectures: MLP variants and classifier/regressor models."""

from __future__ import annotations

import numpy as np

from ..core.initialization import resolve_init_name
from ..core.layer import ModuleList
from ..layers.activations import get_activation
from ..layers.dense import Dense
from ..layers.dropout import Dropout
from ..layers.residual import ResidualMLPBlock
from ..utils.random import get_rng
from ..utils.validation import check_positive_int, check_probability
from .base import (
    Architecture,
    activation_name,
    build_norm,
    metrics_to_config,
    norm_config_value,
    resolve_dims,
)


def _check_dropout(dropout) -> float:
    dropout = check_probability(dropout, "dropout", allow_one=False)
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f"dropout must be in [0, 1), got {dropout}")
    return dropout


class MLP(Architecture):
    """Multi-layer perceptron with configurable depth, activation, norm and dropout.

    Parameters
    ----------
    input_dim, output_dim : int
        Feature sizes.  ``output_dim`` defaults to ``input_dim``.
    hidden_dims : int or sequence of int
        Widths of the hidden layers (default ``(128,)``).  An empty sequence
        gives a single linear layer.
    activation : str
        Activation after every hidden layer (``"relu"``, ``"tanh"``,
        ``"gelu"``, ``"leaky_relu"``, ``"sigmoid"``, ...).
    output_activation : str, optional
        Activation applied to the output (e.g. ``"tanh"`` for bounded
        regression targets).  Keep ``None`` when using losses that expect raw
        logits (e.g. :class:`~neuralpy.losses.CrossEntropy`).
    dropout : float
        Inverted dropout probability applied after each hidden activation.
    norm : {None, "batchnorm", "layernorm"}
        Normalization applied after each hidden activation (before dropout).
    init : str
        Weight initialization (``"he"``, ``"xavier"``, ``"lecun"``, ...).
    loss, optimizer : optional
        Loss and optimizer instances or names.  Defaults: MSE loss and
        ``Adam(lr=lr)``.
    lr : float
        Learning rate used when the default optimizer is built (ignored when
        an explicit optimizer instance is given).
    l1, l2 : float
        L1 / L2 regularization strengths.
    seed : int, optional
        Seed for weight initialization and layer RNGs.
    """

    default_loss = "mse"

    def __init__(
        self,
        input_dim: int,
        output_dim: int | None = None,
        hidden_dims=(128,),
        activation: str = "relu",
        output_activation: str | None = None,
        dropout: float = 0.0,
        norm=None,
        init: str = "he",
        loss=None,
        optimizer=None,
        lr: float = 1e-3,
        l1: float = 0.0,
        l2: float = 0.0,
        metrics=None,
        seed=None,
        name: str | None = None,
        device: str | None = None,
        execution_config=None,
    ):
        super().__init__(
            loss=None,
            optimizer=None,
            name=name,
            device=device,
            execution_config=execution_config,
        )
        self.input_dim = check_positive_int(input_dim, "input_dim")
        self.output_dim = (
            self.input_dim if output_dim is None else check_positive_int(output_dim, "output_dim")
        )
        self.hidden_dims = resolve_dims(hidden_dims, "hidden_dims", allow_empty=True)
        self.activation = activation_name(activation)
        out_act = None if output_activation is None else activation_name(output_activation)
        if out_act is not None and out_act.strip().lower() in ("linear", "none", "identity"):
            out_act = None
        self.output_activation = out_act
        self.dropout = _check_dropout(dropout)
        self.norm = norm_config_value(norm)
        self.init = resolve_init_name(init)
        rng = get_rng(seed) if seed is not None else None

        layers = []
        prev = self.input_dim
        for width in self.hidden_dims:
            layers.append(Dense(prev, width, init=self.init, rng=rng))
            act = get_activation(activation)
            if act is not None:
                layers.append(act)
            norm_layer = build_norm(norm, width)
            if norm_layer is not None:
                layers.append(norm_layer)
            if self.dropout > 0.0:
                layers.append(Dropout(self.dropout, rng=rng))
            prev = width
        final_init = "xavier" if self.hidden_dims else self.init
        layers.append(Dense(prev, self.output_dim, init=final_init, rng=rng))
        if self.output_activation is not None:
            layers.append(get_activation(self.output_activation))
        self.layers = ModuleList(layers)
        self._configure(loss=loss, optimizer=optimizer, lr=lr, l1=l1, l2=l2, metrics=metrics)
        self.metrics = metrics
        self._seed_rngs(self, seed)
        # Cast float64 -> float32 when a GPU backend was requested so the
        # device-resident executor can run (CUDA/hybrid are float32-only).
        self._maybe_cast_for_backend()

    def forward(self, x, training=None):
        arr = self._check_training_input(x, self.input_dim, "MLP")
        training = self._resolve_training(training)
        # Use the device-resident executor (CUDA/hybrid/auto) for 2-D batches;
        # fall back to per-layer dispatch for higher-rank inputs or unsupported
        # layer stacks.  ``_executor_active`` lets ``backward`` mirror the path
        # that ``forward`` took.
        executor = self._model_executor() if arr.ndim == 2 else None
        object.__setattr__(self, "_executor_active", executor is not None)
        if executor is not None:
            return executor.forward(arr, training=training)
        out = arr
        for layer in self.layers:
            out = layer(out, training=training)
        return out

    def backward(self, grad):
        if self.__dict__.get("_executor_active"):
            executor = self._model_executor()
            if executor is not None:
                return executor.backward(grad)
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
            "output_activation": self.output_activation,
            "dropout": self.dropout,
            "norm": self.norm,
            "init": self.init,
            "lr": float(self.optimizer.lr) if self.optimizer is not None else 1e-3,
            "l1": self.l1,
            "l2": self.l2,
            "metrics": metrics_to_config(self.metrics),
            "name": self.name or None,
        }

    @classmethod
    def from_config(cls, config):
        return cls(**config)


class DeepMLP(MLP):
    """Deeper MLP with three hidden layers (256 -> 128 -> 64 by default)."""

    def __init__(self, input_dim, output_dim=None, hidden_dims=(256, 128, 64), **kwargs):
        kwargs.setdefault("dropout", 0.1)
        super().__init__(input_dim, output_dim=output_dim, hidden_dims=hidden_dims, **kwargs)


class WideMLP(MLP):
    """Wide MLP with one large hidden layer (1024 units by default)."""

    def __init__(self, input_dim, output_dim=None, hidden_dims=(1024,), **kwargs):
        super().__init__(input_dim, output_dim=output_dim, hidden_dims=hidden_dims, **kwargs)


class FullyConnectedClassifier(MLP):
    """MLP classifier with cross-entropy loss (raw logits) and accuracy tracking."""

    default_loss = "cross_entropy"

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dims=(128, 64),
        activation: str = "relu",
        dropout: float = 0.0,
        norm=None,
        init: str = "he",
        loss=None,
        optimizer=None,
        lr: float = 1e-3,
        l1: float = 0.0,
        l2: float = 0.0,
        metrics=None,
        seed=None,
        name: str | None = None,
        device: str | None = None,
        execution_config=None,
    ):
        num_classes = check_positive_int(num_classes, "num_classes")
        super().__init__(
            input_dim,
            output_dim=num_classes,
            hidden_dims=hidden_dims,
            activation=activation,
            dropout=dropout,
            norm=norm,
            init=init,
            loss=loss,
            optimizer=optimizer,
            lr=lr,
            l1=l1,
            l2=l2,
            metrics=metrics,
            seed=seed,
            name=name,
            device=device,
            execution_config=execution_config,
        )
        self.num_classes = num_classes

    def predict_classes(self, x, batch_size=None):
        """Return predicted class indices (argmax of the logits)."""
        logits = self.predict(x, batch_size=batch_size)
        return np.argmax(logits, axis=-1)

    def get_config(self):
        return {
            "input_dim": self.input_dim,
            "num_classes": self.num_classes,
            "hidden_dims": list(self.hidden_dims),
            "activation": self.activation,
            "dropout": self.dropout,
            "norm": self.norm,
            "init": self.init,
            "lr": float(self.optimizer.lr) if self.optimizer is not None else 1e-3,
            "l1": self.l1,
            "l2": self.l2,
            "metrics": metrics_to_config(self.metrics),
            "name": self.name or None,
        }


class FullyConnectedRegressor(MLP):
    """MLP regressor with mean-squared-error loss."""

    default_loss = "mse"

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 1,
        hidden_dims=(128, 64),
        activation: str = "relu",
        output_activation: str | None = None,
        dropout: float = 0.0,
        norm=None,
        init: str = "he",
        loss=None,
        optimizer=None,
        lr: float = 1e-3,
        l1: float = 0.0,
        l2: float = 0.0,
        metrics=None,
        seed=None,
        name: str | None = None,
        device: str | None = None,
        execution_config=None,
    ):
        super().__init__(
            input_dim,
            output_dim=output_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            output_activation=output_activation,
            dropout=dropout,
            norm=norm,
            init=init,
            loss=loss,
            optimizer=optimizer,
            lr=lr,
            l1=l1,
            l2=l2,
            metrics=metrics,
            seed=seed,
            name=name,
            device=device,
            execution_config=execution_config,
        )


class ResidualMLP(Architecture):
    """Residual MLP: input projection followed by ``num_blocks`` residual blocks.

    ``y = out_proj(blocks(x))`` where each block computes
    ``x + fc2(dropout(act(fc1(norm(x)))))``.  Useful for deep fully-connected
    networks that would otherwise be hard to optimize.
    """

    default_loss = "mse"

    def __init__(
        self,
        input_dim: int,
        output_dim: int | None = None,
        hidden_dim: int = 128,
        num_blocks: int = 2,
        block_hidden_dim: int | None = None,
        activation: str = "relu",
        dropout: float = 0.0,
        norm=None,
        init: str = "he",
        loss=None,
        optimizer=None,
        lr: float = 1e-3,
        l1: float = 0.0,
        l2: float = 0.0,
        metrics=None,
        seed=None,
        name: str | None = None,
        device: str | None = None,
        execution_config=None,
    ):
        super().__init__(
            loss=None,
            optimizer=None,
            name=name,
            device=device,
            execution_config=execution_config,
        )
        self.input_dim = check_positive_int(input_dim, "input_dim")
        self.output_dim = (
            self.input_dim if output_dim is None else check_positive_int(output_dim, "output_dim")
        )
        self.hidden_dim = check_positive_int(hidden_dim, "hidden_dim")
        self.num_blocks = check_positive_int(num_blocks, "num_blocks")
        self.block_hidden_dim = (
            2 * self.hidden_dim
            if block_hidden_dim is None
            else check_positive_int(block_hidden_dim, "block_hidden_dim")
        )
        self.activation = activation_name(activation)
        self.dropout = _check_dropout(dropout)
        self.norm = norm_config_value(norm)
        self.init = resolve_init_name(init)
        rng = get_rng(seed) if seed is not None else None
        self.input_layer = (
            Dense(self.input_dim, self.hidden_dim, init=self.init, rng=rng)
            if self.input_dim != self.hidden_dim
            else None
        )
        blocks = [
            ResidualMLPBlock(
                self.hidden_dim,
                hidden_dim=self.block_hidden_dim,
                activation=activation,
                dropout=self.dropout,
                norm=self.norm,
                init=self.init,
                rng=rng,
            )
            for _ in range(self.num_blocks)
        ]
        self.blocks = ModuleList(blocks)
        self.output_layer = Dense(self.hidden_dim, self.output_dim, init="xavier", rng=rng)
        self._configure(loss=loss, optimizer=optimizer, lr=lr, l1=l1, l2=l2, metrics=metrics)
        self.metrics = metrics
        self._seed_rngs(self, seed)
        self._maybe_cast_for_backend()

    def forward(self, x, training=None):
        arr = self._check_training_input(x, self.input_dim, "ResidualMLP")
        training = self._resolve_training(training)
        h = arr if self.input_layer is None else self.input_layer(arr, training=training)
        for block in self.blocks:
            h = block(h, training=training)
        return self.output_layer(h, training=training)

    def backward(self, grad):
        g = self.output_layer.backward(grad)
        for block in reversed(self.blocks):
            g = block.backward(g)
        if self.input_layer is not None:
            g = self.input_layer.backward(g)
        return g

    def get_config(self):
        return {
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "hidden_dim": self.hidden_dim,
            "num_blocks": self.num_blocks,
            "block_hidden_dim": self.block_hidden_dim,
            "activation": self.activation,
            "dropout": self.dropout,
            "norm": self.norm,
            "init": self.init,
            "lr": float(self.optimizer.lr) if self.optimizer is not None else 1e-3,
            "l1": self.l1,
            "l2": self.l2,
            "metrics": metrics_to_config(self.metrics),
            "name": self.name or None,
        }

    @classmethod
    def from_config(cls, config):
        return cls(**config)


__all__ = [
    "MLP",
    "DeepMLP",
    "WideMLP",
    "FullyConnectedClassifier",
    "FullyConnectedRegressor",
    "ResidualMLP",
]

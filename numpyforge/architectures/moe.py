"""Mixture-of-Experts architectures built on :class:`~numpyforge.moe.MoELayer`."""

from __future__ import annotations

import numpy as np

from ..core.initialization import resolve_init_name
from ..core.layer import ModuleList
from ..layers.dense import Dense
from ..layers.flatten import Flatten
from ..moe.moe import MoELayer
from ..utils.random import get_rng
from ..utils.validation import check_positive_int, check_probability
from .base import (
    Architecture,
    metrics_to_config,
    resolve_dims,
    validate_input_shape,
)
from .cnn import _build_conv_trunk


def _check_dropout(dropout) -> float:
    dropout = check_probability(dropout, "dropout", allow_one=False)
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f"dropout must be in [0, 1), got {dropout}")
    return dropout


class _MoEArchitecture(Architecture):
    """Shared implementation: preprocessing-free ``MoE -> linear head`` model."""

    default_loss = "mse"

    def __init__(
        self,
        input_dim: int,
        output_dim: int | None = None,
        num_experts: int = 4,
        hidden_dims=(128,),
        top_k: int = 2,
        model_dim: int | None = None,
        normalize_gates: bool | None = None,
        aux_loss_weight: float = 0.01,
        activation: str = "relu",
        dropout: float = 0.0,
        init: str = "he",
        strategy: str = "topk",
        dispatch: str = "sparse",
        loss=None,
        optimizer=None,
        lr: float = 1e-3,
        l1: float = 0.0,
        l2: float = 0.0,
        metrics=None,
        seed=None,
        name: str | None = None,
        expert_parallel=None,
    ):
        super().__init__(loss=None, optimizer=None, name=name)
        self.input_dim = check_positive_int(input_dim, "input_dim")
        self.output_dim = (
            self.input_dim if output_dim is None else check_positive_int(output_dim, "output_dim")
        )
        self.num_experts = check_positive_int(num_experts, "num_experts")
        self.hidden_dims = resolve_dims(hidden_dims, "hidden_dims", allow_empty=True)
        self.model_dim = (
            (self.hidden_dims[-1] if self.hidden_dims else self.output_dim)
            if model_dim is None
            else check_positive_int(model_dim, "model_dim")
        )
        self.top_k = check_positive_int(top_k, "top_k")
        self.strategy = str(strategy).strip().lower()
        self.dispatch = str(dispatch).strip().lower()
        self.activation = activation if isinstance(activation, str) else type(activation).__name__
        self.dropout = _check_dropout(dropout)
        self.init = resolve_init_name(init)
        aux_loss_weight = float(aux_loss_weight)
        if not np.isfinite(aux_loss_weight) or aux_loss_weight < 0.0:
            raise ValueError(f"aux_loss_weight must be non-negative and finite, got {aux_loss_weight}")
        self.aux_loss_weight = aux_loss_weight
        # Validate optional arguments early through the MoELayer.
        children = np.random.SeedSequence(seed).spawn(2) if seed is not None else None
        self.moe = MoELayer(
            self.input_dim,
            self.model_dim,
            num_experts=self.num_experts,
            hidden_dims=self.hidden_dims,
            top_k=self.top_k,
            strategy=self.strategy,
            dispatch=self.dispatch,
            normalize_gates=normalize_gates,
            aux_loss_weight=self.aux_loss_weight,
            activation=activation,
            dropout=self.dropout,
            init=init,
            expert_parallel=expert_parallel,
            seed=None if children is None else children[0],
        )
        self.normalize_gates = self.moe.normalize_gates
        rng = get_rng(seed) if seed is not None else None
        self.head = Dense(
            self.model_dim, self.output_dim, init="xavier", rng=rng,
            seed=None if children is None else children[1],
        )
        self._configure(loss=loss, optimizer=optimizer, lr=lr, l1=l1, l2=l2, metrics=metrics)
        self.metrics = metrics
        self._seed_rngs(self, seed)

    def forward(self, x, training=None):
        arr = self._check_training_input(x, self.input_dim, type(self).__name__)
        training = self._resolve_training(training)
        h = self.moe(arr, training=training)
        return self.head(h, training=training)

    def backward(self, grad):
        g = self.head.backward(np.asarray(grad))
        return self.moe.backward(g)

    def predict_classes(self, x, batch_size=None):
        return np.argmax(self.predict(x, batch_size=batch_size), axis=-1)

    def routing_stats(self) -> dict:
        return self.moe.routing_stats()

    def get_config(self):
        return {
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "num_experts": self.num_experts,
            "hidden_dims": list(self.hidden_dims),
            "top_k": self.top_k,
            "model_dim": self.model_dim,
            "normalize_gates": self.normalize_gates,
            "aux_loss_weight": self.aux_loss_weight,
            "activation": self.activation,
            "dropout": self.dropout,
            "init": self.init,
            "strategy": self.strategy,
            "dispatch": self.dispatch,
            "lr": float(self.optimizer.lr) if self.optimizer is not None else 1e-3,
            "l1": self.l1,
            "l2": self.l2,
            "metrics": metrics_to_config(self.metrics),
            "name": self.name or None,
        }

    @classmethod
    def from_config(cls, config):
        return cls(**config)


class SparseMoE(_MoEArchitecture):
    """Sparse top-k MoE: input -> MoELayer(sparse top-k) -> linear head.

    Only the experts selected for each token are executed (inactive experts
    are skipped).  All expert parameters are still stored in memory.  A
    Switch-style load-balancing auxiliary loss (weight ``aux_loss_weight``) is
    reported by the inner layer and added to the training objective
    automatically.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int | None = None,
        num_experts: int = 4,
        hidden_dims=(128,),
        top_k: int = 2,
        model_dim: int | None = None,
        normalize_gates: bool | None = None,
        aux_loss_weight: float = 0.01,
        activation: str = "relu",
        dropout: float = 0.0,
        init: str = "he",
        strategy: str = "topk",
        dispatch: str = "sparse",
        loss=None,
        optimizer=None,
        lr: float = 1e-3,
        l1: float = 0.0,
        l2: float = 0.0,
        metrics=None,
        seed=None,
        name: str | None = None,
        expert_parallel=None,
    ):
        super().__init__(
            input_dim,
            output_dim=output_dim,
            num_experts=num_experts,
            hidden_dims=hidden_dims,
            top_k=top_k,
            model_dim=model_dim,
            normalize_gates=normalize_gates,
            aux_loss_weight=aux_loss_weight,
            activation=activation,
            dropout=dropout,
            init=init,
            strategy=strategy,
            dispatch=dispatch,
            loss=loss,
            optimizer=optimizer,
            lr=lr,
            l1=l1,
            l2=l2,
            metrics=metrics,
            seed=seed,
            name=name,
            expert_parallel=expert_parallel,
        )


class DenseMoE(_MoEArchitecture):
    """Soft/dense mixture of experts: every expert is evaluated for every token.

    The output of the MoE block is ``sum_e softmax(router(x))_e * Expert_e(x)``
    (with optional temperature on the router).  Because all experts are always
    active, no load-balancing auxiliary loss is added (``aux_loss_weight=0``).
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int | None = None,
        num_experts: int = 4,
        hidden_dims=(128,),
        top_k: int | None = None,
        model_dim: int | None = None,
        normalize_gates: bool | None = None,
        aux_loss_weight: float = 0.0,
        activation: str = "relu",
        dropout: float = 0.0,
        init: str = "he",
        strategy: str = "soft",
        dispatch: str = "dense",
        loss=None,
        optimizer=None,
        lr: float = 1e-3,
        l1: float = 0.0,
        l2: float = 0.0,
        metrics=None,
        seed=None,
        name: str | None = None,
    ):
        num_experts = check_positive_int(num_experts, "num_experts")
        if str(strategy).strip().lower() != "soft" or str(dispatch).strip().lower() != "dense":
            raise ValueError("DenseMoE uses strategy='soft' and dispatch='dense'")
        if top_k is None:
            top_k = num_experts
        super().__init__(
            input_dim,
            output_dim=output_dim,
            num_experts=num_experts,
            hidden_dims=hidden_dims,
            top_k=top_k,
            model_dim=model_dim,
            normalize_gates=normalize_gates,
            aux_loss_weight=aux_loss_weight,
            activation=activation,
            dropout=dropout,
            init=init,
            strategy="soft",
            dispatch="dense",
            loss=loss,
            optimizer=optimizer,
            lr=lr,
            l1=l1,
            l2=l2,
            metrics=metrics,
            seed=seed,
            name=name,
        )


class Top1MoE(SparseMoE):
    """Switch-style sparse MoE: one expert per token (``top_k=1``)."""

    def __init__(self, input_dim, output_dim=None, num_experts=4, hidden_dims=(128,), top_k=1, **kwargs):
        if int(top_k) != 1:
            raise ValueError(f"Top1MoE requires top_k=1, got {top_k}")
        super().__init__(input_dim, output_dim=output_dim, num_experts=num_experts, hidden_dims=hidden_dims, top_k=1, **kwargs)


class Top2MoE(SparseMoE):
    """Sparse MoE routing each token to its two best experts (``top_k=2``)."""

    def __init__(self, input_dim, output_dim=None, num_experts=4, hidden_dims=(128,), top_k=2, **kwargs):
        if int(top_k) != 2:
            raise ValueError(f"Top2MoE requires top_k=2, got {top_k}")
        super().__init__(input_dim, output_dim=output_dim, num_experts=num_experts, hidden_dims=hidden_dims, top_k=2, **kwargs)


class ResidualMoE(_MoEArchitecture):
    """Residual sparse MoE: ``head(moe(x) + shortcut(x))``.

    ``shortcut`` is the identity when ``input_dim == model_dim``, otherwise a
    linear projection ``Dense(input_dim, model_dim)``.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int | None = None,
        num_experts: int = 4,
        hidden_dims=(128,),
        top_k: int = 2,
        model_dim: int | None = None,
        normalize_gates: bool | None = None,
        aux_loss_weight: float = 0.01,
        activation: str = "relu",
        dropout: float = 0.0,
        init: str = "he",
        strategy: str = "topk",
        dispatch: str = "sparse",
        loss=None,
        optimizer=None,
        lr: float = 1e-3,
        l1: float = 0.0,
        l2: float = 0.0,
        metrics=None,
        seed=None,
        name: str | None = None,
        expert_parallel=None,
    ):
        super().__init__(
            input_dim,
            output_dim=output_dim,
            num_experts=num_experts,
            hidden_dims=hidden_dims,
            top_k=top_k,
            model_dim=model_dim,
            normalize_gates=normalize_gates,
            aux_loss_weight=aux_loss_weight,
            activation=activation,
            dropout=dropout,
            init=init,
            strategy=strategy,
            dispatch=dispatch,
            loss=loss,
            optimizer=optimizer,
            lr=lr,
            l1=l1,
            l2=l2,
            metrics=metrics,
            seed=seed,
            name=name,
            expert_parallel=expert_parallel,
        )
        rng = get_rng(seed) if seed is not None else None
        if self.input_dim == self.model_dim:
            self.shortcut = None
        else:
            self.shortcut = Dense(self.input_dim, self.model_dim, init="xavier", rng=rng)
        self._seed_rngs(self, seed)

    def forward(self, x, training=None):
        arr = self._check_training_input(x, self.input_dim, type(self).__name__)
        training = self._resolve_training(training)
        h = self.moe(arr, training=training)
        skip = arr if self.shortcut is None else self.shortcut(arr, training=training)
        return self.head(h + skip, training=training)

    def backward(self, grad):
        g = self.head.backward(np.asarray(grad))
        g_in = self.moe.backward(g)
        g_skip = g if self.shortcut is None else self.shortcut.backward(g)
        return g_in + g_skip


class CNNMoE(Architecture):
    """CNN feature extractor followed by a sparse MoE block and classifier head.

    ``conv trunk -> Flatten -> Dense(model_dim) -> MoELayer(sparse top-k) -> Dense(num_classes)``.
    """

    default_loss = "cross_entropy"

    def __init__(
        self,
        input_shape=(28, 28, 1),
        num_classes: int = 10,
        conv_channels=(16, 32),
        kernel_size: int = 3,
        pool_size: int = 2,
        model_dim: int = 64,
        num_experts: int = 4,
        hidden_dims=(64,),
        top_k: int = 2,
        normalize_gates: bool | None = None,
        aux_loss_weight: float = 0.01,
        activation: str = "relu",
        dropout: float = 0.0,
        use_batchnorm: bool = True,
        init: str = "he",
        loss=None,
        optimizer=None,
        lr: float = 1e-3,
        l1: float = 0.0,
        l2: float = 0.0,
        metrics=None,
        seed=None,
        name: str | None = None,
    ):
        super().__init__(loss=None, optimizer=None, name=name)
        self.input_shape = validate_input_shape(input_shape)
        self.num_classes = check_positive_int(num_classes, "num_classes")
        self.conv_channels = resolve_dims(conv_channels, "conv_channels", allow_empty=False)
        kernel_size = check_positive_int(kernel_size, "kernel_size")
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        self.kernel_size = kernel_size
        self.pool_size = check_positive_int(pool_size, "pool_size")
        self.model_dim = check_positive_int(model_dim, "model_dim")
        self.num_experts = check_positive_int(num_experts, "num_experts")
        self.hidden_dims = resolve_dims(hidden_dims, "hidden_dims", allow_empty=True)
        self.top_k = check_positive_int(top_k, "top_k")
        self.aux_loss_weight = float(aux_loss_weight)
        if not np.isfinite(self.aux_loss_weight) or self.aux_loss_weight < 0.0:
            raise ValueError("aux_loss_weight must be non-negative and finite")
        self.activation = activation if isinstance(activation, str) else type(activation).__name__
        self.dropout = _check_dropout(dropout)
        self.use_batchnorm = bool(use_batchnorm)
        self.init = resolve_init_name(init)
        rng = get_rng(seed) if seed is not None else None
        children = np.random.SeedSequence(seed).spawn(2) if seed is not None else None

        conv_layers, flat, self.feature_shape = _build_conv_trunk(
            self.input_shape,
            self.conv_channels,
            self.kernel_size,
            self.pool_size,
            self.use_batchnorm,
            activation,
            rng,
        )
        self.conv = ModuleList(list(conv_layers) + [Flatten()])
        self.input_proj = Dense(flat, self.model_dim, init=self.init, rng=rng)
        self.moe = MoELayer(
            self.model_dim,
            self.model_dim,
            num_experts=self.num_experts,
            hidden_dims=self.hidden_dims,
            top_k=self.top_k,
            strategy="topk",
            dispatch="sparse",
            normalize_gates=normalize_gates,
            aux_loss_weight=self.aux_loss_weight,
            activation=activation,
            dropout=self.dropout,
            init=init,
            seed=None if children is None else children[0],
        )
        self.normalize_gates = self.moe.normalize_gates
        self.head = Dense(
            self.model_dim, self.num_classes, init="xavier", rng=rng,
            seed=None if children is None else children[1],
        )
        self._configure(loss=loss, optimizer=optimizer, lr=lr, l1=l1, l2=l2, metrics=metrics)
        self.metrics = metrics
        self._seed_rngs(self, seed)

    def forward(self, x, training=None):
        arr = np.asarray(x)
        if arr.ndim != 4 or tuple(arr.shape[1:]) != self.input_shape:
            raise ValueError(
                f"CNNMoE expects NHWC inputs of per-sample shape {self.input_shape}, got {arr.shape}"
            )
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        training = self._resolve_training(training)
        h = arr
        for layer in self.conv:
            h = layer(h, training=training)
        h = self.input_proj(h, training=training)
        h = self.moe(h, training=training)
        return self.head(h, training=training)

    def backward(self, grad):
        g = self.head.backward(np.asarray(grad))
        g = self.moe.backward(g)
        g = self.input_proj.backward(g)
        for layer in reversed(self.conv):
            g = layer.backward(g)
        return g

    def predict_classes(self, x, batch_size=None):
        return np.argmax(self.predict(x, batch_size=batch_size), axis=-1)

    def routing_stats(self) -> dict:
        return self.moe.routing_stats()

    def get_config(self):
        return {
            "input_shape": list(self.input_shape),
            "num_classes": self.num_classes,
            "conv_channels": list(self.conv_channels),
            "kernel_size": self.kernel_size,
            "pool_size": self.pool_size,
            "model_dim": self.model_dim,
            "num_experts": self.num_experts,
            "hidden_dims": list(self.hidden_dims),
            "top_k": self.top_k,
            "normalize_gates": self.normalize_gates,
            "aux_loss_weight": self.aux_loss_weight,
            "activation": self.activation,
            "dropout": self.dropout,
            "use_batchnorm": self.use_batchnorm,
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


__all__ = ["DenseMoE", "SparseMoE", "Top1MoE", "Top2MoE", "ResidualMoE", "CNNMoE"]

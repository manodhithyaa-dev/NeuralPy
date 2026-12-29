"""Convolutional architectures: BasicCNN, DeepCNN and CNNClassifier (channels-last)."""

from __future__ import annotations

import numpy as np

from ..core.initialization import resolve_init_name
from ..core.layer import ModuleList
from ..layers.activations import get_activation
from ..layers.batchnorm import BatchNorm
from ..layers.convolution import Conv2D
from ..layers.dense import Dense
from ..layers.dropout import Dropout
from ..layers.flatten import Flatten
from ..layers.pooling import MaxPool2D
from ..utils.random import get_rng
from ..utils.validation import check_positive_int, check_probability
from .base import (
    Architecture,
    activation_name,
    metrics_to_config,
    resolve_dims,
    validate_input_shape,
)


def _check_positive_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _build_conv_trunk(input_shape, conv_channels, kernel_size, pool_size, use_batchnorm, activation, rng):
    """Build conv/bn/activation/pool blocks; returns ``(layers, flat_dim, feature_shape)``."""
    h, w, c = input_shape
    layers = []
    in_c = c
    act = get_activation(activation)
    for out_c in conv_channels:
        layers.append(
            Conv2D(
                in_c,
                out_c,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                use_bias=not use_batchnorm,
                init="he",
                rng=rng,
            )
        )
        if use_batchnorm:
            layers.append(BatchNorm(out_c))
        if act is not None:
            layers.append(get_activation(activation))
        in_c = out_c
        if pool_size > 1:
            if h < pool_size or w < pool_size:
                raise ValueError(
                    f"pool_size={pool_size} shrinks a {h}x{w} feature map to zero; "
                    "use a smaller pool_size, fewer conv blocks or a larger input_shape"
                )
            h //= pool_size
            w //= pool_size
            layers.append(MaxPool2D(pool_size))
    return layers, h * w * in_c, (h, w, in_c)


class BasicCNN(Architecture):
    """Configurable CNN classifier for channels-last images ``(N, H, W, C)``.

    Architecture: repeated ``Conv2D -> [BatchNorm] -> activation -> MaxPool2D``
    blocks, :class:`Flatten`, optional dense hidden layers and a linear output
    layer with ``num_classes`` logits.

    Notes
    -----
    * ``input_shape`` is the per-sample image shape ``(height, width, channels)``.
      All inputs must have exactly this shape (after concatenation with the
      batch axis).
    * Conv2D uses ``"same"`` padding (``kernel_size // 2``) with odd
      ``kernel_size`` so spatial size is only changed by pooling.
    * Default loss is MSE; use :class:`CNNClassifier` (cross-entropy) or pass
      ``loss="cross_entropy"`` for classification.
    """

    default_loss = "mse"

    def __init__(
        self,
        input_shape=(28, 28, 1),
        num_classes: int = 10,
        conv_channels=(16, 32),
        kernel_size: int = 3,
        pool_size: int = 2,
        hidden_dims=(64,),
        activation: str = "relu",
        dropout: float = 0.0,
        use_batchnorm: bool = False,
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
        kernel_size = _check_positive_int(kernel_size, "kernel_size")
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd to preserve spatial size with same padding, got {kernel_size}")
        self.kernel_size = kernel_size
        self.pool_size = _check_positive_int(pool_size, "pool_size")
        self.hidden_dims = resolve_dims(hidden_dims, "hidden_dims", allow_empty=True)
        self.activation = activation_name(activation)
        dropout = check_probability(dropout, "dropout", allow_one=False)
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        self.dropout = dropout
        self.use_batchnorm = bool(use_batchnorm)
        self.init = resolve_init_name(init)
        rng = get_rng(seed) if seed is not None else None

        conv_layers, flat, self.feature_shape = _build_conv_trunk(
            self.input_shape,
            self.conv_channels,
            self.kernel_size,
            self.pool_size,
            self.use_batchnorm,
            activation,
            rng,
        )
        layers = list(conv_layers) + [Flatten()]
        prev = flat
        for width in self.hidden_dims:
            layers.append(Dense(prev, width, init=self.init, rng=rng))
            act = get_activation(activation)
            if act is not None:
                layers.append(act)
            if self.dropout > 0.0:
                layers.append(Dropout(self.dropout, rng=rng))
            prev = width
        layers.append(Dense(prev, self.num_classes, init="xavier", rng=rng))
        self.layers = ModuleList(layers)
        self._configure(loss=loss, optimizer=optimizer, lr=lr, l1=l1, l2=l2, metrics=metrics)
        self.metrics = metrics
        self._seed_rngs(self, seed)

    def forward(self, x, training=None):
        arr = np.asarray(x)
        if arr.ndim != 4:
            raise ValueError(
                f"{type(self).__name__} expects 4-D NHWC input (batch, H, W, C), got shape {arr.shape}"
            )
        if tuple(arr.shape[1:]) != self.input_shape:
            raise ValueError(
                f"{type(self).__name__} expects images of shape {self.input_shape}, got {tuple(arr.shape[1:])}"
            )
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        training = self._resolve_training(training)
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
            "input_shape": list(self.input_shape),
            "num_classes": self.num_classes,
            "conv_channels": list(self.conv_channels),
            "kernel_size": self.kernel_size,
            "pool_size": self.pool_size,
            "hidden_dims": list(self.hidden_dims),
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


class DeepCNN(BasicCNN):
    """Deeper CNN: three conv stages (32/64/128 by default) with BatchNorm and dropout."""

    def __init__(
        self,
        input_shape=(28, 28, 1),
        num_classes: int = 10,
        conv_channels=(32, 64, 128),
        kernel_size: int = 3,
        pool_size: int = 2,
        hidden_dims=(128,),
        activation: str = "relu",
        dropout: float = 0.2,
        use_batchnorm: bool = True,
        init: str = "he",
        **kwargs,
    ):
        super().__init__(
            input_shape=input_shape,
            num_classes=num_classes,
            conv_channels=conv_channels,
            kernel_size=kernel_size,
            pool_size=pool_size,
            hidden_dims=hidden_dims,
            activation=activation,
            dropout=dropout,
            use_batchnorm=use_batchnorm,
            init=init,
            **kwargs,
        )


class CNNClassifier(BasicCNN):
    """CNN classifier with cross-entropy loss (raw logits) and default BatchNorm."""

    default_loss = "cross_entropy"

    def __init__(
        self,
        input_shape=(28, 28, 1),
        num_classes: int = 10,
        conv_channels=(16, 32),
        kernel_size: int = 3,
        pool_size: int = 2,
        hidden_dims=(64,),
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
        super().__init__(
            input_shape=input_shape,
            num_classes=num_classes,
            conv_channels=conv_channels,
            kernel_size=kernel_size,
            pool_size=pool_size,
            hidden_dims=hidden_dims,
            activation=activation,
            dropout=dropout,
            use_batchnorm=use_batchnorm,
            init=init,
            loss=loss,
            optimizer=optimizer,
            lr=lr,
            l1=l1,
            l2=l2,
            metrics=metrics,
            seed=seed,
            name=name,
        )

    def predict_classes(self, x, batch_size=None):
        return np.argmax(self.predict(x, batch_size=batch_size), axis=-1)


__all__ = ["BasicCNN", "DeepCNN", "CNNClassifier", "_build_conv_trunk", "_check_positive_int"]

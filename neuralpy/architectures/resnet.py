"""Residual convolutional network (ResNet-style, channels-last)."""

from __future__ import annotations

import numpy as np

from ..core.initialization import resolve_init_name
from ..core.layer import Module, ModuleList
from ..layers.activations import ReLU, get_activation
from ..layers.batchnorm import BatchNorm
from ..layers.convolution import Conv2D
from ..layers.dense import Dense
from ..layers.dropout import Dropout
from ..layers.flatten import Flatten
from ..utils.random import get_rng
from ..utils.validation import check_positive_int, check_probability
from .base import (
    Architecture,
    activation_name,
    metrics_to_config,
    resolve_dims,
    validate_input_shape,
)


class ResidualConvBlock(Module):
    """Basic residual block for NHWC feature maps.

    ``y = relu(x + shortcut(x))`` where the main path is
    ``BN(Conv(relu(BN(Conv(x)))))`` (BatchNorm omitted when ``use_batchnorm``
    is false) and ``shortcut`` is identity when shape and stride are unchanged,
    otherwise a 1x1 convolution ``[+ BatchNorm]``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        activation: str = "relu",
        use_batchnorm: bool = True,
        rng=None,
        seed=None,
    ):
        super().__init__()
        self.in_channels = check_positive_int(in_channels, "in_channels")
        self.out_channels = check_positive_int(out_channels, "out_channels")
        self.kernel_size = check_positive_int(kernel_size, "kernel_size")
        self.stride = check_positive_int(stride, "stride")
        self.activation = activation_name(activation)
        self.use_batchnorm = bool(use_batchnorm)
        rng = get_rng(seed) if seed is not None else rng

        bias = not self.use_batchnorm
        self.conv1 = Conv2D(
            self.in_channels,
            self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.kernel_size // 2,
            use_bias=bias,
            init="he",
            rng=rng,
        )
        self.bn1 = BatchNorm(self.out_channels) if self.use_batchnorm else None
        self.act1 = get_activation(activation)
        self.conv2 = Conv2D(
            self.out_channels,
            self.out_channels,
            kernel_size=self.kernel_size,
            stride=1,
            padding=self.kernel_size // 2,
            use_bias=bias,
            init="he",
            rng=rng,
        )
        self.bn2 = BatchNorm(self.out_channels) if self.use_batchnorm else None
        self.relu = ReLU()
        if self.stride != 1 or self.in_channels != self.out_channels:
            proj_layers = [
                Conv2D(
                    self.in_channels,
                    self.out_channels,
                    kernel_size=1,
                    stride=self.stride,
                    padding=0,
                    use_bias=bias,
                    init="he",
                    rng=rng,
                )
            ]
            if self.use_batchnorm:
                proj_layers.append(BatchNorm(self.out_channels))
            self.shortcut = ModuleList(proj_layers)
        else:
            self.shortcut = None
        self._cache = None

    def forward(self, x, training=None):
        arr = np.asarray(x)
        if arr.ndim != 4:
            raise ValueError(f"ResidualConvBlock expects 4-D NHWC input, got shape {arr.shape}")
        if arr.shape[-1] != self.in_channels:
            raise ValueError(
                f"ResidualConvBlock expected {self.in_channels} channels, got {arr.shape[-1]}"
            )
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        training = self._resolve_training(training)
        h = self.conv1(arr, training=training)
        if self.bn1 is not None:
            h = self.bn1(h, training=training)
        if self.act1 is not None:
            h = self.act1(h, training=training)
        h = self.conv2(h, training=training)
        if self.bn2 is not None:
            h = self.bn2(h, training=training)
        out = self.relu(h + self._shortcut_forward(arr, training), training=training)
        self._cache = arr.shape
        return out

    def _shortcut_forward(self, x, training):
        if self.shortcut is None:
            return x
        s = x
        for layer in self.shortcut:
            s = layer(s, training=training)
        return s

    def _shortcut_backward(self, grad):
        if self.shortcut is None:
            return grad
        g = grad
        for layer in reversed(self.shortcut):
            g = layer.backward(g)
        return g

    def backward(self, grad):
        if self._cache is None:
            raise RuntimeError("ResidualConvBlock.backward called before forward")
        grad = np.asarray(grad)
        d = self.relu.backward(grad)
        d_skip = self._shortcut_backward(d)
        d_main = self.bn2.backward(d) if self.bn2 is not None else d
        d_main = self.conv2.backward(d_main)
        if self.act1 is not None:
            d_main = self.act1.backward(d_main)
        if self.bn1 is not None:
            d_main = self.bn1.backward(d_main)
        d_main = self.conv1.backward(d_main)
        self._cache = None
        return d_main + d_skip

    def get_config(self):
        return {
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "kernel_size": self.kernel_size,
            "stride": self.stride,
            "activation": self.activation,
            "use_batchnorm": self.use_batchnorm,
        }

    def extra_repr(self):
        return (
            f"in_channels={self.in_channels}, out_channels={self.out_channels}, "
            f"stride={self.stride}"
        )


class ResNetCNN(Architecture):
    """Residual CNN for channels-last images.

    Architecture: stem ``Conv(pad) -> [BN] -> activation``, one residual stage
    per entry of ``channels`` (each stage contains ``blocks_per_stage``
    :class:`ResidualConvBlock` s), :class:`Flatten`, optional dense hidden
    layers and a linear classifier head.

    When the channel width changes between stages (and ``downsample=True``)
    the first block of the new stage uses stride 2 to halve the spatial size;
    downsampling is skipped if the current feature map is already 1x1.  The
    shortcut path uses a 1x1 projection whenever the shape changes.

    Default loss is MSE; pass ``loss="cross_entropy"`` for classification.
    """

    default_loss = "mse"

    def __init__(
        self,
        input_shape=(28, 28, 1),
        num_classes: int = 10,
        channels=(16, 16, 32, 32),
        blocks_per_stage: int = 1,
        kernel_size: int = 3,
        downsample: bool = True,
        use_batchnorm: bool = True,
        hidden_dims=(64,),
        activation: str = "relu",
        dropout: float = 0.0,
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
        self.channels = resolve_dims(channels, "channels", allow_empty=False)
        self.blocks_per_stage = check_positive_int(blocks_per_stage, "blocks_per_stage")
        kernel_size = check_positive_int(kernel_size, "kernel_size")
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        self.kernel_size = kernel_size
        self.downsample = bool(downsample)
        self.use_batchnorm = bool(use_batchnorm)
        self.hidden_dims = resolve_dims(hidden_dims, "hidden_dims", allow_empty=True)
        self.activation = activation_name(activation)
        dropout = check_probability(dropout, "dropout", allow_one=False)
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        self.dropout = dropout
        self.init = resolve_init_name(init)
        rng = get_rng(seed) if seed is not None else None

        h, w, in_c = self.input_shape
        bias = not self.use_batchnorm
        stem = [
            Conv2D(
                in_c,
                self.channels[0],
                kernel_size=self.kernel_size,
                padding=self.kernel_size // 2,
                use_bias=bias,
                init="he",
                rng=rng,
            )
        ]
        if self.use_batchnorm:
            stem.append(BatchNorm(self.channels[0]))
        act = get_activation(activation)
        if act is not None:
            stem.append(get_activation(activation))
        self.stem = ModuleList(stem)

        stages = []
        prev_c = self.channels[0]
        for stage_idx, out_c in enumerate(self.channels):
            stage_blocks = []
            first_stride = 1
            if stage_idx > 0 and self.downsample and prev_c != out_c and h > 1 and w > 1:
                first_stride = 2
                h //= 2
                w //= 2
            for block_idx in range(self.blocks_per_stage):
                stride = first_stride if block_idx == 0 else 1
                stage_blocks.append(
                    ResidualConvBlock(
                        prev_c,
                        out_c,
                        kernel_size=self.kernel_size,
                        stride=stride,
                        activation=activation,
                        use_batchnorm=self.use_batchnorm,
                        rng=rng,
                    )
                )
                prev_c = out_c
            stages.append(ModuleList(stage_blocks))
        self.stages = ModuleList(stages)
        self.feature_shape = (h, w, prev_c)

        head = [Flatten()]
        prev_dim = h * w * prev_c
        for width in self.hidden_dims:
            head.append(Dense(prev_dim, width, init=self.init, rng=rng))
            act = get_activation(activation)
            if act is not None:
                head.append(act)
            if self.dropout > 0.0:
                head.append(Dropout(self.dropout, rng=rng))
            prev_dim = width
        head.append(Dense(prev_dim, self.num_classes, init="xavier", rng=rng))
        self.head = ModuleList(head)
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
        for layer in self.stem:
            out = layer(out, training=training)
        for stage in self.stages:
            for block in stage:
                out = block(out, training=training)
        for layer in self.head:
            out = layer(out, training=training)
        return out

    def backward(self, grad):
        g = np.asarray(grad)
        for layer in reversed(self.head):
            g = layer.backward(g)
        for stage in reversed(self.stages):
            for block in reversed(stage):
                g = block.backward(g)
        for layer in reversed(self.stem):
            g = layer.backward(g)
        return g

    def get_config(self):
        return {
            "input_shape": list(self.input_shape),
            "num_classes": self.num_classes,
            "channels": list(self.channels),
            "blocks_per_stage": self.blocks_per_stage,
            "kernel_size": self.kernel_size,
            "downsample": self.downsample,
            "use_batchnorm": self.use_batchnorm,
            "hidden_dims": list(self.hidden_dims),
            "activation": self.activation,
            "dropout": self.dropout,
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


__all__ = ["ResidualConvBlock", "ResNetCNN"]

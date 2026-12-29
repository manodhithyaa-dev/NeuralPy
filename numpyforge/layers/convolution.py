"""2-D convolution layer (channels-last / NHWC layout)."""

from __future__ import annotations

import numpy as np

from ..core.initialization import initialize_weights
from ..core.layer import Layer
from ..core.operations import conv2d_backward, conv2d_forward
from ..core.parameter import Parameter
from ..utils.random import get_rng
from ..utils.validation import check_positive_int


def _pair(value, name: str) -> tuple[int, int]:
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        v = int(value)
        return v, v
    if isinstance(value, (tuple, list)) and len(value) == 2:
        for entry in value:
            if isinstance(entry, (bool, np.bool_)) or not isinstance(entry, (int, np.integer)):
                raise TypeError(f"{name} entries must be integers, got {value!r}")
        return int(value[0]), int(value[1])
    raise TypeError(f"{name} must be an int or a pair of ints, got {value!r}")


class Conv2D(Layer):
    """2-D convolution with channels-last inputs ``(N, H, W, C)``.

    Weight shape is ``(kh, kw, in_channels // groups, out_channels)``.
    ``stride``, ``padding`` and ``dilation`` are square (single ints).

    Note: convolution is implemented with im2col (materializes patches), which
    is memory heavy for large feature maps but simple and exact.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size=3,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        use_bias: bool = True,
        init: str = "he",
        rng=None,
        seed=None,
    ):
        super().__init__()
        self.in_channels = check_positive_int(in_channels, "in_channels")
        self.out_channels = check_positive_int(out_channels, "out_channels")
        self.kernel_size = _pair(kernel_size, "kernel_size")
        self.stride = check_positive_int(stride, "stride")
        self.padding = check_positive_int(padding, "padding", allow_zero=True)
        self.dilation = check_positive_int(dilation, "dilation")
        self.groups = check_positive_int(groups, "groups")
        if self.kernel_size[0] <= 0 or self.kernel_size[1] <= 0:
            raise ValueError(f"kernel_size must be positive, got {self.kernel_size}")
        if self.in_channels % self.groups != 0:
            raise ValueError(f"in_channels ({self.in_channels}) must be divisible by groups ({self.groups})")
        if self.out_channels % self.groups != 0:
            raise ValueError(
                f"out_channels ({self.out_channels}) must be divisible by groups ({self.groups})"
            )
        self.use_bias = bool(use_bias)
        self.init = init
        rng = get_rng(seed) if seed is not None else rng
        cpg = self.in_channels // self.groups
        opg = self.out_channels // self.groups
        kh, kw = self.kernel_size
        w = initialize_weights(
            (kh, kw, cpg, self.out_channels),
            init=init,
            rng=rng,
            fan_in=kh * kw * cpg,
            fan_out=kh * kw * opg,
        )
        self.W = Parameter(w, name="W", decay=True)
        if self.use_bias:
            self.b = Parameter(np.zeros(self.out_channels), name="b", decay=False)
        else:
            self.b = None
        self._cache = None
        self._last_input_hw = None

    def forward(self, x, training=None):
        arr = np.asarray(x)
        if arr.ndim != 4:
            raise ValueError(f"Conv2D expects a 4-D NHWC input, got shape {arr.shape}")
        if arr.shape[-1] != self.in_channels:
            raise ValueError(
                f"Conv2D expected {self.in_channels} input channels, got input shape {arr.shape}"
            )
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        out, cache = conv2d_forward(
            arr,
            self.W.data,
            None if self.b is None else self.b.data,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )
        self._cache = cache
        self._last_input_hw = arr.shape[1:3]
        return out

    def backward(self, grad):
        if self._cache is None:
            raise RuntimeError("Conv2D.backward called before forward")
        dx, dw, db = conv2d_backward(np.asarray(grad), self._cache)
        self.W.grad += dw
        if self.b is not None:
            self.b.grad += db
        self._cache = None
        return dx

    def get_config(self):
        return {
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "kernel_size": list(self.kernel_size),
            "stride": self.stride,
            "padding": self.padding,
            "dilation": self.dilation,
            "groups": self.groups,
            "use_bias": self.use_bias,
            "init": self.init,
        }

    def extra_repr(self):
        return (
            f"{self.in_channels}->{self.out_channels}, kernel_size={self.kernel_size}, "
            f"stride={self.stride}, padding={self.padding}, groups={self.groups}"
        )


__all__ = ["Conv2D"]

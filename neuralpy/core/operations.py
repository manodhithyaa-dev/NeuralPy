"""Numerically stable core operations (activations and convolution helpers)."""

from __future__ import annotations

import numpy as np


# ------------------------------------------------------------------ activations
def sigmoid(x):
    """Overflow-safe logistic sigmoid."""
    arr = np.asarray(x)
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)
    scalar = arr.ndim == 0
    if scalar:
        arr = arr.reshape(1)
    dtype = np.result_type(arr, np.float64)
    # Use exp(-|x|) so the exponential argument is never positive; this keeps
    # the same branch formulas as the piecewise definition without fancy
    # indexing copies of the positive/negative halves.  Cache-sized row chunks
    # keep the intermediate arrays resident in cache.
    chunk = max(4096, (1 << 19) // max(1, arr.dtype.itemsize))
    if arr.flags.c_contiguous and arr.size > chunk:
        out = np.empty(arr.shape, dtype=dtype)
        af = arr.reshape(-1)
        of = out.reshape(-1)
        size = arr.size
        tmp = np.empty(min(chunk, size), dtype=arr.dtype)
        den = np.empty(min(chunk, size), dtype=arr.dtype)
        for start in range(0, size, chunk):
            stop = min(start + chunk, size)
            n = stop - start
            tc = tmp[:n]
            dc = den[:n]
            ac = af[start:stop]
            pos = ac >= 0
            np.abs(ac, out=tc)
            np.negative(tc, out=tc)
            np.exp(tc, out=tc)
            np.add(tc, 1.0, out=dc)
            np.divide(tc, dc, out=tc)
            if pos.any():
                tc[pos] = 1.0 / dc[pos]
            of[start:stop] = tc
        return out.reshape(()) if scalar else out
    pos = arr >= 0
    ex = np.abs(arr)
    np.negative(ex, out=ex)
    np.exp(ex, out=ex)
    den = ex + 1.0
    np.divide(ex, den, out=ex)
    if pos.any():
        ex[pos] = 1.0 / den[pos]
    if ex.dtype != dtype:
        ex = ex.astype(dtype)
    return ex.reshape(()) if scalar else ex


def softmax(x, axis: int = -1):
    """Numerically stable softmax along ``axis``.

    Rows whose maximum is ``-inf`` (i.e. every entry is ``-inf``) are defined
    as all zeros rather than ``NaN``.  This lets fully-masked score rows be
    handled without special-casing at the call site.  Rows containing ``NaN``
    or ``+inf`` propagate ``NaN`` to the whole row.  Floating-point inputs
    keep their dtype (non-floating inputs become ``float64``); extremely wide
    finite rows saturate shifted values to ``-inf`` without overflow warnings.
    """
    x = np.asarray(x)
    if not np.issubdtype(x.dtype, np.floating):
        x = x.astype(np.float64)
    row_max = np.max(x, axis=axis, keepdims=True)
    # NaN and +inf both propagate into the slice maximum, so checking the
    # (much smaller) maxima detects every poisoned slice without allocating
    # two full-size boolean masks on the common finite path.
    if not (np.isnan(row_max).any() or np.isposinf(row_max).any()):
        # Fast common path: no NaN/+inf poisoning, so no safe input copy or
        # final mask is needed.  The shifted buffer is reused in place for
        # exp and then the normalized probabilities.
        # A -inf maximum means the whole slice is -inf: shift by 0 so that
        # exp(-inf) == 0 and the slice normalises to all zeros.
        safe_max = np.where(np.isfinite(row_max), row_max, np.zeros_like(row_max))
        with np.errstate(over="ignore"):
            out = x - safe_max
        np.exp(out, out=out)
        denom = np.sum(out, axis=axis, keepdims=True)
        np.divide(out, denom, out=out, where=denom > 0)
        return out
    poison = np.any(np.isnan(x) | np.isposinf(x), axis=axis, keepdims=True)
    safe_x = np.where(poison, np.zeros_like(x), x)
    row_max = np.max(safe_x, axis=axis, keepdims=True)
    safe_max = np.where(np.isfinite(row_max), row_max, np.zeros_like(row_max))
    with np.errstate(over="ignore"):
        shifted = safe_x - safe_max
    e = np.exp(shifted)
    denom = np.sum(e, axis=axis, keepdims=True)
    out = np.divide(e, denom, out=np.zeros_like(e), where=denom > 0)
    return np.where(poison, np.array(np.nan, dtype=out.dtype), out)


def log_softmax(x, axis: int = -1):
    """Numerically stable log-softmax along ``axis``.

    All-``-inf`` rows return ``-inf`` (not ``NaN``).  Rows containing ``NaN``
    or ``+inf`` propagate ``NaN`` to the whole row.  Floating-point inputs
    keep their dtype (non-floating inputs become ``float64``); extremely wide
    finite rows saturate shifted values to ``-inf`` without overflow warnings.
    """
    x = np.asarray(x)
    if not np.issubdtype(x.dtype, np.floating):
        x = x.astype(np.float64)
    row_max = np.max(x, axis=axis, keepdims=True)
    if not (np.isnan(row_max).any() or np.isposinf(row_max).any()):
        # Fast common path: reuse one output buffer for shifted logits,
        # exponentials (for the denominator) and finally the log-softmax
        # result.  This avoids several full-size temporary arrays.
        safe_max = np.where(np.isfinite(row_max), row_max, np.zeros_like(row_max))
        with np.errstate(over="ignore"):
            out = x - safe_max
        np.exp(out, out=out)
        denom = np.sum(out, axis=axis, keepdims=True)
        log_denom = np.log(np.where(denom > 0, denom, 1.0))
        with np.errstate(over="ignore"):
            np.subtract(x, safe_max, out=out)
        out -= log_denom
        return out
    poison = np.any(np.isnan(x) | np.isposinf(x), axis=axis, keepdims=True)
    safe_x = np.where(poison, np.zeros_like(x), x)
    row_max = np.max(safe_x, axis=axis, keepdims=True)
    safe_max = np.where(np.isfinite(row_max), row_max, np.zeros_like(row_max))
    with np.errstate(over="ignore"):
        shifted = safe_x - safe_max
    denom = np.sum(np.exp(shifted), axis=axis, keepdims=True)
    log_denom = np.log(np.where(denom > 0, denom, 1.0))
    out = shifted - log_denom
    out = np.where(denom > 0, out, np.array(-np.inf, dtype=out.dtype))
    return np.where(poison, np.array(np.nan, dtype=out.dtype), out)


def one_hot(labels, num_classes: int):
    """Convert integer class labels to a float one-hot matrix."""
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError(f"labels must be 1-D, got shape {labels.shape}")
    if not np.issubdtype(labels.dtype, np.integer):
        if np.all(np.equal(np.mod(labels, 1), 0)):
            labels = labels.astype(np.int64)
        else:
            raise TypeError("labels must contain integers")
    if labels.size and (labels.min() < 0 or labels.max() >= num_classes):
        raise ValueError(f"labels must be in [0, {num_classes}), got range [{labels.min()}, {labels.max()}]")
    out = np.zeros((labels.shape[0], num_classes), dtype=np.float64)
    out[np.arange(labels.shape[0]), labels] = 1.0
    return out


# ------------------------------------------------------------------- im2col
def im2col(x_padded, kh: int, kw: int, stride: int, dilation: int, out_h: int, out_w: int):
    """Extract convolution patches from a padded NHWC input.

    Returns an array of shape ``(N, out_h, out_w, kh * kw * C)``.
    """
    n, _, _, c = x_padded.shape
    cols = np.empty((n, out_h, out_w, kh, kw, c), dtype=x_padded.dtype)
    for i in range(kh):
        for j in range(kw):
            cols[:, :, :, i, j, :] = x_padded[
                :, i * dilation : i * dilation + out_h * stride : stride,
                j * dilation : j * dilation + out_w * stride : stride, :
            ]
    return cols.reshape(n, out_h, out_w, kh * kw * c)


def col2im(cols, x_shape, kh: int, kw: int, stride: int, dilation: int, padding: int, out_h: int, out_w: int):
    """Adjoint of :func:`im2col`: scatter-add patches back into a padded input."""
    n, h, w, c = x_shape
    hp, wp = h + 2 * padding, w + 2 * padding
    cols = cols.reshape(n, out_h, out_w, kh, kw, c)
    dx_padded = np.zeros((n, hp, wp, c), dtype=cols.dtype)
    for i in range(kh):
        h0 = i * dilation
        for j in range(kw):
            w0 = j * dilation
            dx_padded[:, h0 : h0 + out_h * stride : stride, w0 : w0 + out_w * stride : stride, :] += cols[
                :, :, :, i, j, :
            ]
    return dx_padded


def conv_output_size(size: int, kernel: int, stride: int = 1, padding: int = 0, dilation: int = 1) -> int:
    effective = dilation * (kernel - 1) + 1
    out = (size + 2 * padding - effective) // stride + 1
    if out <= 0:
        raise ValueError(
            f"convolution kernel (effective size {effective}) does not fit input of size {size} "
            f"with padding={padding}, stride={stride}"
        )
    return out


def conv2d_forward(x, weight, bias=None, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1):
    """Channels-last 2-D convolution forward pass.

    ``x``: ``(N, H, W, C)``; ``weight``: ``(kh, kw, C // groups, out_channels)``;
    ``bias``: ``(out_channels,)`` or ``None``.
    Returns ``(out, cache)``.
    """
    if x.ndim != 4:
        raise ValueError(f"Conv2D expects a 4-D NHWC input, got shape {x.shape}")
    if weight.ndim != 4:
        raise ValueError(f"Conv2D weight must be 4-D, got shape {weight.shape}")
    n, h, w, c = x.shape
    kh, kw, c_per_group, out_channels = weight.shape
    if groups < 1:
        raise ValueError(f"groups must be >= 1, got {groups}")
    if c != c_per_group * groups:
        raise ValueError(
            f"input has {c} channels but kernel expects {c_per_group} * {groups} = {c_per_group * groups}"
        )
    if out_channels % groups != 0:
        raise ValueError(f"out_channels ({out_channels}) must be divisible by groups ({groups})")
    out_per_group = out_channels // groups
    out_h = conv_output_size(h, kh, stride, padding, dilation)
    out_w = conv_output_size(w, kw, stride, padding, dilation)

    if padding > 0:
        x_padded = np.pad(x, ((0, 0), (padding, padding), (padding, padding), (0, 0)), mode="constant")
    else:
        x_padded = x
    out = np.empty((n, out_h, out_w, out_channels), dtype=np.result_type(x, weight, np.float64))
    weight_2d = weight.reshape(kh * kw * c_per_group, out_channels)
    group_cols = []
    flat_out = out.reshape(n * out_h * out_w, out_channels)
    for g in range(groups):
        cs, ce = g * c_per_group, (g + 1) * c_per_group
        cols_g = im2col(x_padded[..., cs:ce], kh, kw, stride, dilation, out_h, out_w)
        group_cols.append(cols_g)
        o_slice = slice(g * out_per_group, (g + 1) * out_per_group)
        flat_out[:, o_slice] = np.dot(cols_g.reshape(-1, kh * kw * c_per_group), weight_2d[:, o_slice])
    if bias is not None:
        flat_out += bias
    cache = {
        "x_shape": x.shape,
        "weight": weight,
        "bias": bias,
        "stride": stride,
        "padding": padding,
        "dilation": dilation,
        "groups": groups,
        "out_h": out_h,
        "out_w": out_w,
        "cols": group_cols,
    }
    return out, cache


def conv2d_backward(grad, cache):
    """Backward pass for :func:`conv2d_forward`. Returns ``(dx, dweight, dbias)``."""
    n, h, w, c = cache["x_shape"]
    kh, kw, c_per_group, out_channels = cache["weight"].shape
    groups = cache["groups"]
    stride, padding, dilation = cache["stride"], cache["padding"], cache["dilation"]
    out_h, out_w = cache["out_h"], cache["out_w"]
    out_per_group = out_channels // groups
    if grad.shape != (n, out_h, out_w, out_channels):
        raise ValueError(f"upstream gradient must have shape {(n, out_h, out_w, out_channels)}, got {grad.shape}")
    g2d = grad.reshape(n * out_h * out_w, out_channels)
    weight_2d = cache["weight"].reshape(kh * kw * c_per_group, out_channels)
    dweight = np.zeros_like(cache["weight"], dtype=np.result_type(grad, cache["weight"], np.float64))
    dweight_2d = dweight.reshape(kh * kw * c_per_group, out_channels)
    dx_padded = np.zeros((n, h + 2 * padding, w + 2 * padding, c), dtype=dweight.dtype)
    for g in range(groups):
        o_slice = slice(g * out_per_group, (g + 1) * out_per_group)
        cs, ce = g * c_per_group, (g + 1) * c_per_group
        cols_g = cache["cols"][g]
        g_out = g2d[:, o_slice]
        dweight_2d[:, o_slice] = np.dot(cols_g.reshape(-1, kh * kw * c_per_group).T, g_out)
        dcols = np.dot(g_out, weight_2d[:, o_slice].T)
        dx_padded[..., cs:ce] = col2im(dcols, (n, h, w, c_per_group), kh, kw, stride, dilation, padding, out_h, out_w)
    dx = dx_padded[:, padding : padding + h, padding : padding + w, :] if padding > 0 else dx_padded
    dbias = g2d.sum(axis=0) if cache["bias"] is not None else None
    return dx, dweight, dbias


__all__ = [
    "sigmoid",
    "softmax",
    "log_softmax",
    "one_hot",
    "im2col",
    "col2im",
    "conv_output_size",
    "conv2d_forward",
    "conv2d_backward",
]

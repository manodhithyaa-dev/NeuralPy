"""Weight initialization strategies.

All functions accept an optional :class:`numpy.random.Generator` so that
initialization is deterministic and independent of NumPy's global state.
"""

from __future__ import annotations

import numpy as np

from ..utils.random import get_global_rng

_ALIASES = {
    "he": "he_normal",
    "he_normal": "he_normal",
    "kaiming": "he_normal",
    "kaiming_normal": "he_normal",
    "he_uniform": "he_uniform",
    "kaiming_uniform": "he_uniform",
    "xavier": "xavier_normal",
    "xavier_normal": "xavier_normal",
    "glorot": "xavier_normal",
    "glorot_normal": "xavier_normal",
    "xavier_uniform": "xavier_uniform",
    "glorot_uniform": "xavier_uniform",
    "lecun": "lecun_normal",
    "lecun_normal": "lecun_normal",
    "lecun_uniform": "lecun_uniform",
    "orthogonal": "orthogonal",
    "zeros": "zeros",
    "zero": "zeros",
    "ones": "ones",
    "one": "ones",
    "constant": "constant",
    "const": "constant",
    "normal": "normal",
    "gaussian": "normal",
    "uniform": "uniform",
}

KNOWN_INITS = tuple(sorted(set(_ALIASES.values()) | set(_ALIASES)))


def _rng(rng):
    return get_global_rng() if rng is None else rng


def compute_fans(shape, fan_in=None, fan_out=None):
    """Infer ``(fan_in, fan_out)`` from a weight shape.

    For 2-D dense kernels the shape is ``(fan_in, fan_out)``.  For
    convolution kernels (``ndim >= 3``, channels-last layout
    ``(kh, kw, in/groups, out)``) ``fan_in = prod(shape[:-1])`` and
    ``fan_out = shape[-1] * prod(shape[:-1]) / shape[-2]``.
    """
    shape = tuple(int(s) for s in shape)
    if fan_in is not None and fan_out is not None:
        return int(fan_in), int(fan_out)
    if len(shape) == 1:
        return shape[0], shape[0]
    if len(shape) == 2:
        return shape[0], shape[1]
    receptive = int(np.prod(shape[:-1]))
    out_channels = shape[-1]
    in_per_group = shape[-2]
    fan_in = receptive
    fan_out = receptive * out_channels / max(in_per_group, 1)
    return int(fan_in), int(fan_out)


def resolve_init_name(init: str) -> str:
    if not isinstance(init, str):
        raise TypeError(f"init must be a string, got {type(init).__name__}")
    key = init.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in _ALIASES:
        raise ValueError(f"Unknown initialization '{init}'. Supported: {', '.join(KNOWN_INITS)}")
    return _ALIASES[key]


def xavier_normal(shape, rng=None, fan_in=None, fan_out=None, gain=1.0):
    fan_in, fan_out = compute_fans(shape, fan_in, fan_out)
    std = gain * np.sqrt(2.0 / (fan_in + fan_out))
    return _rng(rng).normal(0.0, std, size=shape)


def xavier_uniform(shape, rng=None, fan_in=None, fan_out=None, gain=1.0):
    fan_in, fan_out = compute_fans(shape, fan_in, fan_out)
    limit = gain * np.sqrt(6.0 / (fan_in + fan_out))
    return _rng(rng).uniform(-limit, limit, size=shape)


def he_normal(shape, rng=None, fan_in=None, fan_out=None, gain=1.0):
    fan_in, _ = compute_fans(shape, fan_in, fan_out)
    std = gain * np.sqrt(2.0 / fan_in)
    return _rng(rng).normal(0.0, std, size=shape)


def he_uniform(shape, rng=None, fan_in=None, fan_out=None, gain=1.0):
    fan_in, _ = compute_fans(shape, fan_in, fan_out)
    limit = gain * np.sqrt(6.0 / fan_in)
    return _rng(rng).uniform(-limit, limit, size=shape)


def lecun_normal(shape, rng=None, fan_in=None, fan_out=None, gain=1.0):
    fan_in, _ = compute_fans(shape, fan_in, fan_out)
    std = gain * np.sqrt(1.0 / fan_in)
    return _rng(rng).normal(0.0, std, size=shape)


def lecun_uniform(shape, rng=None, fan_in=None, fan_out=None, gain=1.0):
    fan_in, _ = compute_fans(shape, fan_in, fan_out)
    limit = gain * np.sqrt(3.0 / fan_in)
    return _rng(rng).uniform(-limit, limit, size=shape)


def orthogonal(shape, rng=None, gain=1.0, fan_in=None, fan_out=None):
    """Orthogonal initialization (Saxe et al., 2014).

    The first axis is treated as the "neuron" axis and the remaining axes
    are flattened: for a dense kernel ``(fan_in, fan_out)`` rows are output
    neurons and columns are inputs.  For conv kernels the rows are output
    channels.
    """
    shape = tuple(int(s) for s in shape)
    if len(shape) < 2:
        raise ValueError(f"orthogonal initialization requires at least 2 dimensions, got {shape}")
    rng = _rng(rng)
    rows = shape[0]
    cols = int(np.prod(shape[1:]))
    flat = rng.normal(0.0, 1.0, size=(rows, cols))
    if rows < cols:
        flat = flat.T
    q, r = np.linalg.qr(flat)
    diag = np.sign(np.diag(r))
    diag[diag == 0] = 1.0
    q = q * diag
    if rows < cols:
        q = q.T
    q = q * gain
    return q.reshape(shape)


def zeros(shape, rng=None, fan_in=None, fan_out=None, gain=1.0):
    return np.zeros(shape, dtype=np.float64)


def ones(shape, rng=None, fan_in=None, fan_out=None, gain=1.0):
    return np.ones(shape, dtype=np.float64)


def constant(shape, value=0.0, rng=None, fan_in=None, fan_out=None, gain=1.0):
    return np.full(shape, float(value), dtype=np.float64)


def normal(shape, rng=None, std=0.01, mean=0.0, gain=1.0, fan_in=None, fan_out=None):
    return _rng(rng).normal(mean, std * gain, size=shape)


def uniform(shape, rng=None, limit=0.05, gain=1.0, fan_in=None, fan_out=None):
    limit = limit * gain
    return _rng(rng).uniform(-limit, limit, size=shape)


def initialize_weights(
    shape,
    init: str = "he",
    rng=None,
    fan_in=None,
    fan_out=None,
    gain: float = 1.0,
    scale=None,
    value=None,
):
    """Create an initialized weight array.

    Parameters
    ----------
    shape : tuple of int
        Shape of the weight array.
    init : str
        One of ``he``/``he_normal``, ``he_uniform``, ``xavier``/``xavier_normal``,
        ``xavier_uniform``, ``lecun``/``lecun_normal``, ``lecun_uniform``,
        ``orthogonal``, ``zeros``, ``ones``, ``constant``, ``normal``,
        ``uniform``.  ``glorot`` and ``kaiming`` aliases are accepted.
    scale : float, optional
        Standard deviation for ``normal`` (default 0.01), half-width for
        ``uniform`` (default 0.05).
    value : float, optional
        Fill value for ``constant`` (default 0.0).
    """
    name = resolve_init_name(init)
    shape = tuple(int(s) for s in shape)
    kwargs = dict(rng=rng, fan_in=fan_in, fan_out=fan_out, gain=gain)
    if name == "he_normal":
        return he_normal(shape, **kwargs)
    if name == "he_uniform":
        return he_uniform(shape, **kwargs)
    if name == "xavier_normal":
        return xavier_normal(shape, **kwargs)
    if name == "xavier_uniform":
        return xavier_uniform(shape, **kwargs)
    if name == "lecun_normal":
        return lecun_normal(shape, **kwargs)
    if name == "lecun_uniform":
        return lecun_uniform(shape, **kwargs)
    if name == "orthogonal":
        return orthogonal(shape, rng=rng, gain=gain)
    if name == "zeros":
        return zeros(shape)
    if name == "ones":
        return ones(shape)
    if name == "constant":
        return constant(shape, 0.0 if value is None else value)
    if name == "normal":
        return normal(shape, rng=rng, std=0.01 if scale is None else scale, gain=gain)
    if name == "uniform":
        return uniform(shape, rng=rng, limit=0.05 if scale is None else scale, gain=gain)
    raise ValueError(f"Unsupported initialization: {init}")  # pragma: no cover


__all__ = [
    "KNOWN_INITS",
    "compute_fans",
    "resolve_init_name",
    "initialize_weights",
    "xavier_normal",
    "xavier_uniform",
    "he_normal",
    "he_uniform",
    "lecun_normal",
    "lecun_uniform",
    "orthogonal",
    "zeros",
    "ones",
    "constant",
    "normal",
    "uniform",
]

"""Weight-only affine quantization utilities (fake quantization for evaluation).

Scope and honesty
-----------------
This module implements **weight-only dynamic affine quantization** of model
weights for *evaluation/simulation* purposes:

* :func:`quantize_tensor` performs real rounding to ``bits``-bit integers and
  returns the dequantized values plus the quantization parameters.
* :func:`quantize_model` and :func:`fake_quantize_parameter` overwrite model
  weights with their dequantized values (stored in the original float dtype).
  This is *fake quantization*: it lets you measure accuracy loss of quantized
  weights with the standard float NumPy kernels.
* **No** int8 storage layout, packed integer kernels, or runtime speedup is
  implemented.  :func:`estimate_quantized_size` reports the *theoretical*
  packed weight size for planning; actual arrays in memory remain float.
* Quantization-aware training is not implemented.  To fine-tune after
  quantization, call :func:`quantize_model` on a copy, then train (the
  dequantized weights are ordinary float parameters).
"""

from __future__ import annotations

import numpy as np

from ..core.parameter import Parameter


def _check_bits(bits) -> int:
    if isinstance(bits, (bool, np.bool_)) or not isinstance(bits, (int, np.integer)):
        raise TypeError(f"bits must be an integer, got {bits!r}")
    bits = int(bits)
    if bits < 2 or bits > 16:
        raise ValueError(f"bits must be in [2, 16], got {bits}")
    return bits


def _check_bool(value, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool")
    return bool(value)


def _reduce_axes(ndim: int, axis):
    if axis is None:
        return None, None
    if isinstance(axis, (bool, np.bool_)) or not isinstance(axis, (int, np.integer)):
        raise TypeError(f"axis must be an integer or None, got {axis!r}")
    axis = int(axis)
    if not -ndim <= axis < ndim:
        raise ValueError(f"axis={axis} is out of range for a {ndim}-D array")
    axis %= ndim
    return axis, tuple(i for i in range(ndim) if i != axis)


def dequantize(q, scale, zero_point=None) -> np.ndarray:
    """Reconstruct float values from integer codes and quantization parameters."""
    codes = np.asarray(q, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)
    if zero_point is None:
        return codes * scale
    return (codes - np.asarray(zero_point, dtype=np.float64)) * scale


def quantize_tensor(values, bits: int = 8, axis: int | None = None, symmetric: bool = False) -> tuple[np.ndarray, dict]:
    """Affine-quantize an array and return ``(dequantized, meta)``.

    Parameters
    ----------
    values : array_like
        Float values to quantize.
    bits : int
        Bit width in ``[2, 16]`` (8 is the typical choice).
    axis : int, optional
        ``None`` = per-tensor quantization (one scale/zero-point).
        Integer = per-channel quantization along that axis (e.g. ``-1`` for
        the output channels of Dense/Conv weights), with independent
        parameters for every slice along ``axis``.
    symmetric : bool
        If ``True`` use signed symmetric quantization around zero
        (``zero_point == 0``, range ``[-(2^(b-1)-1), +(2^(b-1)-1)]``).
        Otherwise use unsigned asymmetric quantization whose range always
        includes zero (so zero maps exactly to its integer code).

    Returns
    -------
    dequantized : np.ndarray
        float64 reconstruction.
    meta : dict
        ``scale`` and ``zero_point`` (broadcastable arrays, kept with reduced
        dimensions set to 1), ``q`` (integer codes), ``bits``, ``axis``,
        ``symmetric``, ``qmin``, ``qmax``, and reconstruction error stats
        (float64 inputs).
    """
    bits = _check_bits(bits)
    symmetric = _check_bool(symmetric, "symmetric")
    data = np.asarray(values, dtype=np.float64)
    if data.ndim == 0:
        data = data.reshape(1)
    if data.size == 0:
        raise ValueError("quantize_tensor requires a non-empty array")
    axis, reduce_axes = _reduce_axes(data.ndim, axis)
    if axis is None and not symmetric:
        # per-tensor asymmetric
        pass

    if symmetric:
        qmax = (1 << (bits - 1)) - 1
        qmin = -qmax
        if reduce_axes is None:
            amax = np.max(np.abs(data))
            amax = np.asarray(amax)
        else:
            amax = np.max(np.abs(data), axis=reduce_axes, keepdims=True)
        scale = np.where(amax > 0, amax / qmax, 1.0).astype(np.float64)
        zero_point = np.zeros_like(scale, dtype=np.int64)
        q = np.clip(np.rint(data / scale), qmin, qmax)
    else:
        qmax = (1 << bits) - 1
        qmin = 0
        if reduce_axes is None:
            vmin = min(float(np.min(data)), 0.0)
            vmax = max(float(np.max(data)), 0.0)
            spread = vmax - vmin
            scale = np.asarray(spread / qmax if spread > 0 else 1.0, dtype=np.float64)
            zero_point = np.asarray(
                np.clip(np.rint(-vmin / scale), 0, qmax) if spread > 0 else 0.0,
                dtype=np.int64,
            )
        else:
            vmin = np.minimum(np.min(data, axis=reduce_axes, keepdims=True), 0.0)
            vmax = np.maximum(np.max(data, axis=reduce_axes, keepdims=True), 0.0)
            spread = vmax - vmin
            scale = np.where(spread > 0, spread / qmax, 1.0).astype(np.float64)
            zero_point = np.where(
                spread > 0, np.clip(np.rint(-vmin / scale), 0, qmax), 0
            ).astype(np.int64)
        q = np.clip(np.rint(data / scale + zero_point), qmin, qmax)

    if bits == 8:
        q_dtype = np.int8 if symmetric else np.uint8
    else:
        q_dtype = np.int32
    q_cast = q.astype(q_dtype)
    deq = dequantize(q_cast, scale, zero_point).astype(np.float64)
    error = deq - data
    meta = {
        "q": q_cast,
        "scale": scale,
        "zero_point": zero_point,
        "bits": bits,
        "axis": axis,
        "symmetric": bool(symmetric),
        "qmin": int(qmin),
        "qmax": int(qmax),
        "max_abs_error": float(np.max(np.abs(error))) if error.size else 0.0,
        "mean_abs_error": float(np.mean(np.abs(error))) if error.size else 0.0,
        "rmse": float(np.sqrt(np.mean(error * error))) if error.size else 0.0,
    }
    return deq, meta


def fake_quantize_parameter(param: Parameter, bits: int = 8, axis: int | None = None, symmetric: bool = False) -> dict:
    """Fake-quantize a parameter in place (stores dequantized values in its float dtype)."""
    if not isinstance(param, Parameter):
        raise TypeError(f"fake_quantize_parameter expects a Parameter, got {type(param).__name__}")
    deq, meta = quantize_tensor(param.data, bits=bits, axis=axis, symmetric=symmetric)
    param.data[...] = deq.reshape(param.shape).astype(param.dtype, copy=False)
    if param.mask is not None:
        param.apply_mask()
    meta = {k: v for k, v in meta.items() if k != "q"}
    meta["shape"] = tuple(param.shape)
    return meta


def _target_weights(model, include_bias: bool = False):
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 or include_bias:
            yield name, p


def quantize_model(
    model,
    bits: int = 8,
    per_channel: bool = True,
    symmetric: bool = False,
    include_bias: bool = False,
) -> dict:
    """Fake-quantize all weight parameters (``ndim >= 2``) of a model in place.

    Weights are replaced by their dequantized values (stored as floats), so
    the model's memory footprint does **not** shrink and inference speed does
    not change; only the numerical effect of weight quantization is
    simulated.  Per-channel mode uses one scale per output unit (last axis,
    channel ``-1``) which is appropriate for Dense, Conv2D and Embedding
    weights.  Returns an error/size report; a copy is stored in
    ``model._quantization``.
    """
    bits = _check_bits(bits)
    per_channel = _check_bool(per_channel, "per_channel")
    symmetric = _check_bool(symmetric, "symmetric")
    include_bias = _check_bool(include_bias, "include_bias")
    params_report = {}
    float_bytes = 0
    packed_weight_bytes = 0
    overhead_bytes = 0
    weight_count = 0
    total_max_abs = 0.0
    total_sq_error = 0.0
    total_abs_error = 0.0
    total_elements = 0
    for name, p in _target_weights(model, include_bias=include_bias):
        axis = -1 if (per_channel and p.ndim >= 2) else None
        meta = fake_quantize_parameter(p, bits=bits, axis=axis, symmetric=symmetric)
        params_report[name] = meta
        size = int(p.size)
        weight_count += 1
        float_bytes += size * p.data.dtype.itemsize
        packed_weight_bytes += size * ((bits + 7) // 8)
        units = int(p.shape[-1]) if axis is not None else 1
        # Assumption for packed runtimes: float32 scale + int32 zero point
        # (symmetric quantization needs no zero-point storage).
        overhead_bytes += units * 4 + (0 if symmetric else units * 4)
        total_max_abs = max(total_max_abs, meta["max_abs_error"])
        total_sq_error += (meta["rmse"] ** 2) * size
        total_abs_error += meta["mean_abs_error"] * size
        total_elements += size
    if weight_count == 0:
        raise ValueError("No weight parameters (ndim >= 2) found to quantize")
    total_quantized = packed_weight_bytes + overhead_bytes
    report = {
        "bits": bits,
        "per_channel": per_channel,
        "symmetric": symmetric,
        "quantized_parameters": sorted(params_report),
        "num_parameters": weight_count,
        "elements": total_elements,
        "float_weight_bytes": int(float_bytes),
        "packed_weight_bytes": int(packed_weight_bytes),
        "overhead_bytes": int(overhead_bytes),
        "estimated_quantized_bytes": int(total_quantized),
        "estimated_compression_ratio": float(float_bytes / total_quantized) if total_quantized else None,
        "max_abs_error": float(total_max_abs),
        "mean_abs_error": float(total_abs_error / total_elements) if total_elements else 0.0,
        "rmse": float(np.sqrt(total_sq_error / total_elements)) if total_elements else 0.0,
        "note": (
            "Fake quantization: dequantized float weights were written in place. "
            "Memory use and runtime kernels are unchanged; use quantize_tensor() "
            "for actual integer codes."
        ),
        "per_parameter": params_report,
    }
    model._quantization = {
        "bits": bits,
        "per_channel": per_channel,
        "symmetric": symmetric,
        "report": {k: v for k, v in report.items() if k != "per_parameter"},
    }
    return report


def estimate_quantized_size(
    model,
    bits: int = 8,
    per_channel: bool = True,
    symmetric: bool = False,
) -> dict:
    """Estimate packed weight-only storage for all trainable weight matrices.

    Assumes 1-byte int8 codes for ``bits=8`` (``ceil(bits/8)`` bytes per weight
    for other widths), a float32 scale per tensor/channel and an int32
    zero-point per tensor/channel for asymmetric quantization.  This excludes
    activations, biases, buffers and optimizer state, and is a planning
    estimate only — NumPyForge does not store weights in packed int format.
    """
    bits = _check_bits(bits)
    per_channel = _check_bool(per_channel, "per_channel")
    symmetric = _check_bool(symmetric, "symmetric")
    float_bytes = 0
    packed = 0
    overhead = 0
    count = 0
    for _, p in _target_weights(model, include_bias=False):
        count += 1
        size = int(p.size)
        float_bytes += size * p.data.dtype.itemsize
        packed += size * ((bits + 7) // 8)
        units = int(p.shape[-1]) if (per_channel and p.ndim >= 2) else 1
        overhead += units * 4 + (0 if symmetric else units * 4)
    return {
        "bits": bits,
        "per_channel": per_channel,
        "symmetric": symmetric,
        "num_parameters": count,
        "float_bytes": int(float_bytes),
        "packed_weight_bytes": int(packed),
        "overhead_bytes": int(overhead),
        "estimated_total_bytes": int(packed + overhead),
        "estimated_compression_ratio": float(float_bytes / (packed + overhead)) if count and (packed + overhead) else None,
        "note": "Planning estimate only; weights remain float64/float32 arrays in memory.",
    }


__all__ = [
    "quantize_tensor",
    "dequantize",
    "fake_quantize_parameter",
    "quantize_model",
    "estimate_quantized_size",
]

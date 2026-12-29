"""Weight pruning: unstructured magnitude masks and structured row/column masks.

Pruning here is **mask-based**: pruned weights are set to zero and a boolean
``mask`` is attached to the :class:`~numpyforge.core.parameter.Parameter`;
optimizers keep masked entries at zero on every subsequent update (see
:class:`numpyforge.optimizers.base.Optimizer`).  Layer shapes are never
changed, so these masks reduce the number of nonzero weights but do *not* by
themselves make dense NumPy matrix multiplications faster.  Masks are
included when a model is saved with :func:`numpyforge.save_model`.
"""

from __future__ import annotations

import numpy as np

from ..core.parameter import Parameter


def _validate_amount(amount) -> float:
    # ``bool`` is rejected explicitly (it is an ``int``) while conversion
    # errors keep their historical types: ``float("half")`` raises ValueError
    # and ``float([...])`` raises TypeError.
    if isinstance(amount, (bool, np.bool_)):
        raise TypeError("amount must be a real number, not a bool")
    amount = float(amount)
    if not np.isfinite(amount) or not 0.0 <= amount < 1.0:
        raise ValueError(f"amount must be a finite number in [0, 1), got {amount!r}")
    return amount


def _normalise_method(method) -> str:
    if not isinstance(method, str):
        raise TypeError(f"method must be a string, got {type(method).__name__}")
    key = method.strip().lower().replace("-", "_")
    if key in ("magnitude", "l1", "abs", "weight_magnitude"):
        return "magnitude"
    raise ValueError(f"Unknown pruning method {method!r}. Supported: 'magnitude' (alias 'l1').")


def compute_mask(param, amount: float, dim: int | None = None, method: str = "magnitude") -> np.ndarray:
    """Compute a pruning mask for a parameter array.

    Parameters
    ----------
    param : Parameter or ndarray
    amount : float
        Fraction in ``[0, 1)`` of elements (unstructured) or slices along
        ``dim`` (structured) to prune.  The number pruned is
        ``round(amount * count)``; ties keep lower indices (stable sort).
    dim : int, optional
        * ``None`` — **unstructured** pruning: the ``round(amount * size)``
          elements with smallest absolute value get ``False`` in the mask.
        * integer — **structured** pruning along that axis: each slice along
          ``dim`` is scored by its L2 norm over all other axes and the
          ``round(amount * shape[dim])`` lowest-scoring slices are removed as
          a whole.  For ``Dense`` weights ``(in, out)`` use ``dim=1`` to prune
          output neurons and ``dim=0`` to prune input features.  For
          ``Conv2D`` kernels ``(kh, kw, in_channels/groups, out_channels)``
          use ``dim=3`` (output filters) or ``dim=2`` (input channels).
    method : {"magnitude", "l1"}
        Score used for unstructured pruning.
    """
    data = param.data if isinstance(param, Parameter) else np.asarray(param)
    amount = _validate_amount(amount)
    method = _normalise_method(method)
    if data.ndim == 0:
        raise ValueError("Cannot prune a scalar parameter")
    if dim is None:
        size = data.size
        k = int(round(amount * size))
        mask = np.ones(data.shape, dtype=bool)
        if k <= 0:
            return mask
        if k >= size:
            mask[...] = False
            return mask
        scores = np.abs(data).reshape(-1)
        order = np.argsort(scores, kind="stable")
        mask.reshape(-1)[order[:k]] = False
        return mask
    if isinstance(dim, (bool, np.bool_)) or not isinstance(dim, (int, np.integer)):
        raise TypeError(f"dim must be an integer or None, got {dim!r}")
    axis = int(dim)
    if not -data.ndim <= axis < data.ndim:
        raise ValueError(f"dim={dim} is out of range for a {data.ndim}-D parameter")
    axis = axis % data.ndim
    units = data.shape[axis]
    k = int(round(amount * units))
    keep = np.ones(units, dtype=bool)
    if k >= units:
        keep[...] = False
    elif k > 0:
        other_axes = tuple(i for i in range(data.ndim) if i != axis)
        if other_axes:
            scores = np.sqrt(np.sum(np.square(data.astype(np.float64)), axis=other_axes))
        else:
            scores = np.abs(data.astype(np.float64))
        order = np.argsort(scores, kind="stable")
        keep[order[:k]] = False
    broadcast_shape = [1] * data.ndim
    broadcast_shape[axis] = units
    return np.broadcast_to(keep.reshape(broadcast_shape), data.shape).copy()


def set_parameter_mask(param: Parameter, mask, accumulate: bool = True) -> np.ndarray:
    """Attach ``mask`` to ``param`` and zero the pruned values in place.

    With ``accumulate=True`` (default) the new mask is intersected with any
    existing mask, so masks can only become sparser.
    """
    if not isinstance(param, Parameter):
        raise TypeError(f"set_parameter_mask expects a Parameter, got {type(param).__name__}")
    mask = np.asarray(mask)
    if mask.shape != param.shape:
        raise ValueError(f"mask shape {mask.shape} does not match parameter shape {param.shape}")
    if mask.dtype != np.bool_:
        mask = mask.astype(bool)
    else:
        mask = mask.copy()
    if accumulate and param.mask is not None:
        mask &= param.mask
    param.mask = mask
    param.apply_mask()
    return mask


def clear_parameter_mask(param: Parameter) -> None:
    """Remove a pruning mask (previously zeroed weights are not restored)."""
    if not isinstance(param, Parameter):
        raise TypeError(f"clear_parameter_mask expects a Parameter, got {type(param).__name__}")
    param.mask = None


def prune_parameter(
    param: Parameter,
    amount: float,
    dim: int | None = None,
    method: str = "magnitude",
    accumulate: bool = True,
) -> np.ndarray:
    """Compute and apply a pruning mask to a single :class:`Parameter`."""
    mask = compute_mask(param, amount, dim=dim, method=method)
    return set_parameter_mask(param, mask, accumulate=accumulate)


def pruning_statistics(model) -> dict:
    """Return actual-zero sparsity and mask-based sparsity statistics."""
    total = 0
    zeros = 0
    mask_total = 0
    masked = 0
    masked_params = 0
    per_parameter = {}
    for name, p in model.named_parameters():
        size = int(p.size)
        z = int(np.count_nonzero(p.data == 0.0))
        total += size
        zeros += z
        entry = {"shape": tuple(p.shape), "size": size, "sparsity": z / size if size else 0.0}
        if p.mask is not None:
            m_removed = int(np.count_nonzero(~p.mask))
            entry["masked_fraction"] = m_removed / size if size else 0.0
            entry["has_mask"] = True
            mask_total += size
            masked += m_removed
            masked_params += 1
        else:
            entry["masked_fraction"] = 0.0
            entry["has_mask"] = False
        per_parameter[name] = entry
    return {
        "parameter_sparsity": zeros / total if total else 0.0,
        "zero_elements": zeros,
        "total_elements": total,
        "mask_sparsity": masked / mask_total if mask_total else 0.0,
        "masked_elements": masked,
        "masked_parameters": masked_params,
        "per_parameter": per_parameter,
    }


def apply_pruning(
    model,
    amount: float,
    dim: int | None = None,
    method: str = "magnitude",
    include_bias: bool = False,
    accumulate: bool = True,
) -> dict:
    """Prune every eligible parameter of ``model`` and return sparsity statistics.

    Eligible parameters are trainable parameters with ``decay=True`` (weight
    matrices of Dense/Conv layers, embeddings, ...); biases, normalization
    scales and ``decay=False`` parameters are skipped unless
    ``include_bias=True``.  ``amount`` applies per parameter.
    """
    amount = _validate_amount(amount)
    if not isinstance(include_bias, (bool, np.bool_)):
        raise TypeError("include_bias must be a bool")
    if not isinstance(accumulate, (bool, np.bool_)):
        raise TypeError("accumulate must be a bool")
    method = _normalise_method(method)
    if dim is not None and (
        isinstance(dim, (bool, np.bool_)) or not isinstance(dim, (int, np.integer))
    ):
        raise TypeError(f"dim must be an integer or None, got {dim!r}")
    targets = [
        (name, p)
        for name, p in model.named_parameters()
        if p.requires_grad and (p.decay or include_bias)
    ]
    if not targets:
        raise ValueError("No eligible trainable parameters found to prune")
    # Compute every mask before mutating any parameter so an invalid dim or
    # method cannot leave the model partially pruned.
    masks = [
        (name, p, compute_mask(p, amount, dim=dim, method=method)) for name, p in targets
    ]
    names = []
    for name, p, mask in masks:
        set_parameter_mask(p, mask, accumulate=accumulate)
        names.append(name)
    stats = pruning_statistics(model)
    stats["pruned_parameters"] = names
    stats["target_count"] = len(names)
    stats["amount"] = amount
    stats["dim"] = dim
    return stats


# Common alias
prune_model = apply_pruning


__all__ = [
    "compute_mask",
    "set_parameter_mask",
    "clear_parameter_mask",
    "prune_parameter",
    "apply_pruning",
    "prune_model",
    "pruning_statistics",
]

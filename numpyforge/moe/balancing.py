"""Load-balancing auxiliary loss and router statistics."""

from __future__ import annotations

import numpy as np


def _counts(topk_indices, num_experts: int) -> np.ndarray:
    idx = np.asarray(topk_indices)
    if idx.ndim != 2:
        raise ValueError(f"topk_indices must be 2-D (tokens, top_k), got shape {idx.shape}")
    if idx.size and (idx.min() < 0 or idx.max() >= num_experts):
        raise ValueError(f"expert indices must be in [0, {num_experts})")
    return np.bincount(idx.reshape(-1), minlength=num_experts).astype(np.float64)


def assignment_counts(topk_indices, num_experts: int) -> np.ndarray:
    """Number of (token, slot) assignments routed to each expert."""
    return _counts(topk_indices, num_experts)


def load_balancing_loss(probs, topk_indices, num_experts: int | None = None) -> float:
    """Switch-style load-balancing auxiliary loss (Fedus et al., 2021).

    ``aux = E * sum_e f_e * P_e`` where ``f_e`` is the fraction of routed
    assignments dispatched to expert ``e`` and ``P_e`` is the mean router
    probability of expert ``e`` over the batch.  The loss is minimized
    (value 1.0) when routing is perfectly uniform.  The gradient is not taken
    through the discrete assignment counts ``f_e``.
    """
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError(f"probs must be 2-D, got shape {p.shape}")
    n, e = p.shape
    if num_experts is None:
        num_experts = e
    if num_experts != e:
        raise ValueError(f"num_experts={num_experts} does not match probs.shape[1]={e}")
    counts = _counts(topk_indices, e)
    total = counts.sum()
    if total == 0:
        raise ValueError("no expert assignments found")
    f = counts / total
    big_p = p.mean(axis=0)
    return float(e * np.sum(f * big_p))


def load_balancing_grad(probs, topk_indices, num_experts: int | None = None) -> np.ndarray:
    """Gradient of :func:`load_balancing_loss` with respect to ``probs``.

    ``d aux / d p[n, e] = (E / N) * f_e`` (the assignment fractions ``f_e``
    are treated as constants).
    """
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError(f"probs must be 2-D, got shape {p.shape}")
    n, e = p.shape
    if num_experts is not None and num_experts != e:
        raise ValueError(f"num_experts={num_experts} does not match probs.shape[1]={e}")
    counts = _counts(topk_indices, e)
    total = counts.sum()
    if total == 0:
        raise ValueError("no expert assignments found")
    f = counts / total
    return np.broadcast_to((e / n) * f[None, :], p.shape).copy()


def router_entropy(probs, normalize: bool = False):
    """Mean per-token entropy of the router distribution.

    With ``normalize=True`` the entropy is divided by ``log(num_experts)`` so
    that perfectly uniform routing has entropy 1.0.
    """
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError(f"probs must be 2-D, got shape {p.shape}")
    safe = np.where(p > 0, p, 1.0)
    ent = -np.sum(np.where(p > 0, p * np.log(safe), 0.0), axis=1)
    mean_ent = float(ent.mean())
    if normalize:
        denom = np.log(p.shape[1])
        return mean_ent / denom if denom > 0 else 0.0
    return mean_ent


def router_confidence(probs) -> float:
    """Mean maximum routing probability per token (1.0 = fully confident)."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError(f"probs must be 2-D, got shape {p.shape}")
    return float(p.max(axis=1).mean())


__all__ = [
    "assignment_counts",
    "load_balancing_loss",
    "load_balancing_grad",
    "router_entropy",
    "router_confidence",
]

"""Routing strategies: top-k selection, gate normalisation and soft routing."""

from __future__ import annotations

import numpy as np


def _validate_probs(probs) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError(f"routing probabilities must be 2-D (tokens, experts), got shape {p.shape}")
    if p.shape[0] == 0 or p.shape[1] == 0:
        raise ValueError(f"routing probabilities cannot be empty, got shape {p.shape}")
    if np.any(~np.isfinite(p)) or np.any(p < -1e-12):
        raise ValueError("routing probabilities must be finite and non-negative")
    return p


def top_k_routing(probs, k: int):
    """Select the ``k`` highest-probability experts per token.

    Ties are broken by the lower expert index (stable sort).

    Returns
    -------
    indices : int64 array ``(N, k)``
        Selected expert indices, ordered from highest to lowest probability.
    gates : float64 array ``(N, k)``
        Corresponding raw routing probabilities (not normalized).
    """
    p = _validate_probs(probs)
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
        raise TypeError(f"k must be an integer, got {type(k).__name__}")
    k = int(k)
    if not 1 <= k <= p.shape[1]:
        raise ValueError(f"k must be in [1, {p.shape[1]}], got {k}")
    order = np.argsort(-p, axis=1, kind="stable")[:, :k]
    gates = np.take_along_axis(p, order, axis=1)
    return order.astype(np.int64), gates


def top1_routing(probs):
    """Top-1 routing: every token is sent to its single most probable expert."""
    return top_k_routing(probs, 1)


def top2_routing(probs):
    """Top-2 routing: every token is sent to its two most probable experts."""
    return top_k_routing(probs, 2)


def normalize_gates(gates) -> np.ndarray:
    """Normalize gates per token so they sum to 1 (raises if a sum is zero)."""
    g = np.asarray(gates, dtype=np.float64)
    denom = g.sum(axis=1, keepdims=True)
    if np.any(denom <= 0):
        raise ValueError("cannot normalize routing gates: a token has zero total gate weight")
    return g / denom


def gate_grad_to_raw_grad(grad_gates, raw_gates) -> np.ndarray:
    """Backpropagate through :func:`normalize_gates`.

    Given ``dL/dgates`` and the raw (unnormalized) gates ``s`` where
    ``gates = s / sum(s)``, returns ``dL/ds = (dL/dg - sum(dL/dg * g)) / sum(s)``.
    """
    g = np.asarray(grad_gates, dtype=np.float64)
    s = np.asarray(raw_gates, dtype=np.float64)
    if g.ndim != 2 or s.ndim != 2:
        raise ValueError(
            f"grad_gates and raw_gates must be 2-D (tokens, top_k), got shapes {g.shape} and {s.shape}"
        )
    if g.shape != s.shape:
        raise ValueError(
            f"grad_gates shape {g.shape} does not match raw_gates shape {s.shape}"
        )
    denom = s.sum(axis=1, keepdims=True)
    if np.any(denom <= 0):
        raise ValueError("cannot backpropagate gate normalization: zero gate sum")
    normalized = s / denom
    return (g - np.sum(g * normalized, axis=1, keepdims=True)) / denom


def soft_routing(probs):
    """Dense soft routing: every expert is weighted by its router probability.

    All experts are assigned to every token, so the returned ``indices`` are
    ``(N, E)`` with row ``[0, 1, ..., E-1]`` and ``gates == probs``.
    """
    p = _validate_probs(probs)
    n, e = p.shape
    indices = np.broadcast_to(np.arange(e, dtype=np.int64), (n, e)).copy()
    return indices, p.copy()


def route(probs, strategy: str = "topk", top_k: int = 1, normalize: bool = False):
    """Dispatch to a routing strategy (``"topk"`` or ``"soft"``)."""
    if strategy == "topk":
        indices, gates = top_k_routing(probs, top_k)
        if normalize:
            gates = normalize_gates(gates)
        return indices, gates
    if strategy == "soft":
        return soft_routing(probs)
    raise ValueError(f"Unknown routing strategy '{strategy}'. Use 'topk' or 'soft'.")


__all__ = [
    "top_k_routing",
    "top1_routing",
    "top2_routing",
    "normalize_gates",
    "gate_grad_to_raw_grad",
    "soft_routing",
    "route",
]

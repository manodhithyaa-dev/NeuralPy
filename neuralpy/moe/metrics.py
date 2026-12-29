"""Routing statistics, expert specialisation metrics and plotting data."""

from __future__ import annotations

import numpy as np

from .balancing import assignment_counts, router_confidence, router_entropy


def _probs(probs):
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError(f"probs must be 2-D (tokens, experts), got shape {p.shape}")
    if p.shape[0] == 0 or p.shape[1] == 0:
        raise ValueError(f"probs cannot be empty, got shape {p.shape}")
    if not np.all(np.isfinite(p)) or np.any(p < 0.0):
        raise ValueError("probs must be finite and non-negative")
    return p


def _validate_idx(idx, n_tokens):
    arr = np.asarray(idx)
    if arr.ndim != 2:
        raise ValueError(f"topk_indices must be 2-D (tokens, top_k), got shape {arr.shape}")
    if arr.dtype == object or not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"topk_indices must have an integer dtype, got {arr.dtype}")
    if arr.shape[0] != n_tokens:
        raise ValueError(f"topk_indices has {arr.shape[0]} rows but probs has {n_tokens} tokens")
    if arr.shape[1] == 0:
        raise ValueError("topk_indices must have at least one expert slot")
    return arr


def expert_load(probs=None, topk_indices=None) -> dict:
    """Counts and fractions of assignments per expert.

    Provide either ``topk_indices`` (explicit routing decisions) or ``probs``
    (top-1 argmax is used).
    """
    p = None
    if probs is not None:
        p = _probs(probs)
    if topk_indices is None:
        if p is None:
            raise ValueError("expert_load requires probs or topk_indices")
        topk_indices = np.argmax(p, axis=1, keepdims=True)
    idx = np.asarray(topk_indices)
    if idx.ndim != 2:
        raise ValueError("topk_indices must be 2-D (tokens, top_k)")
    if p is not None and idx.shape[0] != p.shape[0]:
        raise ValueError(f"topk_indices has {idx.shape[0]} rows but probs has {p.shape[0]} tokens")
    # When probabilities are supplied the expert count is known even if some
    # experts received no assignments (they still count as under-utilized).
    e = p.shape[1] if p is not None else (int(idx.max()) + 1 if idx.size else 0)
    if e <= 0:
        raise ValueError("topk_indices must contain at least one expert assignment")
    counts = assignment_counts(idx, e)
    total = counts.sum()
    fractions = counts / total if total > 0 else np.zeros_like(counts)
    return {"counts": counts.astype(np.int64), "fractions": fractions, "total_assignments": int(total)}


def expert_utilization(probs=None, topk_indices=None) -> float:
    """Fraction of experts receiving at least one token (1.0 = all experts used)."""
    counts = expert_load(probs=probs, topk_indices=topk_indices)["counts"]
    if counts.size == 0:
        return 0.0
    return float(np.mean(counts > 0))


def load_imbalance(probs=None, topk_indices=None) -> float:
    """Coefficient of variation of expert assignment counts (0 = perfectly balanced)."""
    counts = expert_load(probs=probs, topk_indices=topk_indices)["counts"].astype(np.float64)
    if counts.size == 0 or counts.mean() == 0.0:
        return 0.0
    return float(counts.std() / counts.mean())


def normalized_mutual_information(labels, clusters) -> float:
    """Normalised mutual information between two labelings (1.0 = identical partition)."""
    y = np.asarray(labels).reshape(-1)
    c = np.asarray(clusters).reshape(-1)
    if y.shape != c.shape:
        raise ValueError(f"labels and clusters must have the same length, got {y.shape} and {c.shape}")
    n = y.size
    if n == 0:
        return 0.0
    _, y_idx = np.unique(y, return_inverse=True)
    _, c_idx = np.unique(c, return_inverse=True)
    contingency = np.zeros((y_idx.max() + 1, c_idx.max() + 1), dtype=np.float64)
    np.add.at(contingency, (y_idx, c_idx), 1.0)
    p_ij = contingency / n
    p_i = p_ij.sum(axis=1, keepdims=True)
    p_j = p_ij.sum(axis=0, keepdims=True)
    nz = p_ij > 0
    mi = float(np.sum(p_ij[nz] * np.log(p_ij[nz] / (p_i * p_j)[nz])))
    h_y = float(-np.sum(p_i[p_i > 0] * np.log(p_i[p_i > 0])))
    h_c = float(-np.sum(p_j[p_j > 0] * np.log(p_j[p_j > 0])))
    if h_y == 0.0 and h_c == 0.0:
        return 1.0
    if h_y == 0.0 or h_c == 0.0:
        return 0.0
    return float(2.0 * mi / (h_y + h_c))


def expert_specialization(probs, labels) -> dict:
    """How strongly experts specialise by class.

    Returns the per-class expert distribution (rows = classes, columns =
    experts, entries are fractions of each class routed to each expert), the
    normalised mutual information between ``argmax`` expert choices and class
    labels, and the dominance of each expert's top class.
    """
    p = _probs(probs)
    y = np.asarray(labels).reshape(-1)
    if y.shape[0] != p.shape[0]:
        raise ValueError(
            f"labels has {y.shape[0]} entries but probs has {p.shape[0]} tokens"
        )
    choices = np.argmax(p, axis=1)
    classes = np.unique(y)
    e = p.shape[1]
    table = np.zeros((classes.size, e), dtype=np.float64)
    for i, cls in enumerate(classes):
        mask = y == cls
        table[i] = np.bincount(choices[mask], minlength=e) / max(int(mask.sum()), 1)
    dominance = table.max(axis=0) if table.size else np.zeros(e)
    return {
        "classes": classes,
        "expert_choice_fractions": table,
        "nmi": normalized_mutual_information(y, choices),
        "expert_dominance": dominance,
    }


def routing_statistics(probs, topk_indices=None, topk_gates=None, aux_loss: float = 0.0) -> dict:
    """Aggregate routing statistics for one batch.

    ``expert_choice_fractions`` is a ``(num_experts, num_experts)`` row-stochastic
    matrix from the diagnostic token split (see :func:`token_specialization_split`).
    """
    p = _probs(probs)
    if topk_indices is None:
        topk_indices = np.argmax(p, axis=1, keepdims=True)
    idx = _validate_idx(topk_indices, p.shape[0])
    gates_arr = None
    if topk_gates is not None:
        gates_arr = np.asarray(topk_gates, dtype=np.float64)
        if gates_arr.shape != idx.shape:
            raise ValueError(
                f"topk_gates shape {gates_arr.shape} does not match topk_indices shape {idx.shape}"
            )
        if not np.all(np.isfinite(gates_arr)):
            raise ValueError("topk_gates must be finite")
    if isinstance(aux_loss, (bool, np.bool_)) or not isinstance(aux_loss, (int, float, np.integer, np.floating)):
        raise ValueError("aux_loss must be a finite real number")
    if not np.isfinite(float(aux_loss)):
        raise ValueError("aux_loss must be finite")
    load = expert_load(probs=p, topk_indices=idx)
    split = token_specialization_split(p)
    stats = {
        "expert_choice_fractions": split["chunk_ownership"],
        "num_tokens": int(p.shape[0]),
        "num_experts": int(p.shape[1]),
        "probs": p,
        "indices": idx,
        "gates": gates_arr,
        "expert_counts": load["counts"],
        "expert_fractions": load["fractions"],
        "utilization": float(np.mean(load["counts"] > 0)),
        "imbalance": load_imbalance(probs=p, topk_indices=idx),
        "entropy": router_entropy(p),
        "normalized_entropy": router_entropy(p, normalize=True),
        "confidence": router_confidence(p),
        "max_probability_histogram": np.bincount(np.argmax(p, axis=1), minlength=p.shape[1]),
        "aux_loss": float(aux_loss),
    }
    return stats


def token_specialization_split(probs, features=None) -> dict:
    """Split token assignments into equal-size groups by expert choice.

    Tokens are sorted by their strongest routing probability (descending) and
    divided into ``num_experts`` equal-sized chunks.  The returned ownership
    matrix sums each chunk's expert choices, exposing whether the most
    confident tokens and the least confident tokens are handled by different
    experts (the diagnostic introduced with the sparse MoE work).

    If ``features`` is given, the mean input feature vector per chunk is also
    included under ``"chunk_means"``.
    """
    p = _probs(probs)
    n, e = p.shape
    f = None
    if features is not None:
        try:
            f = np.asarray(features, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise TypeError("features must be a numeric 2-D array") from exc
        if f.ndim != 2 or f.shape[0] != n:
            raise ValueError(f"features must have shape ({n}, D), got {f.shape}")
        if f.shape[1] == 0 or not np.all(np.isfinite(f)):
            raise ValueError("features must be non-empty and finite")
    order = np.argsort(-p.max(axis=1), kind="stable")
    chunks = np.array_split(order, e)
    ownership = np.zeros((e, e), dtype=np.float64)
    means = []
    for i, chunk in enumerate(chunks):
        if chunk.size == 0:
            continue
        ownership[i] = np.bincount(np.argmax(p[chunk], axis=1), minlength=e) / chunk.size
        if f is not None:
            means.append(f[chunk].mean(axis=0))
    out = {"chunk_ownership": ownership, "sorted_indices": order}
    if features is not None:
        out["chunk_means"] = means
    return out


def routing_visualization_data(probs, topk_indices=None, num_bins: int = 10) -> dict:
    """Data suitable for plotting routing behaviour with matplotlib.

    Returns per-token max probability (``confidence``), per-token entropy,
    top-1 expert assignments, per-expert load counts and a confidence
    histogram (``hist_counts``, ``hist_edges``).
    """
    p = _probs(probs)
    if isinstance(num_bins, (bool, np.bool_)) or not isinstance(num_bins, (int, np.integer)):
        raise TypeError(f"num_bins must be a positive integer, got {type(num_bins).__name__}")
    if int(num_bins) <= 0:
        raise ValueError(f"num_bins must be positive, got {num_bins!r}")
    if topk_indices is None:
        topk_indices = np.argmax(p, axis=1, keepdims=True)
    idx = _validate_idx(topk_indices, p.shape[0])
    conf = p.max(axis=1)
    safe = np.where(p > 0, p, 1.0)
    ent = -np.sum(np.where(p > 0, p * np.log(safe), 0.0), axis=1)
    hist_counts, hist_edges = np.histogram(conf, bins=int(num_bins), range=(0.0, 1.0))
    return {
        "confidence": conf,
        "entropy": ent,
        "top1_expert": idx[:, 0],
        "expert_counts": assignment_counts(idx, p.shape[1]).astype(np.int64),
        "hist_counts": hist_counts.astype(np.int64),
        "hist_edges": hist_edges,
    }


__all__ = [
    "expert_load",
    "expert_utilization",
    "load_imbalance",
    "normalized_mutual_information",
    "expert_specialization",
    "routing_statistics",
    "token_specialization_split",
    "routing_visualization_data",
]

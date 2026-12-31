"""Expert dispatch: sparse (token subset) and dense (all experts) execution.

All functions operate on 2-D token matrices ``x`` of shape ``(N, D)`` and
routing assignments ``topk_indices`` / ``topk_gates`` of shape ``(N, K)``.
Expert modules implement ``forward(x, training=...)`` and ``backward(grad)``
returning the gradient with respect to their input.
"""

from __future__ import annotations

import numpy as np


def group_assignments(topk_indices, num_experts: int):
    """Group ``(token, slot)`` assignments by expert.

    Returns a list of ``(expert_id, token_indices, slot_indices)`` for active
    experts only, in ascending expert order.  Within each group tokens are in
    ascending order (deterministic).
    """
    idx = np.asarray(topk_indices)
    if idx.ndim != 2:
        raise ValueError(f"topk_indices must be 2-D (tokens, top_k), got shape {idx.shape}")
    if idx.size and (idx.min() < 0 or idx.max() >= num_experts):
        raise ValueError(f"expert indices out of range [0, {num_experts})")
    if idx.size == 0:
        return []
    if not np.issubdtype(idx.dtype, np.integer):
        groups = []
        for expert_id in range(num_experts):
            tokens, slots = np.nonzero(idx == expert_id)
            if tokens.size:
                groups.append((expert_id, tokens.astype(np.intp), slots.astype(np.intp)))
        return groups
    # Stable argsort of the flattened (token, slot) assignments groups each
    # expert in ascending expert order while preserving row-major order within
    # each group (tokens ascending, then slots ascending), matching
    # ``np.nonzero(idx == expert_id)`` without scanning the array once per
    # expert.  NumPy's stable integer sort is linear-time radix sort.
    flat = idx.reshape(-1)
    order = np.argsort(flat, kind="stable")
    sorted_vals = flat[order]
    boundaries = np.flatnonzero(sorted_vals[1:] != sorted_vals[:-1]) + 1
    starts = np.concatenate((np.zeros(1, dtype=np.intp), boundaries))
    ends = np.concatenate((boundaries, np.array([flat.size], dtype=np.intp)))
    top_k = idx.shape[1]
    groups = []
    for start, end in zip(starts.tolist(), ends.tolist()):
        positions = order[start:end]
        expert_id = int(sorted_vals[start])
        if top_k == 1:
            tokens = positions.astype(np.intp, copy=False)
            slots = np.zeros(tokens.shape, dtype=np.intp)
        else:
            tokens = (positions // top_k).astype(np.intp, copy=False)
            slots = (positions % top_k).astype(np.intp, copy=False)
        groups.append((expert_id, tokens, slots))
    return groups


def sparse_dispatch_forward(x, topk_indices, topk_gates, experts, training: bool = False):
    """Execute only the experts that received tokens.

    Inactive experts are never called.  Tokens assigned to an expert are
    gathered into a compact sub-batch, processed in one call and scattered
    back into the combined output weighted by their gate values.

    Returns ``(output, cache)``.
    """
    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError(f"x must be 2-D (tokens, features), got shape {x.shape}")
    idx = np.asarray(topk_indices)
    gates = np.asarray(topk_gates, dtype=np.float64)
    if idx.shape != gates.shape:
        raise ValueError(f"topk_indices shape {idx.shape} does not match topk_gates shape {gates.shape}")
    n, num_experts = x.shape[0], len(experts)
    if idx.shape[0] != n:
        raise ValueError(f"topk_indices has {idx.shape[0]} rows but x has {n} tokens")
    num_out = None
    out = None
    entries = []
    for expert_id, tok, slot in group_assignments(idx, num_experts):
        expert = experts[expert_id]
        x_sub = x[tok]
        e_out = np.asarray(expert(x_sub, training=training))
        if e_out.ndim != 2 or e_out.shape[0] != tok.size:
            raise ValueError(
                f"expert {expert_id} returned shape {e_out.shape} for {tok.size} tokens"
            )
        if out is None:
            num_out = e_out.shape[1]
            out = np.zeros((n, num_out), dtype=np.result_type(e_out, np.float64))
        elif e_out.shape[1] != num_out:
            raise ValueError(
                f"expert {expert_id} output width {e_out.shape[1]} differs from {num_out}"
            )
        g = gates[tok, slot]
        out[tok] += g[:, None] * e_out
        entries.append({"expert": expert_id, "tok": tok, "slot": slot, "out": e_out, "gates": g})
    if out is None:
        raise RuntimeError("no tokens were routed to any expert")
    cache = {
        "mode": "sparse",
        "entries": entries,
        "x_shape": x.shape,
        "num_experts": num_experts,
        "num_tokens": n,
        "top_k": idx.shape[1],
    }
    return out, cache


def sparse_dispatch_backward(grad, cache, experts):
    """Backward pass for :func:`sparse_dispatch_forward`.

    Each active expert receives gradients only for the tokens it processed
    (``gate * grad[token]``); gate gradients are ``dot(grad[token], expert_out)``.

    Returns ``(dx, dtopk_gates)``.
    """
    if cache.get("mode") != "sparse":
        raise ValueError("sparse_dispatch_backward requires a sparse dispatch cache")
    grad = np.asarray(grad)
    n, k = cache["num_tokens"], cache["top_k"]
    if grad.shape[0] != n:
        raise ValueError(f"grad has {grad.shape[0]} rows but forward saw {n} tokens")
    dx_shape = cache["x_shape"]
    dx = np.zeros(dx_shape, dtype=np.result_type(grad, np.float64))
    dgates = np.zeros((n, k), dtype=np.result_type(grad, np.float64))
    for entry in cache["entries"]:
        tok, slot, g = entry["tok"], entry["slot"], entry["gates"]
        g_tok = grad[tok]
        dgates[tok, slot] = np.sum(g_tok * entry["out"], axis=1)
        # ``grad[tok]`` is a fancy-index copy, so scaling it in place is safe
        # and avoids allocating another (sub-batch, features) array.
        g_tok *= g[:, None]
        dx_sub = experts[entry["expert"]].backward(g_tok)
        dx_sub = np.asarray(dx_sub)
        if dx_sub.shape != (tok.size, dx_shape[1]):
            raise ValueError(
                f"expert {entry['expert']} returned input gradient shape {dx_sub.shape}, "
                f"expected {(tok.size, dx_shape[1])}"
            )
        # Tokens are unique within one expert group, so fancy-index accumulation is exact.
        dx[tok] += dx_sub
    return dx, dgates


def dense_dispatch_forward(x, topk_indices, topk_gates, experts, training: bool = False):
    """Execute *all* experts on the full batch and combine with sparse gates.

    Tokens not assigned to an expert have gate weight zero.  This is useful
    when full vectorisation is preferred over skipping inactive experts.
    """
    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError(f"x must be 2-D (tokens, features), got shape {x.shape}")
    idx = np.asarray(topk_indices)
    gates = np.asarray(topk_gates, dtype=np.float64)
    if idx.shape != gates.shape or idx.shape[0] != x.shape[0]:
        raise ValueError("topk_indices / topk_gates must match the token count of x")
    n, num_experts = x.shape[0], len(experts)
    gate_matrix = np.zeros((n, num_experts), dtype=np.float64)
    np.put_along_axis(gate_matrix, idx, gates, axis=1)
    outs = []
    out = None
    for expert_id, expert in enumerate(experts):
        e_out = np.asarray(expert(x, training=training))
        if out is None:
            out = np.zeros_like(e_out, dtype=np.result_type(e_out, np.float64))
        outs.append(e_out)
        out += gate_matrix[:, expert_id : expert_id + 1] * e_out
    cache = {
        "mode": "dense",
        "gate_matrix": gate_matrix,
        "outs": outs,
        "topk_indices": idx.copy(),
        "x_shape": x.shape,
        "num_experts": num_experts,
        "num_tokens": n,
        "top_k": idx.shape[1],
    }
    return out, cache


def dense_dispatch_backward(grad, cache, experts):
    """Backward pass for :func:`dense_dispatch_forward`."""
    if cache.get("mode") != "dense":
        raise ValueError("dense_dispatch_backward requires a dense dispatch cache")
    grad = np.asarray(grad)
    gate_matrix = cache["gate_matrix"]
    dx_shape = cache["x_shape"]
    dx = np.zeros(dx_shape, dtype=np.result_type(grad, np.float64))
    dgate_matrix = np.zeros_like(gate_matrix)
    for expert_id, expert in enumerate(experts):
        g_e = gate_matrix[:, expert_id]
        dgate_matrix[:, expert_id] = np.sum(grad * cache["outs"][expert_id], axis=1)
        dx += np.asarray(expert.backward(g_e[:, None] * grad))
    dgates = np.take_along_axis(dgate_matrix, cache["topk_indices"], axis=1)
    return dx, dgates


__all__ = [
    "group_assignments",
    "sparse_dispatch_forward",
    "sparse_dispatch_backward",
    "dense_dispatch_forward",
    "dense_dispatch_backward",
]

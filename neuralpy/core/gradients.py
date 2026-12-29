"""Numerical gradient checking utilities (finite differences, float64)."""

from __future__ import annotations

import copy

import numpy as np


def _central_difference(func, x, eps: float):
    """Central-difference gradient plus a non-smoothness indicator.

    Returns ``(grad, jump, scale)``.  For each element the forward and backward
    finite differences are computed: ``jump`` is their absolute difference and
    ``scale`` the larger of the two magnitudes.  At a smooth point ``jump`` is
    ``O(eps)`` while ``scale`` is ``O(1)``; at a kink (for example a ``ReLU``
    whose pre-activation crosses zero) ``jump`` is ``O(scale)``.  The gradient
    checkers use this to exclude non-differentiable points instead of reporting
    false failures.
    """
    x = np.asarray(x)
    grad = np.zeros_like(x)
    jump = np.zeros(x.shape, dtype=np.float64)
    scale = np.zeros(x.shape, dtype=np.float64)
    flat_x = x.reshape(-1)
    flat_g = grad.reshape(-1)
    flat_j = jump.reshape(-1)
    flat_s = scale.reshape(-1)
    for i in range(flat_x.size):
        original = flat_x[i]
        flat_x[i] = original
        f_center = float(func(x))
        flat_x[i] = original + eps
        f_plus = float(func(x))
        flat_x[i] = original - eps
        f_minus = float(func(x))
        flat_x[i] = original
        flat_g[i] = (f_plus - f_minus) / (2.0 * eps)
        right = (f_plus - f_center) / eps
        left = (f_center - f_minus) / eps
        flat_j[i] = abs(right - left)
        flat_s[i] = max(abs(right), abs(left))
    return grad, jump, scale


def numerical_gradient(func, x, eps: float = 1e-6) -> np.ndarray:
    """Central-difference gradient of scalar ``func`` with respect to array ``x``.

    ``func`` receives an ndarray and must return a Python/NumPy scalar.
    ``x`` is perturbed in place and restored, so callers should pass a copy
    if the original values matter.
    """
    x = np.asarray(x)
    if not np.issubdtype(x.dtype, np.floating):
        raise TypeError("numerical_gradient requires a floating-point array")
    eps = float(eps)
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    grad, _, _ = _central_difference(func, x, eps)
    return grad


def _capture_state(module):
    """Capture RNG states and buffer copies so checks are deterministic and side-effect free."""
    rngs = []
    buffers = []
    seen_rng = set()
    for m in module.modules():
        rng = getattr(m, "_rng", None)
        if rng is not None and id(rng) not in seen_rng:
            seen_rng.add(id(rng))
            rngs.append((rng, copy.deepcopy(rng.bit_generator.state)))
        for name, buf in m._buffers.items():
            buffers.append((buf, buf.copy()))
    return rngs, buffers


def _restore_state(state):
    rngs, buffers = state
    for rng, rng_state in rngs:
        rng.bit_generator.state = copy.deepcopy(rng_state)
    for buf, value in buffers:
        buf[...] = value


def _compare(name, analytic, numeric, rtol, atol, failures, jump=None, scale=None):
    analytic = np.asarray(analytic, dtype=np.float64)
    numeric = np.asarray(numeric, dtype=np.float64)
    if analytic.shape != numeric.shape:
        failures.append(
            {"name": name, "index": None, "analytic": None, "numeric": None, "abs_error": float("inf"), "rel_error": float("inf"), "reason": "shape mismatch"}
        )
        return float("inf"), float("inf"), 0
    abs_err = np.abs(analytic - numeric)
    denom = np.maximum(np.maximum(np.abs(analytic), np.abs(numeric)), 1e-12)
    rel_err = abs_err / denom
    bad = abs_err > atol + rtol * np.abs(numeric)
    non_smooth = 0
    for idx in np.argwhere(bad):
        idx = tuple(int(i) for i in idx)
        # A perturbation that crosses a non-differentiable point (e.g. a ReLU
        # kink) cannot be verified by finite differences: the forward and
        # backward differences disagree by O(scale) instead of the O(eps)
        # disagreement of a smooth point.  Exclude it rather than reporting a
        # false failure.
        if jump is not None and scale is not None and jump[idx] > 1e-3 * scale[idx] + 1e-12:
            non_smooth += 1
            continue
        failures.append(
            {
                "name": name,
                "index": idx,
                "analytic": float(analytic[idx]),
                "numeric": float(numeric[idx]),
                "abs_error": float(abs_err[idx]),
                "rel_error": float(rel_err[idx]),
            }
        )
    return (
        float(np.max(abs_err)) if abs_err.size else 0.0,
        float(np.max(rel_err)) if rel_err.size else 0.0,
        non_smooth,
    )


def _max_or_zero(values):
    return max(values) if values else 0.0


def grad_check_layer(layer, x, grad_output=None, eps: float = 1e-6, rtol: float = 1e-5, atol: float = 1e-7, training: bool = True, seed: int = 0):
    """Finite-difference check of a layer's input and parameter gradients.

    Parameters are perturbed in place element by element.  Random state and
    buffers are snapshotted and restored, so the check leaves the layer
    unchanged (apart from cleared gradient buffers).
    """
    original = np.asarray(x)
    if np.issubdtype(original.dtype, np.floating):
        x = np.array(original, dtype=np.float64, copy=True)
        check_input = True
    elif np.issubdtype(original.dtype, np.integer):
        # Integer inputs (e.g. token indices for Embedding) are not
        # differentiable; only parameter gradients are checked.
        x = np.array(original, copy=True)
        check_input = False
    else:
        raise TypeError("grad_check_layer requires floating-point or integer inputs")
    state = _capture_state(layer)

    def forward_only(inp):
        return layer(inp, training=training)

    _restore_state(state)
    layer.zero_grad()
    out = forward_only(x)
    out_arr = np.asarray(out)
    if grad_output is None:
        g = np.random.default_rng(seed).standard_normal(out_arr.shape)
    else:
        g = np.asarray(grad_output, dtype=np.float64)
        if g.shape != out_arr.shape:
            raise ValueError(f"grad_output shape {g.shape} does not match output shape {out_arr.shape}")

    _restore_state(state)
    layer.zero_grad()
    dx = layer.backward(g)
    analytic_dx = np.array(dx, dtype=np.float64, copy=True)
    grads = {name: p.grad.copy() for name, p in layer.named_parameters()}

    failures = []
    max_abs = []
    max_rel = []
    non_smooth = 0

    def scalar_loss(inp):
        # Restore RNG/buffer state so stochastic layers (Dropout, attention
        # dropout, ...) use the same masks for every finite difference.
        _restore_state(state)
        out2 = forward_only(inp)
        # Auxiliary losses (e.g. MoE load balancing) are part of layer.backward.
        return float(np.sum(np.asarray(out2) * g)) + float(layer.auxiliary_loss())

    if check_input:
        num_dx, jump_dx, scale_dx = _central_difference(scalar_loss, x, eps)
        a, r, ns = _compare("input", analytic_dx, num_dx, rtol, atol, failures, jump_dx, scale_dx)
        max_abs.append(a)
        max_rel.append(r)
        non_smooth += ns

    for name, p in layer.named_parameters():
        if not p.requires_grad:
            continue

        def scalar_loss_param(_=None):
            _restore_state(state)
            out2 = forward_only(x)
            return float(np.sum(np.asarray(out2) * g)) + float(layer.auxiliary_loss())

        num_grad, jump_p, scale_p = _central_difference(scalar_loss_param, p.data, eps)
        a, r, ns = _compare(name, grads[name], num_grad, rtol, atol, failures, jump_p, scale_p)
        max_abs.append(a)
        max_rel.append(r)
        non_smooth += ns

    _restore_state(state)
    layer.zero_grad()
    return {
        "passed": not failures,
        "max_abs_error": _max_or_zero(max_abs),
        "max_rel_error": _max_or_zero(max_rel),
        "num_checked": int(
            (x.size if check_input else 0)
            + sum(p.size for p in layer.parameters() if p.requires_grad)
        ),
        "non_smooth": int(non_smooth),
        "failures": failures,
    }


def grad_check_model(model, x, y, eps: float = 1e-6, rtol: float = 1e-5, atol: float = 1e-7, training: bool = True, max_params: int | None = None):
    """Finite-difference check of all parameter gradients of a compiled model.

    The model is evaluated in ``training`` mode with RNG states and buffers
    frozen/restored, so batch-coupled layers such as BatchNorm and stochastic
    layers such as Dropout can be checked deterministically.  Intended for
    small networks: the cost is ``O(number of parameters)`` forward passes.
    """
    if model.loss_fn is None:
        raise RuntimeError("grad_check_model requires a compiled model (loss must be set)")
    x = np.asarray(x, dtype=np.float64)
    params = [p for p in model.parameters() if p.requires_grad]
    total = sum(p.size for p in params)
    if max_params is not None and total > max_params:
        raise ValueError(f"model has {total} trainable parameters, exceeding max_params={max_params}")
    state = _capture_state(model)

    def forward_loss(_=None):
        _restore_state(state)
        out = model.forward(x, training=training)
        data_loss, _ = model.compute_loss(out, y)
        return float(data_loss) + float(model.total_auxiliary_loss()) + float(model.regularization_loss(add_grads=False))

    _restore_state(state)
    model.zero_grad()
    out = model.forward(x, training=training)
    data_loss, grad = model.compute_loss(out, y)
    model.backward(grad)
    model.regularization_loss(add_grads=True)
    analytic = {name: p.grad.copy() for name, p in model.named_parameters() if p.requires_grad}

    failures = []
    max_abs = []
    max_rel = []
    non_smooth = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        num, jump_p, scale_p = _central_difference(forward_loss, p.data, eps)
        a, r, ns = _compare(name, analytic[name], num, rtol, atol, failures, jump_p, scale_p)
        max_abs.append(a)
        max_rel.append(r)
        non_smooth += ns

    _restore_state(state)
    model.zero_grad()
    return {
        "passed": not failures,
        "max_abs_error": _max_or_zero(max_abs),
        "max_rel_error": _max_or_zero(max_rel),
        "num_checked": int(total),
        "non_smooth": int(non_smooth),
        "failures": failures,
    }


def format_grad_check(report: dict) -> str:
    status = "PASSED" if report["passed"] else "FAILED"
    text = (
        f"gradient check {status}: checked {report['num_checked']} values, "
        f"max abs error {report['max_abs_error']:.3e}, max rel error {report['max_rel_error']:.3e}"
    )
    if report.get("non_smooth"):
        text += f" ({report['non_smooth']} non-smooth point(s) skipped)"
    for f in report["failures"][:5]:
        text += (
            f"\n  {f['name']}{f.get('index')}: analytic={f['analytic']} numeric={f['numeric']} "
            f"abs={f['abs_error']:.3e}"
        )
    if len(report["failures"]) > 5:
        text += f"\n  ... and {len(report['failures']) - 5} more mismatches"
    return text


__all__ = ["numerical_gradient", "grad_check_layer", "grad_check_model", "format_grad_check"]

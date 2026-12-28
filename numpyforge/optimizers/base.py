"""Optimizer base class, gradient clipping utilities and optimizer registry."""

from __future__ import annotations

import numpy as np

from ..core.parameter import Parameter


def _as_param_list(parameters):
    if isinstance(parameters, Parameter):
        return [parameters]
    if hasattr(parameters, "parameters") and callable(parameters.parameters):
        return list(parameters.parameters())
    result = []
    for item in parameters:
        if isinstance(item, Parameter):
            result.append(item)
        elif hasattr(item, "parameters"):
            result.extend(item.parameters())
        else:
            raise TypeError(f"Expected Parameter, Module or iterable thereof, got {type(item).__name__}")
    return result


def compute_grad_norm(parameters, norm_type: float = 2.0) -> float:
    """Compute the p-norm of gradients over all parameters."""
    params = _as_param_list(parameters)
    grads = [p.grad.reshape(-1) for p in params if p.grad is not None]
    if not grads:
        return 0.0
    norm_type = float(norm_type)
    if norm_type == float("inf"):
        return float(max(np.max(np.abs(g)) for g in grads))
    if norm_type == 1.0:
        return float(sum(np.sum(np.abs(g)) for g in grads))
    total = sum(float(np.sum(np.abs(g) ** norm_type)) for g in grads)
    return float(total ** (1.0 / norm_type))


def clip_grad_norm_(parameters, max_norm: float, norm_type: float = 2.0) -> float:
    """Scale gradients in-place so their global norm is at most ``max_norm``.

    Returns the total norm *before* clipping.
    """
    max_norm = float(max_norm)
    if max_norm <= 0 or not np.isfinite(max_norm):
        raise ValueError(f"max_norm must be a positive finite number, got {max_norm}")
    params = _as_param_list(parameters)
    total_norm = compute_grad_norm(params, norm_type)
    if total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-12)
        for p in params:
            if p.grad is not None:
                p.grad *= scale
    return total_norm


def clip_grad_value_(parameters, clip_value: float) -> None:
    """Clip every gradient element into ``[-clip_value, clip_value]`` in place."""
    clip_value = float(clip_value)
    if clip_value <= 0 or not np.isfinite(clip_value):
        raise ValueError(f"clip_value must be a positive finite number, got {clip_value}")
    for p in _as_param_list(parameters):
        if p.grad is not None:
            np.clip(p.grad, -clip_value, clip_value, out=p.grad)


class Optimizer:
    """Base optimizer.

    Parameters
    ----------
    lr : float
        Learning rate (may be changed by learning-rate schedulers).
    weight_decay : float
        Weight decay coefficient.  Subclasses decide whether decay is coupled
        (L2 added to the gradient: SGD, RMSProp, Adam) or decoupled (AdamW).
        Weight decay only applies to parameters flagged ``decay=True``
        (weights, not biases or normalization scales).

    State is stored per parameter name, so ``state_dict()`` can be written to
    checkpoints and restored with ``load_state_dict()``.
    """

    _coupled_weight_decay = True

    def __init__(self, lr: float = 1e-3, weight_decay: float = 0.0):
        lr = float(lr)
        if not np.isfinite(lr) or lr < 0:
            raise ValueError(f"lr must be a finite non-negative number, got {lr}")
        weight_decay = float(weight_decay)
        if not np.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError(f"weight_decay must be a finite non-negative number, got {weight_decay}")
        self.lr = lr
        self.weight_decay = weight_decay
        self.state = {}

    # ------------------------------------------------------------ traversal
    def _iter_named(self, target):
        """Yield ``(stable_name, Parameter)`` for an optimizer target."""
        from ..core.layer import Module

        def from_module(module, prefix=""):
            for n, p in module.named_parameters():
                yield f"{prefix}{n}", p

        if hasattr(target, "named_parameters") and callable(target.named_parameters):
            yield from from_module(target)
            return
        if isinstance(target, Parameter):
            yield (target.name or "param_0"), target
            return
        try:
            items = list(target)
        except TypeError as exc:
            raise TypeError(
                f"optimizer target must be a Module, Parameter or iterable of them, got {type(target).__name__}"
            ) from exc
        for i, item in enumerate(items):
            if hasattr(item, "named_parameters") and callable(item.named_parameters):
                yield from from_module(item, prefix=f"{i}.")
            elif isinstance(item, Parameter):
                yield (f"{i}.{item.name}" if item.name else f"param_{i}"), item
            elif isinstance(item, dict):
                for k, v in item.items():
                    if not isinstance(v, Parameter):
                        raise TypeError(f"dict values must be Parameter, got {type(v).__name__}")
                    yield str(k), v
            else:
                raise TypeError(
                    f"optimizer target items must be Module, Parameter or dict, got {type(item).__name__}"
                )

    # ----------------------------------------------------------------- step
    def step(self, target):
        """Apply one optimization step to all parameters reachable from ``target``."""
        for name, p in self._iter_named(target):
            if not p.requires_grad:
                continue
            g = p.grad
            if g is None:
                continue
            if g.shape != p.shape:
                raise ValueError(f"gradient shape {g.shape} does not match parameter '{name}' shape {p.shape}")
            if self._coupled_weight_decay and self.weight_decay > 0.0 and p.decay:
                g = g + self.weight_decay * p.data
            state = self.state.setdefault(name, {})
            self._update(name, p, g, state)
            if p.mask is not None:
                p.apply_mask()
        return self

    def _update(self, name, param: Parameter, grad: np.ndarray, state: dict):
        raise NotImplementedError

    def zero_grad(self, target) -> None:
        for _, p in self._iter_named(target):
            p.zero_grad()

    # ------------------------------------------------------ state management
    def state_dict(self) -> dict:
        state = {}
        for name, st in self.state.items():
            state[name] = {}
            for k, v in st.items():
                if isinstance(v, np.ndarray):
                    state[name][k] = v.copy()
                elif isinstance(v, (int, float, np.integer, np.floating)):
                    state[name][k] = v.item() if hasattr(v, "item") else v
                else:
                    state[name][k] = v
        return {"lr": self.lr, "weight_decay": self.weight_decay, "state": state}

    def load_state_dict(self, state: dict) -> "Optimizer":
        if not isinstance(state, dict) or "state" not in state:
            raise ValueError("optimizer state dict must contain 'state'")
        if "lr" in state:
            self.lr = float(state["lr"])
        if "weight_decay" in state:
            self.weight_decay = float(state["weight_decay"])
        restored = {}
        for name, st in state["state"].items():
            restored[name] = {
                k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()
            }
        self.state = restored
        return self

    def get_config(self) -> dict:
        return {"lr": self.lr, "weight_decay": self.weight_decay}


# --------------------------------------------------------------------- registry
_OPTIMIZER_FACTORIES = {}


def register_optimizer(name: str, factory):
    _OPTIMIZER_FACTORIES[name.strip().lower()] = factory


def list_optimizers():
    return sorted(_OPTIMIZER_FACTORIES)


def get_optimizer(name: str, **kwargs) -> Optimizer:
    if not isinstance(name, str):
        raise TypeError(f"optimizer name must be a string, got {type(name).__name__}")
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in _OPTIMIZER_FACTORIES:
        raise ValueError(f"Unknown optimizer '{name}'. Available: {list_optimizers()}")
    return _OPTIMIZER_FACTORIES[key](**kwargs)


def resolve_optimizer(spec):
    if isinstance(spec, str):
        return get_optimizer(spec)
    if isinstance(spec, Optimizer):
        return spec
    raise TypeError(
        f"optimizer must be an Optimizer instance or registered name, got {type(spec).__name__}"
    )


__all__ = [
    "Optimizer",
    "compute_grad_norm",
    "clip_grad_norm_",
    "clip_grad_value_",
    "register_optimizer",
    "list_optimizers",
    "get_optimizer",
    "resolve_optimizer",
]

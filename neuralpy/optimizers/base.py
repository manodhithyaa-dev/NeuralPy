"""Optimizer base class, gradient clipping utilities and optimizer registry."""

from __future__ import annotations

import numpy as np

from ..core.parameter import Parameter
from ..utils.validation import check_nonnegative_finite, check_positive_finite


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


def _validate_norm_type(norm_type) -> float:
    if isinstance(norm_type, (bool, np.bool_)):
        raise TypeError(f"norm_type must be a real number, got {type(norm_type).__name__}")
    try:
        value = float(norm_type)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"norm_type must be a real number, got {type(norm_type).__name__}") from exc
    if np.isnan(value) or value <= 0.0:
        raise ValueError(f"norm_type must be positive or +inf, got {norm_type!r}")
    return value


def compute_grad_norm(parameters, norm_type: float = 2.0) -> float:
    """Compute the p-norm of gradients over all parameters."""
    norm_type = _validate_norm_type(norm_type)
    params = _as_param_list(parameters)
    grads = [p.grad.reshape(-1) for p in params if p.grad is not None]
    if not grads:
        return 0.0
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
    max_norm = _validate_positive_finite(max_norm, "max_norm")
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
    clip_value = _validate_positive_finite(clip_value, "clip_value")
    for p in _as_param_list(parameters):
        if p.grad is not None:
            np.clip(p.grad, -clip_value, clip_value, out=p.grad)


_validate_nonnegative_finite = check_nonnegative_finite
_validate_positive_finite = check_positive_finite


def _validate_optimizer_state_dict(state):
    """Validate an optimizer state payload and return normalized copies.

    Returns ``(lr_or_None, weight_decay_or_None, normalized_state)``.  Raises
    ``TypeError``/``ValueError`` without mutating anything when the payload is
    malformed.
    """
    if not isinstance(state, dict):
        raise TypeError(f"optimizer state dict must be a dict, got {type(state).__name__}")
    if "state" not in state:
        raise ValueError("optimizer state dict must contain 'state'")
    lr = _validate_nonnegative_finite(state["lr"], "lr") if "lr" in state else None
    weight_decay = (
        _validate_nonnegative_finite(state["weight_decay"], "weight_decay")
        if "weight_decay" in state
        else None
    )
    raw_state = state["state"]
    if not isinstance(raw_state, dict):
        raise TypeError(f"optimizer 'state' must be a dict, got {type(raw_state).__name__}")
    restored = {}
    for name, st in raw_state.items():
        if not isinstance(name, str) or not name:
            raise TypeError(f"optimizer state parameter names must be non-empty strings, got {name!r}")
        if not isinstance(st, dict):
            raise TypeError(f"optimizer state for '{name}' must be a dict, got {type(st).__name__}")
        clean = {}
        for key, value in st.items():
            if not isinstance(key, str) or not key:
                raise TypeError(f"optimizer state field names must be non-empty strings, got {key!r}")
            if isinstance(value, np.ndarray):
                if (
                    value.dtype == object
                    or np.issubdtype(value.dtype, np.bool_)
                    or not np.issubdtype(value.dtype, np.number)
                ):
                    raise TypeError(
                        f"optimizer state '{name}/{key}' must be numeric, got dtype {value.dtype}"
                    )
                clean[key] = value.copy()
            elif isinstance(value, (bool, np.bool_)):
                raise TypeError(f"optimizer state '{name}/{key}' must be numeric, got bool")
            elif isinstance(value, (int, float, np.integer, np.floating)):
                clean[key] = value.item() if hasattr(value, "item") else value
            else:
                raise TypeError(
                    f"optimizer state '{name}/{key}' must be numeric or an ndarray, got {type(value).__name__}"
                )
        restored[name] = clean
    return lr, weight_decay, restored


def validate_optimizer_state_shapes(state: dict, param_shapes: dict) -> None:
    """Check optimizer state names/shapes against a mapping of parameter shapes."""
    for name, st in state.items():
        if name not in param_shapes:
            raise ValueError(f"optimizer state refers to unknown parameter '{name}'")
        expected = tuple(param_shapes[name])
        for key, value in st.items():
            if key == "step":
                if isinstance(value, np.ndarray):
                    if value.ndim != 0:
                        raise ValueError("optimizer state 'step' must be a scalar")
                continue
            if not isinstance(value, np.ndarray):
                raise TypeError(f"optimizer state '{name}/{key}' must be an ndarray")
            if tuple(value.shape) != expected:
                raise ValueError(
                    f"optimizer state '{name}/{key}' shape {value.shape} does not match parameter shape {expected}"
                )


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
        self.lr = _validate_nonnegative_finite(lr, "lr")
        self.weight_decay = _validate_nonnegative_finite(weight_decay, "weight_decay")
        self.state = {}
        # Optional device-executor hooks.  A device-resident executor keeps the
        # optimizer state on the GPU and registers these so that
        # ``state_dict()``/``load_state_dict()`` (checkpoints) stay correct
        # without paying a per-step host<->device sync.
        self._device_state_sync = None
        self._device_state_restore = None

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
    def step(self, target, *, backend=None):
        """Apply one optimization step to all parameters reachable from ``target``."""
        # Validate every gradient shape before mutating any parameter or state
        # so a malformed gradient cannot leave the model partially updated.
        eligible = []
        for name, p in self._iter_named(target):
            if not p.requires_grad:
                continue
            g = p.grad
            if g is None:
                continue
            if g.shape != p.shape:
                raise ValueError(f"gradient shape {g.shape} does not match parameter '{name}' shape {p.shape}")
            eligible.append((name, p, g))
        resolved_backend = backend
        if resolved_backend is None:
            resolved_backend = getattr(target, "execution_backend", None)
        if resolved_backend is None:
            from ..backends import current_backend

            resolved_backend = current_backend()
        elif isinstance(resolved_backend, (str, dict)):
            from ..backends import get_backend

            resolved_backend = get_backend(resolved_backend)
        if getattr(resolved_backend, "prefers_native_ops", False):
            if resolved_backend.optimizer_step_for_model(target, self, eligible):
                return self
        for name, p, g in eligible:
            if self._coupled_weight_decay and self.weight_decay > 0.0 and p.decay:
                decay_grad = np.multiply(p.data, self.weight_decay)
                decay_grad += g
                g = decay_grad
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
        # A device-resident executor keeps the moments on the GPU; refresh the
        # host mirror so checkpoints capture the current optimizer state.
        if self._device_state_sync is not None:
            try:
                self._device_state_sync()
            except Exception:
                pass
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
        lr, weight_decay, restored = _validate_optimizer_state_dict(state)
        # Apply only after every field and state entry has been validated so a
        # rejected payload never leaves the optimizer partially updated.
        if lr is not None:
            self.lr = lr
        if weight_decay is not None:
            self.weight_decay = weight_decay
        self.state = restored
        # Push the restored state back to any device executor so training
        # resumes from the checkpointed moments instead of the stale GPU state.
        if self._device_state_restore is not None:
            try:
                self._device_state_restore(restored)
            except Exception:
                pass
        return self

    def get_config(self) -> dict:
        return {"lr": self.lr, "weight_decay": self.weight_decay}

    @property
    def state_slots(self) -> int:
        """Number of state arrays allocated per parameter once training starts.

        Used by :func:`neuralpy.profiling.memory.estimate_training_memory` to
        estimate optimizer memory for an optimizer that has not been stepped
        yet.  Stateless optimizers (e.g. plain SGD) report ``0``.
        """
        return 0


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

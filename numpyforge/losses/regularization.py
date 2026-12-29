"""L1 / L2 regularization penalties computed over model parameters."""

from __future__ import annotations

import numpy as np

from ..core.parameter import Parameter
from ..utils.validation import check_nonnegative_finite


def _iter_parameters(target):
    if isinstance(target, Parameter):
        return [target]
    if hasattr(target, "parameters") and callable(target.parameters):
        return list(target.parameters())
    result = []
    for item in target:
        if isinstance(item, Parameter):
            result.append(item)
        elif hasattr(item, "parameters"):
            result.extend(item.parameters())
        else:
            raise TypeError(f"Expected Parameter, Module or iterable thereof, got {type(item).__name__}")
    return result


class L1Regularizer:
    """L1 penalty ``strength * sum(|w|)`` applied to parameters with ``decay=True``."""

    def __init__(self, strength: float = 0.01, decay_only: bool = True):
        strength = check_nonnegative_finite(strength, "strength")
        self.strength = strength
        self.decay_only = bool(decay_only)

    def _selected(self, target):
        for p in _iter_parameters(target):
            if not p.requires_grad:
                continue
            if self.decay_only and not p.decay:
                continue
            yield p

    def loss(self, target) -> float:
        return float(self.strength * sum(np.sum(np.abs(p.data)) for p in self._selected(target)))

    def add_grads(self, target) -> float:
        for p in self._selected(target):
            p.grad += self.strength * np.sign(p.data)
        return self.loss(target)

    def __call__(self, target) -> float:
        return self.add_grads(target)


class L2Regularizer:
    """L2 penalty ``0.5 * strength * sum(w ** 2)`` (weight decay regularizer)."""

    def __init__(self, strength: float = 0.01, decay_only: bool = True):
        strength = check_nonnegative_finite(strength, "strength")
        self.strength = strength
        self.decay_only = bool(decay_only)

    def _selected(self, target):
        for p in _iter_parameters(target):
            if not p.requires_grad:
                continue
            if self.decay_only and not p.decay:
                continue
            yield p

    def loss(self, target) -> float:
        return float(0.5 * self.strength * sum(np.sum(p.data * p.data) for p in self._selected(target)))

    def add_grads(self, target) -> float:
        for p in self._selected(target):
            p.grad += self.strength * p.data
        return self.loss(target)

    def __call__(self, target) -> float:
        return self.add_grads(target)


WeightDecay = L2Regularizer


def l1_penalty(parameters, strength: float = 1.0) -> float:
    """Pure L1 penalty value (no gradient side effects)."""
    strength = check_nonnegative_finite(strength, "strength")
    return float(strength * sum(np.sum(np.abs(p.data)) for p in _iter_parameters(parameters)))


def l2_penalty(parameters, strength: float = 1.0) -> float:
    """Pure L2 penalty value ``0.5 * strength * sum(w ** 2)``."""
    strength = check_nonnegative_finite(strength, "strength")
    return float(0.5 * strength * sum(np.sum(p.data * p.data) for p in _iter_parameters(parameters)))


__all__ = ["L1Regularizer", "L2Regularizer", "WeightDecay", "l1_penalty", "l2_penalty"]

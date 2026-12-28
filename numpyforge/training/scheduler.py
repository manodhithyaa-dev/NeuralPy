"""Learning-rate schedulers (stepped once per epoch by the Trainer)."""

from __future__ import annotations

import math

import numpy as np


class LRScheduler:
    """Base class for epoch-based learning-rate schedulers.

    The scheduler stores the optimizer's initial learning rate as ``base_lr``.
    Subclasses implement :meth:`get_lr` using ``self.last_epoch`` (0 at
    construction, incremented by one on every :meth:`step` call).
    """

    def __init__(self, optimizer):
        if not hasattr(optimizer, "lr"):
            raise TypeError("scheduler requires an optimizer with an 'lr' attribute")
        self.optimizer = optimizer
        self.base_lr = float(optimizer.lr)
        self.last_epoch = 0

    def get_lr(self) -> float:
        raise NotImplementedError

    def step(self, metric=None):
        self.last_epoch += 1
        self.optimizer.lr = float(self.get_lr())
        return self.optimizer.lr

    def get_last_lr(self) -> float:
        return float(self.optimizer.lr)

    # ---- state management (for checkpoint recovery) ----
    def state_dict(self) -> dict:
        state = {"scheduler": type(self).__name__}
        for key, value in self.__dict__.items():
            if key == "optimizer":
                continue
            if isinstance(value, (int, float, bool, str)) or value is None:
                state[key] = value
        return state

    def load_state_dict(self, state: dict) -> "LRScheduler":
        if state.get("scheduler") not in (None, type(self).__name__):
            raise ValueError(
                f"scheduler state is for '{state.get('scheduler')}', not '{type(self).__name__}'"
            )
        for key, value in state.items():
            if key == "scheduler":
                continue
            # ``base_lr`` is part of the saved schedule state: restoring it
            # keeps the post-resume learning-rate trajectory identical even if
            # the freshly constructed scheduler's optimizer started at a
            # different learning rate.
            if hasattr(self, key):
                setattr(self, key, value)
        return self


class StepLR(LRScheduler):
    """Multiply the learning rate by ``gamma`` every ``step_size`` epochs."""

    def __init__(self, optimizer, step_size: int, gamma: float = 0.1):
        super().__init__(optimizer)
        if isinstance(step_size, (bool, np.bool_)) or not isinstance(step_size, (int, np.integer)) or step_size <= 0:
            raise ValueError(f"step_size must be a positive integer, got {step_size!r}")
        gamma = float(gamma)
        if gamma <= 0:
            raise ValueError(f"gamma must be positive, got {gamma}")
        self.step_size = int(step_size)
        self.gamma = gamma

    def get_lr(self) -> float:
        return self.base_lr * (self.gamma ** (self.last_epoch // self.step_size))


class ExponentialLR(LRScheduler):
    """Multiply the learning rate by ``gamma`` every epoch."""

    def __init__(self, optimizer, gamma: float):
        super().__init__(optimizer)
        gamma = float(gamma)
        if gamma <= 0:
            raise ValueError(f"gamma must be positive, got {gamma}")
        self.gamma = gamma

    def get_lr(self) -> float:
        return self.base_lr * (self.gamma ** self.last_epoch)


class CosineAnnealingLR(LRScheduler):
    """Cosine annealing from ``base_lr`` to ``eta_min`` over ``T_max`` epochs."""

    def __init__(self, optimizer, T_max: int, eta_min: float = 0.0):
        super().__init__(optimizer)
        if isinstance(T_max, (bool, np.bool_)) or not isinstance(T_max, (int, np.integer)) or T_max <= 0:
            raise ValueError(f"T_max must be a positive integer, got {T_max!r}")
        eta_min = float(eta_min)
        if eta_min < 0:
            raise ValueError(f"eta_min must be non-negative, got {eta_min}")
        self.T_max = int(T_max)
        self.eta_min = eta_min

    def get_lr(self) -> float:
        t = min(self.last_epoch, self.T_max)
        return self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (1.0 + math.cos(math.pi * t / self.T_max))


class ReduceLROnPlateau(LRScheduler):
    """Reduce the learning rate when a monitored metric stops improving.

    Call ``step(metric)`` with the validation metric after each epoch.
    After ``patience`` epochs without an improvement larger than
    ``min_delta`` the learning rate is multiplied by ``factor``.
    """

    def __init__(
        self,
        optimizer,
        factor: float = 0.1,
        patience: int = 10,
        min_delta: float = 1e-4,
        mode: str = "min",
        cooldown: int = 0,
        min_lr: float = 0.0,
        threshold: float | None = None,
    ):
        super().__init__(optimizer)
        factor = float(factor)
        if not 0.0 < factor < 1.0:
            raise ValueError(f"factor must be in (0, 1), got {factor}")
        if isinstance(patience, (bool, np.bool_)) or not isinstance(patience, (int, np.integer)) or patience < 0:
            raise ValueError(f"patience must be a non-negative integer, got {patience!r}")
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
        self.factor = factor
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode
        self.cooldown = int(cooldown)
        self.cooldown_counter = 0
        self.min_lr = float(min_lr)
        self.threshold = threshold
        self.best = float("inf") if mode == "min" else float("-inf")
        self.num_bad_epochs = 0
        self.num_reductions = 0

    def _is_better(self, value: float) -> bool:
        if self.mode == "min":
            return value < self.best - self.min_delta
        return value > self.best + self.min_delta

    def step(self, metric=None):
        if metric is None:
            raise ValueError("ReduceLROnPlateau.step(metric) requires the monitored metric value")
        metric = float(metric)
        if not np.isfinite(metric):
            metric = float("inf") if self.mode == "min" else float("-inf")
        self.last_epoch += 1
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.num_bad_epochs = 0
        elif self._is_better(metric):
            self.best = metric
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1
        if self.num_bad_epochs > self.patience:
            old_lr = self.optimizer.lr
            new_lr = max(old_lr * self.factor, self.min_lr)
            if new_lr < old_lr - 1e-15:
                self.optimizer.lr = float(new_lr)
                self.num_reductions += 1
            self.cooldown_counter = self.cooldown
            self.num_bad_epochs = 0
        return self.optimizer.lr

    def load_state_dict(self, state: dict) -> "ReduceLROnPlateau":
        super().load_state_dict(state)
        if "best" not in state:
            self.best = float("inf") if self.mode == "min" else float("-inf")
        return self


class WarmupLR(LRScheduler):
    """Linear warmup over ``warmup_epochs`` followed by an optional scheduler.

    During warmup the learning rate moves linearly from
    ``base_lr * start_factor`` to ``base_lr``.  Afterwards, if ``after`` is
    provided (e.g. :class:`CosineAnnealingLR` sharing the same optimizer), its
    step is delegated to; otherwise the learning rate stays at ``base_lr``.
    """

    def __init__(self, optimizer, warmup_epochs: int, start_factor: float = 0.0, after: LRScheduler | None = None):
        super().__init__(optimizer)
        if isinstance(warmup_epochs, (bool, np.bool_)) or not isinstance(warmup_epochs, (int, np.integer)) or warmup_epochs < 0:
            raise ValueError(f"warmup_epochs must be a non-negative integer, got {warmup_epochs!r}")
        start_factor = float(start_factor)
        if not 0.0 <= start_factor <= 1.0:
            raise ValueError(f"start_factor must be in [0, 1], got {start_factor}")
        if after is not None and getattr(after, "optimizer", None) is not optimizer:
            raise ValueError("'after' scheduler must share the same optimizer")
        self.warmup_epochs = int(warmup_epochs)
        self.start_factor = start_factor
        self.after = after
        if self.warmup_epochs > 0:
            optimizer.lr = self.base_lr * self.start_factor

    def step(self, metric=None):
        self.last_epoch += 1
        if self.last_epoch <= self.warmup_epochs:
            frac = self.last_epoch / self.warmup_epochs
            self.optimizer.lr = float(self.base_lr * (self.start_factor + (1.0 - self.start_factor) * frac))
        elif self.after is not None:
            self.after.step(metric)
            self.optimizer.lr = self.after.get_last_lr()
        else:
            self.optimizer.lr = float(self.base_lr)
        return self.optimizer.lr

    def state_dict(self) -> dict:
        state = super().state_dict()
        state["after"] = None if self.after is None else self.after.state_dict()
        return state

    def load_state_dict(self, state: dict) -> "WarmupLR":
        after_state = state.get("after")
        super().load_state_dict({k: v for k, v in state.items() if k != "after"})
        if self.after is not None and after_state is not None:
            self.after.load_state_dict(after_state)
        return self


__all__ = [
    "LRScheduler",
    "StepLR",
    "ExponentialLR",
    "CosineAnnealingLR",
    "ReduceLROnPlateau",
    "WarmupLR",
]

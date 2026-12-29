"""Early stopping callback with best-weight restoration."""

from __future__ import annotations

import numpy as np

from .callbacks import Callback, _validation_pending, metric_improved, resolve_monitor_mode


class EarlyStopping(Callback):
    """Stop training when a monitored metric stops improving.

    Parameters
    ----------
    monitor : str
        History key to monitor, e.g. ``"val_loss"`` (default) or
        ``"val_accuracy"``.
    patience : int
        Number of epochs with no improvement after which training stops.
        ``patience=0`` stops at the first non-improving epoch.
    min_delta : float
        Minimum absolute change counted as an improvement.
    mode : {"auto", "min", "max"}
        ``"auto"`` chooses ``min`` for loss-like metrics and ``max`` otherwise.
    restore_best_weights : bool
        Restore the weights from the best epoch when training ends.
    baseline : float, optional
        If given, training stops if no epoch beats this baseline value.
    """

    def __init__(
        self,
        monitor: str = "val_loss",
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = "auto",
        restore_best_weights: bool = True,
        baseline: float | None = None,
        verbose: int = 0,
    ):
        if isinstance(patience, bool) or not isinstance(patience, int) or patience < 0:
            raise ValueError(f"patience must be a non-negative integer, got {patience!r}")
        min_delta = float(min_delta)
        if not np.isfinite(min_delta) or min_delta < 0:
            raise ValueError(f"min_delta must be finite and non-negative, got {min_delta}")
        self.monitor = monitor
        self.patience = patience
        self.min_delta = float(min_delta)
        self.mode = resolve_monitor_mode(mode, monitor)
        self.restore_best_weights = bool(restore_best_weights)
        if baseline is not None:
            baseline = float(baseline)
            if not np.isfinite(baseline):
                raise ValueError(f"baseline must be finite, got {baseline}")
        self.baseline = baseline
        self.verbose = int(verbose)
        self.best = None
        self.best_epoch = None
        self.wait = 0
        self.best_weights = None
        self.stopped_epoch = None

    def on_train_begin(self, trainer):
        self.best = None
        self.best_epoch = None
        self.wait = 0
        self.best_weights = None
        self.stopped_epoch = None

    def get_checkpoint_state(self) -> dict:
        """Scalar state saved in training checkpoints (best weights are in the model state)."""
        return {
            "best": self.best,
            "best_epoch": self.best_epoch,
            "wait": self.wait,
            "stopped_epoch": self.stopped_epoch,
        }

    def set_checkpoint_state(self, state: dict) -> None:
        self.best = state.get("best")
        self.best_epoch = state.get("best_epoch")
        self.wait = int(state.get("wait", 0))
        self.stopped_epoch = state.get("stopped_epoch")
        # Best weights will be re-captured from the (restored) model on the next improvement.
        self.best_weights = None

    def _is_improved(self, value: float) -> bool:
        if self.baseline is not None and self.best is None:
            better_than_baseline = value < self.baseline if self.mode == "min" else value > self.baseline
            if not better_than_baseline:
                return False
        return metric_improved(value, self.best, self.mode, self.min_delta)

    def on_epoch_end(self, trainer):
        values = trainer.history.get(self.monitor)
        if not values:
            if _validation_pending(trainer):
                # Validation has not run yet (e.g. validation_freq > 1); the
                # monitored metric will appear on the first validation epoch.
                return
            raise ValueError(
                f"EarlyStopping monitor '{self.monitor}' not found in history keys {sorted(trainer.history)}"
            )
        current = float(values[-1])
        if not np.isfinite(current):
            # The monitored metric was not computed this epoch (e.g. a
            # validation metric when ``validation_freq > 1``); do not advance
            # the patience counter on a padded value.
            return
        if self._is_improved(current):
            self.best = current
            self.best_epoch = trainer.epoch
            self.wait = 0
            if self.restore_best_weights:
                self.best_weights = {k: v.copy() for k, v in trainer.model.state_dict().items()}
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped_epoch = trainer.epoch
                trainer.stop_training = True
                if self.verbose:
                    print(f"EarlyStopping: stopping at epoch {trainer.epoch} (best epoch {self.best_epoch})")

    def on_train_end(self, trainer):
        if self.restore_best_weights and self.best_weights is not None:
            trainer.model.load_state_dict(self.best_weights, strict=True)


__all__ = ["EarlyStopping"]

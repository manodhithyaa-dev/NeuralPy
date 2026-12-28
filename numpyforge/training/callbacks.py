"""Training callbacks: base class, checkpointing, logging and lambda callbacks."""

from __future__ import annotations

import csv
import os

import numpy as np

from ..core.serialization import save_model


def resolve_monitor_mode(mode: str, monitor: str) -> str:
    if mode == "auto":
        return "min" if ("loss" in monitor or "error" in monitor or "mse" in monitor or "mae" in monitor) else "max"
    if mode in ("min", "max"):
        return mode
    raise ValueError(f"mode must be 'auto', 'min' or 'max', got {mode!r}")


def metric_improved(current: float, best: float | None, mode: str, min_delta: float) -> bool:
    if best is None:
        return True
    if mode == "min":
        return current < best - min_delta
    return current > best + min_delta


class Callback:
    """Base callback. Override the hooks you need; all hooks are optional."""

    def on_train_begin(self, trainer):
        pass

    def on_epoch_begin(self, trainer):
        pass

    def on_batch_end(self, trainer, logs: dict):
        pass

    def on_epoch_end(self, trainer):
        pass

    def on_train_end(self, trainer):
        pass


class LambdaCallback(Callback):
    """Create a callback from plain functions."""

    def __init__(self, on_train_begin=None, on_epoch_begin=None, on_batch_end=None, on_epoch_end=None, on_train_end=None):
        self._hooks = {
            "on_train_begin": on_train_begin,
            "on_epoch_begin": on_epoch_begin,
            "on_batch_end": on_batch_end,
            "on_epoch_end": on_epoch_end,
            "on_train_end": on_train_end,
        }
        for name, fn in self._hooks.items():
            if fn is not None and not callable(fn):
                raise TypeError(f"{name} must be callable or None")

    def on_train_begin(self, trainer):
        if self._hooks["on_train_begin"]:
            self._hooks["on_train_begin"](trainer)

    def on_epoch_begin(self, trainer):
        if self._hooks["on_epoch_begin"]:
            self._hooks["on_epoch_begin"](trainer)

    def on_batch_end(self, trainer, logs):
        if self._hooks["on_batch_end"]:
            self._hooks["on_batch_end"](trainer, logs)

    def on_epoch_end(self, trainer):
        if self._hooks["on_epoch_end"]:
            self._hooks["on_epoch_end"](trainer)

    def on_train_end(self, trainer):
        if self._hooks["on_train_end"]:
            self._hooks["on_train_end"](trainer)


class ModelCheckpoint(Callback):
    """Save the model archive whenever a monitored metric improves.

    Parameters
    ----------
    filepath : str or os.PathLike
        Destination path (``.npz`` is appended when no suffix is given).
        ``{epoch}`` and ``{<monitor>}`` placeholders are formatted.
    monitor : str
        History key to monitor (e.g. ``"val_loss"`` or ``"val_accuracy"``).
    save_best_only : bool
        If ``True`` (default) only save on improvement.
    min_delta : float
        Minimum improvement to count as better.
    """

    def __init__(
        self,
        filepath,
        monitor: str = "val_loss",
        mode: str = "auto",
        save_best_only: bool = True,
        min_delta: float = 0.0,
        verbose: int = 0,
    ):
        self.filepath = os.fspath(filepath)
        self.monitor = monitor
        self.mode = resolve_monitor_mode(mode, monitor)
        self.save_best_only = bool(save_best_only)
        self.min_delta = float(min_delta)
        self.verbose = int(verbose)
        self.best = None
        self.best_epoch = None
        self.saved_paths = []

    def on_train_begin(self, trainer):
        self.best = None
        self.best_epoch = None
        self.saved_paths = []

    def get_checkpoint_state(self) -> dict:
        return {"best": self.best, "best_epoch": self.best_epoch}

    def set_checkpoint_state(self, state: dict) -> None:
        self.best = state.get("best")
        self.best_epoch = state.get("best_epoch")

    def _format_path(self, trainer, value: float) -> str:
        try:
            return self.filepath.format(epoch=trainer.epoch, **{self.monitor: value})
        except (KeyError, IndexError, ValueError) as exc:
            raise ValueError(f"Could not format checkpoint filepath {self.filepath!r}: {exc}") from exc

    def on_epoch_end(self, trainer):
        values = trainer.history.get(self.monitor)
        if not values:
            raise ValueError(
                f"ModelCheckpoint monitor '{self.monitor}' not found in history keys {sorted(trainer.history)}"
            )
        value = values[-1]
        if value is None:
            return
        value = float(value)
        improved = metric_improved(value, self.best, self.mode, self.min_delta)
        if improved:
            self.best = value
            self.best_epoch = trainer.epoch
        if self.save_best_only and not improved:
            return
        path = self._format_path(trainer, value)
        saved = save_model(trainer.model, path, include_optimizer=True)
        self.saved_paths.append(saved)
        if self.verbose:
            print(f"ModelCheckpoint: saved {saved} (epoch {trainer.epoch}, {self.monitor}={value:.6g})")


class CSVLogger(Callback):
    """Append one row of history values per epoch to a CSV file."""

    def __init__(self, filename, separator: str = ",", append: bool = False):
        self.filename = os.fspath(filename)
        self.separator = separator
        self.append = bool(append)
        self._header_written = False
        self._keys = None

    def on_train_begin(self, trainer):
        self._header_written = False
        self._keys = None
        directory = os.path.dirname(self.filename)
        if directory:
            os.makedirs(directory, exist_ok=True)
        if self.append and os.path.exists(self.filename):
            # Reuse the existing header so appended rows line up with it.
            with open(self.filename, "r", newline="", encoding="utf-8") as fh:
                reader = csv.reader(fh, delimiter=self.separator)
                header = next(reader, None)
            if header:
                self._keys = header[1:]
                self._header_written = True
                return
        with open(self.filename, "w", newline="", encoding="utf-8"):
            pass

    def on_epoch_end(self, trainer):
        if not self._header_written:
            self._keys = list(trainer.history.keys())
            with open(self.filename, "a", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh, delimiter=self.separator)
                writer.writerow(["epoch"] + self._keys)
            self._header_written = True
        with open(self.filename, "a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh, delimiter=self.separator)
            row = [trainer.epoch]
            for k in self._keys:
                values = trainer.history.get(k)
                row.append(values[-1] if values else "")
            writer.writerow(row)


class BatchProgressCallback(Callback):
    """Print a compact progress line every ``print_every`` batches."""

    def __init__(self, print_every: int = 50):
        if isinstance(print_every, bool) or not isinstance(print_every, (int, np.integer)) or print_every <= 0:
            raise ValueError(f"print_every must be a positive integer, got {print_every!r}")
        self.print_every = int(print_every)

    def on_batch_end(self, trainer, logs):
        step = logs.get("batch", 0)
        total = logs.get("num_batches", 0)
        if step % self.print_every == 0 or step == total:
            print(
                f"  epoch {trainer.epoch} batch {step}/{total} "
                f"loss={logs.get('loss', float('nan')):.4f}"
            )


__all__ = [
    "Callback",
    "LambdaCallback",
    "ModelCheckpoint",
    "CSVLogger",
    "BatchProgressCallback",
    "resolve_monitor_mode",
    "metric_improved",
]

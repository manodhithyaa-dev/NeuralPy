"""Full training checkpoints: model, optimizer, scheduler, callbacks, history, RNG."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core.serialization import (
    _META_KEY,
    _OPT_PREFIX,
    _STATE_PREFIX,
    _flatten_optimizer_state,
    _json_default,
    _model_metadata,
    _read_archive,
    _resolve_save_path,
    _unflatten_optimizer_state,
    load_model_weights,
)
from .callbacks import Callback, metric_improved, resolve_monitor_mode

CHECKPOINT_FORMAT = "numpyforge.checkpoint"


def save_training_checkpoint(
    path,
    model,
    optimizer=None,
    scheduler=None,
    epoch: int = 0,
    history: dict | None = None,
    callbacks=None,
    rng=None,
    extra: dict | None = None,
    include_optimizer: bool = True,
) -> str:
    """Write a complete training checkpoint and return the path written.

    The checkpoint contains model weights and config, optimizer state,
    scheduler state, scalar callback state (e.g. EarlyStopping), the training
    history, the trainer RNG state and the epoch number.
    """
    arrays = {f"{_STATE_PREFIX}{k}": np.asarray(v) for k, v in model.state_dict().items()}
    optimizer = optimizer if optimizer is not None else getattr(model, "optimizer", None)
    if include_optimizer and optimizer is not None:
        arrays.update(_flatten_optimizer_state(optimizer))
    cb_states = []
    for i, cb in enumerate(callbacks or []):
        if hasattr(cb, "get_checkpoint_state"):
            cb_states.append({"index": i, "type": type(cb).__name__, "state": cb.get_checkpoint_state()})
    meta = {
        "format": CHECKPOINT_FORMAT,
        "format_version": 1,
        "epoch": int(epoch),
        "history": history or {},
        "model": _model_metadata(model),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "callbacks": cb_states,
        "rng_state": None if rng is None else rng.bit_generator.state,
        "extra": extra or {},
    }
    arrays[_META_KEY] = np.array(json.dumps(meta, default=_json_default))
    out_path = _resolve_save_path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as fh:
        np.savez(fh, **arrays)
    return str(out_path)


def load_training_checkpoint(
    path,
    model,
    optimizer=None,
    scheduler=None,
    callbacks=None,
    load_optimizer: bool = True,
    rng=None,
    strict: bool = True,
) -> dict:
    """Restore a training checkpoint into ``model`` (and friends).

    Callbacks are restored by position and type: a callback receives state
    only if a callback with the same class name sits at the same index.

    Returns
    -------
    dict with keys ``epoch``, ``history``, ``extra``, ``meta`` and
    ``callbacks_restored``.
    """
    arrays, meta, resolved = _read_archive(path)
    if meta is None or meta.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"'{resolved}' is not a NumPyForge training checkpoint")
    load_model_weights(model, resolved, strict=strict, load_optimizer=False)
    optimizer = optimizer if optimizer is not None else getattr(model, "optimizer", None)
    opt_arrays = {k: v for k, v in arrays.items() if k.startswith(_OPT_PREFIX)}
    if load_optimizer and optimizer is not None and opt_arrays:
        payload = {"state": _unflatten_optimizer_state(opt_arrays)}
        opt_meta = (meta.get("model") or {}).get("optimizer") or {}
        if opt_meta.get("type") not in (None, type(optimizer).__name__):
            raise ValueError(
                f"Checkpoint optimizer '{opt_meta.get('type')}' does not match '{type(optimizer).__name__}'"
            )
        for key in ("lr", "weight_decay"):
            if key in opt_meta.get("config", {}):
                payload[key] = opt_meta["config"][key]
        optimizer.load_state_dict(payload)
    if scheduler is not None and meta.get("scheduler") is not None:
        scheduler.load_state_dict(meta["scheduler"])
    restored = []
    saved_cb = {item["index"]: item for item in meta.get("callbacks", [])}
    for i, cb in enumerate(callbacks or []):
        item = saved_cb.get(i)
        if item is None or item["type"] != type(cb).__name__ or not hasattr(cb, "set_checkpoint_state"):
            continue
        cb.set_checkpoint_state(item["state"])
        restored.append(type(cb).__name__)
    if rng is not None and meta.get("rng_state") is not None:
        rng.bit_generator.state = meta["rng_state"]
    return {
        "epoch": int(meta.get("epoch", 0)),
        "history": meta.get("history", {}),
        "extra": meta.get("extra", {}),
        "meta": meta,
        "callbacks_restored": restored,
    }


class CheckpointManager(Callback):
    """Periodically save training checkpoints and prune old ones.

    Saves ``<directory>/checkpoint-{epoch:04d}.npz`` every ``every`` epochs
    and keeps at most ``max_to_keep`` epoch files (the latest is always kept).
    """

    def __init__(self, directory, every: int = 1, max_to_keep: int = 3, prefix: str = "checkpoint"):
        if isinstance(every, bool) or not isinstance(every, int) or every <= 0:
            raise ValueError(f"every must be a positive integer, got {every!r}")
        if isinstance(max_to_keep, bool) or not isinstance(max_to_keep, int) or max_to_keep <= 0:
            raise ValueError(f"max_to_keep must be a positive integer, got {max_to_keep!r}")
        self.directory = Path(directory)
        self.every = every
        self.max_to_keep = max_to_keep
        self.prefix = prefix
        self.saved = []

    def on_train_begin(self, trainer):
        self.directory.mkdir(parents=True, exist_ok=True)

    def on_epoch_end(self, trainer):
        if trainer.epoch % self.every != 0:
            return
        path = self.directory / f"{self.prefix}-{trainer.epoch:04d}.npz"
        saved = trainer.save_checkpoint(path)
        self.saved.append(saved)
        epoch_files = sorted(self.directory.glob(f"{self.prefix}-*.npz"))
        for old in epoch_files[: max(0, len(epoch_files) - self.max_to_keep)]:
            try:
                old.unlink()
            except FileNotFoundError:  # pragma: no cover - race with external cleanup
                pass


class BestModelCheckpoint(Callback):
    """Save a full training checkpoint whenever ``monitor`` improves."""

    def __init__(self, filepath, monitor: str = "val_loss", mode: str = "auto", min_delta: float = 0.0):
        self.filepath = str(filepath)
        self.monitor = monitor
        self.mode = resolve_monitor_mode(mode, monitor)
        self.min_delta = float(min_delta)
        self.best = None
        self.best_epoch = None
        self.best_path = None

    def on_train_begin(self, trainer):
        self.best = None
        self.best_epoch = None

    def get_checkpoint_state(self) -> dict:
        return {"best": self.best, "best_epoch": self.best_epoch}

    def set_checkpoint_state(self, state: dict) -> None:
        self.best = state.get("best")
        self.best_epoch = state.get("best_epoch")

    def on_epoch_end(self, trainer):
        values = trainer.history.get(self.monitor)
        if not values:
            raise ValueError(f"BestModelCheckpoint monitor '{self.monitor}' not found in history")
        value = values[-1]
        if value is None:
            return
        value = float(value)
        if metric_improved(value, self.best, self.mode, self.min_delta):
            self.best = value
            self.best_epoch = trainer.epoch
            self.best_path = trainer.save_checkpoint(self.filepath)


__all__ = [
    "CHECKPOINT_FORMAT",
    "save_training_checkpoint",
    "load_training_checkpoint",
    "CheckpointManager",
    "BestModelCheckpoint",
]

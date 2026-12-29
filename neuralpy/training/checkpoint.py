"""Full training checkpoints: model, optimizer, scheduler, callbacks, history, RNG."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core.serialization import (
    _MASK_PREFIX,
    _META_KEY,
    _OPT_PREFIX,
    _STATE_PREFIX,
    _flatten_optimizer_state,
    _json_default,
    _model_metadata,
    _optimizer_config_updates,
    _optimizer_to_meta,
    _read_archive,
    _resolve_save_path,
    _unflatten_optimizer_state,
    load_model_weights,
)
from .callbacks import Callback, _validation_pending, metric_improved, resolve_monitor_mode

CHECKPOINT_FORMAT = "neuralpy.checkpoint"
# Historical identifier written before the NumPyForge -> NeuralPy rename.
_LEGACY_CHECKPOINT_FORMATS = frozenset({"numpyforge.checkpoint"})


def _validate_scheduler_state(scheduler, state) -> None:
    from .scheduler import _validate_scheduler_state_dict

    try:
        _validate_scheduler_state_dict(scheduler, state)
    except ValueError:
        raise


def _validate_callback_state(cb, state) -> None:
    if not isinstance(state, dict):
        raise ValueError(f"Corrupted callback state for {type(cb).__name__}: expected a dict")
    for key, value in state.items():
        if not isinstance(key, str):
            raise ValueError("Corrupted callback state: keys must be strings")
        if value is not None and not isinstance(value, (bool, int, float, str, np.integer, np.floating)):
            raise ValueError(
                f"Corrupted callback state field '{key}' for {type(cb).__name__}: "
                f"expected a scalar, got {type(value).__name__}"
            )
    name = type(cb).__name__
    if name == "EarlyStopping":
        if "wait" in state:
            wait = state["wait"]
            if isinstance(wait, (bool, np.bool_)) or not isinstance(wait, (int, np.integer)):
                raise ValueError("Corrupted EarlyStopping callback state: 'wait' must be an integer")
        for key in ("best_epoch", "stopped_epoch"):
            if state.get(key) is not None:
                val = state[key]
                if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
                    raise ValueError(f"Corrupted EarlyStopping callback state: '{key}' must be an integer or None")
    elif name in ("ModelCheckpoint", "BestModelCheckpoint"):
        if state.get("best_epoch") is not None:
            val = state["best_epoch"]
            if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
                raise ValueError(f"Corrupted {name} callback state: 'best_epoch' must be an integer or None")


def _validate_rng_state(rng_state) -> None:
    if rng_state is None:
        return
    if not isinstance(rng_state, dict):
        raise ValueError(f"Corrupted RNG state: expected a dict, got {type(rng_state).__name__}")
    try:
        probe = np.random.default_rng(0)
        probe.bit_generator.state = rng_state
    except Exception as exc:  # numpy raises several error types for malformed state
        raise ValueError(f"Corrupted RNG state in checkpoint: {exc}") from exc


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
    # Pruning masks are not part of state_dict; store them so restored models
    # retain their masks through load_model_weights (which treats them as
    # authoritative when present).
    for name, param in model.named_parameters():
        mask = getattr(param, "mask", None)
        if mask is not None:
            arrays[f"{_MASK_PREFIX}{name}"] = np.asarray(mask, dtype=bool)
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
    if include_optimizer and optimizer is not None:
        # Serialize the optimizer that actually produced the flattened state,
        # which may be an explicit override of ``model.optimizer``.
        meta["model"]["optimizer"] = _optimizer_to_meta(optimizer)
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
    if meta is None or meta.get("format") not in (
        {CHECKPOINT_FORMAT} | _LEGACY_CHECKPOINT_FORMATS
    ):
        raise ValueError(f"'{resolved}' is not a NeuralPy training checkpoint")
    optimizer = optimizer if optimizer is not None else getattr(model, "optimizer", None)
    opt_arrays = {k: v for k, v in arrays.items() if k.startswith(_OPT_PREFIX)}
    # Validate everything that can fail before mutating the model/optimizer/
    # scheduler/callbacks/RNG so a rejected checkpoint is atomic.
    epoch = meta.get("epoch", 0)
    if isinstance(epoch, (bool, np.bool_)) or not isinstance(epoch, (int, np.integer)) or epoch < 0:
        raise ValueError(f"Corrupted checkpoint epoch: expected a non-negative integer, got {epoch!r}")
    epoch = int(epoch)
    history = meta.get("history", {})
    if history is None:
        history = {}
    if not isinstance(history, dict) or any(not isinstance(v, list) for v in history.values()):
        raise ValueError("Corrupted checkpoint history: expected a dict of lists")
    extra = meta.get("extra", {})
    if extra is None:
        extra = {}
    if not isinstance(extra, dict):
        raise ValueError(f"Corrupted checkpoint extra metadata: expected a dict, got {type(extra).__name__}")
    model_meta = meta.get("model", {})
    if model_meta is None:
        model_meta = {}
    if not isinstance(model_meta, dict):
        raise ValueError("Corrupted checkpoint model metadata: expected a dict")
    opt_meta = model_meta.get("optimizer")
    if opt_meta is not None and not isinstance(opt_meta, dict):
        raise ValueError("Corrupted checkpoint optimizer metadata: expected a dict")
    opt_payload = None
    opt_config_updates = None
    if load_optimizer and optimizer is not None and (opt_arrays or opt_meta is not None):
        if opt_meta is not None and opt_meta.get("type") not in (None, type(optimizer).__name__):
            raise ValueError(
                f"Checkpoint optimizer '{opt_meta.get('type')}' does not match '{type(optimizer).__name__}'"
            )
        opt_payload = {"state": _unflatten_optimizer_state(opt_arrays)}
        if opt_meta is not None:
            cfg = opt_meta.get("config", {})
            if cfg is None:
                cfg = {}
            if not isinstance(cfg, dict):
                raise ValueError("Corrupted checkpoint optimizer config: expected a dict")
            opt_config_updates = _optimizer_config_updates(opt_meta)
            for key in ("lr", "weight_decay"):
                if key in cfg:
                    opt_payload[key] = cfg[key]
        from ..core.serialization import _prepare_optimizer_payload

        opt_payload = _prepare_optimizer_payload(model, opt_payload)
    sched_state = meta.get("scheduler")
    if scheduler is not None and sched_state is not None:
        _validate_scheduler_state(scheduler, sched_state)
    saved_cb_raw = meta.get("callbacks", [])
    if saved_cb_raw is None:
        saved_cb_raw = []
    if not isinstance(saved_cb_raw, list):
        raise ValueError("Corrupted checkpoint callbacks metadata: expected a list")
    saved_cb = {}
    for item in saved_cb_raw:
        if not isinstance(item, dict):
            raise ValueError("Corrupted checkpoint callback entry: expected a dict")
        if "index" not in item or "type" not in item or "state" not in item:
            raise ValueError("Corrupted checkpoint callback entry: missing index/type/state")
        idx = item["index"]
        if isinstance(idx, (bool, np.bool_)) or not isinstance(idx, (int, np.integer)) or idx < 0:
            raise ValueError(f"Corrupted checkpoint callback index: {idx!r}")
        if not isinstance(item["type"], str) or not item["type"]:
            raise ValueError("Corrupted checkpoint callback type")
        if not isinstance(item["state"], dict):
            raise ValueError("Corrupted checkpoint callback state: expected a dict")
        if int(idx) in saved_cb:
            raise ValueError(f"Duplicate callback index {idx} in checkpoint")
        saved_cb[int(idx)] = item
    matched_callbacks = []
    for i, cb in enumerate(callbacks or []):
        item = saved_cb.get(i)
        if item is None or item["type"] != type(cb).__name__ or not hasattr(cb, "set_checkpoint_state"):
            continue
        _validate_callback_state(cb, item["state"])
        matched_callbacks.append((cb, item["state"]))
    rng_state = meta.get("rng_state")
    _validate_rng_state(rng_state)
    load_model_weights(model, resolved, strict=strict, load_optimizer=False)
    if opt_payload is not None:
        optimizer.load_state_dict(opt_payload)
        if opt_config_updates:
            for key, value in opt_config_updates.items():
                setattr(optimizer, key, value)
    if scheduler is not None and sched_state is not None:
        scheduler.load_state_dict(sched_state)
    restored = []
    for cb, state in matched_callbacks:
        cb.set_checkpoint_state(state)
        restored.append(type(cb).__name__)
    if rng is not None and rng_state is not None:
        rng.bit_generator.state = rng_state
    return {
        "epoch": epoch,
        "history": history,
        "extra": extra,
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
        min_delta = float(min_delta)
        if not np.isfinite(min_delta) or min_delta < 0:
            raise ValueError(f"min_delta must be finite and non-negative, got {min_delta}")
        self.min_delta = min_delta
        self.best = None
        self.best_epoch = None
        self.best_path = None

    def on_train_begin(self, trainer):
        self.best = None
        self.best_epoch = None
        self.best_path = None

    def get_checkpoint_state(self) -> dict:
        return {"best": self.best, "best_epoch": self.best_epoch}

    def set_checkpoint_state(self, state: dict) -> None:
        self.best = state.get("best")
        self.best_epoch = state.get("best_epoch")

    def on_epoch_end(self, trainer):
        values = trainer.history.get(self.monitor)
        if not values:
            if _validation_pending(trainer):
                return
            raise ValueError(f"BestModelCheckpoint monitor '{self.monitor}' not found in history")
        value = values[-1]
        if value is None:
            return
        value = float(value)
        if not np.isfinite(value):
            # Not computed this epoch (e.g. validation_freq > 1); skip.
            return
        if metric_improved(value, self.best, self.mode, self.min_delta):
            path = trainer.save_checkpoint(self.filepath)
            # Record the improvement only after the checkpoint was written.
            self.best = value
            self.best_epoch = trainer.epoch
            self.best_path = path


__all__ = [
    "CHECKPOINT_FORMAT",
    "save_training_checkpoint",
    "load_training_checkpoint",
    "CheckpointManager",
    "BestModelCheckpoint",
]

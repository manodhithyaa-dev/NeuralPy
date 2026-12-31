"""The reusable mini-batch Trainer."""

from __future__ import annotations

import time

import numpy as np

from ..optimizers.base import clip_grad_norm_, clip_grad_value_
from ..utils.validation import check_finite_number, check_positive_finite
from .callbacks import Callback
from .checkpoint import CheckpointManager, load_training_checkpoint, save_training_checkpoint
from .early_stopping import EarlyStopping
from .metrics import evaluate_predictions
from .scheduler import ReduceLROnPlateau


class History(list):
    """Training history.

    Behaves like the list of per-epoch training losses (for backwards
    compatibility with the original ``fit`` return value) while also exposing
    ``history`` (dict of metric lists), ``epoch``, ``best`` and ``best_epoch``.
    """

    def __init__(self, params=None):
        super().__init__()
        self.epoch = []
        self.history = {}
        self.params = dict(params or {})
        self.best = None
        self.best_epoch = None
        self.stopped_epoch = None

    def record(self, epoch: int, logs: dict) -> None:
        """Append one epoch's logs, keeping every key aligned with ``epoch``.

        Keys absent for this epoch (for example validation metrics on a
        non-validation epoch when ``validation_freq > 1``) are padded with
        ``NaN``, and a key that first appears later is back-filled with ``NaN``
        for the earlier epochs.  ``history.history[key]`` therefore always has
        the same length as ``history.epoch`` for every key.
        """
        self.epoch.append(int(epoch))
        n_prev = len(self.epoch) - 1
        for key in logs:
            if key not in self.history:
                self.history[key] = [float("nan")] * n_prev
        for key in self.history:
            self.history[key].append(logs.get(key, float("nan")))
        self.append(logs.get("loss"))

    def replace(self, history_dict: dict, last_epoch: int | None = None) -> None:
        """Rebuild from a saved history dict (used when resuming a checkpoint)."""
        self.clear()
        self.history = {}
        self.epoch = []
        keys = list(history_dict.keys())
        n = len(history_dict.get("loss", [])) if "loss" in history_dict else 0
        for i in range(n):
            logs = {k: history_dict[k][i] for k in keys if i < len(history_dict[k])}
            self.record(i + 1, logs)
        if last_epoch is not None:
            self.epoch = list(range(1, last_epoch + 1))[: len(self)]


class Trainer:
    """Configurable mini-batch training loop.

    Features: shuffling, validation, gradient accumulation, gradient clipping,
    learning-rate scheduling, callbacks, early stopping, best-weight
    restoration, full checkpoint save/resume and progress reporting.
    """

    def __init__(
        self,
        model,
        optimizer=None,
        loss=None,
        *,
        epochs: int = 100,
        batch_size: int = 32,
        shuffle: bool = True,
        validation_data=None,
        validation_split: float = 0.0,
        validation_freq: int = 1,
        callbacks=None,
        scheduler=None,
        early_stopping=None,
        clip_norm: float | None = None,
        clip_value: float | None = None,
        gradient_accumulation_steps: int = 1,
        seed=None,
        verbose: int = 1,
        log_every: int = 10,
        restore_best_weights: bool = True,
        checkpoint_dir=None,
        checkpoint_every: int = 1,
        resume_from=None,
        l1: float | None = None,
        l2: float | None = None,
        parallel=None,
    ):
        if model is None:
            raise TypeError("Trainer requires a model")
        self.model = model
        if optimizer is not None or loss is not None or l1 is not None or l2 is not None:
            new_opt = optimizer if optimizer is not None else model.optimizer
            new_loss = loss if loss is not None else model.loss_fn
            new_l1 = model.l1 if l1 is None else l1
            new_l2 = model.l2 if l2 is None else l2
            model.compile(optimizer=new_opt, loss=new_loss, metrics=model.metrics, l1=new_l1, l2=new_l2)
        if model.loss_fn is None or model.optimizer is None:
            raise RuntimeError(
                "Model must be compiled before training: call model.compile(optimizer=..., loss=...) "
                "or pass optimizer and loss to Trainer."
            )
        self.optimizer = model.optimizer
        self.loss_fn = model.loss_fn
        self.epochs = self._positive_int(epochs, "epochs")
        self.batch_size = self._positive_int(batch_size, "batch_size")
        self.shuffle = bool(shuffle)
        self.validation_data = validation_data
        validation_split = check_finite_number(validation_split, "validation_split")
        if not 0.0 <= validation_split < 1.0:
            raise ValueError(f"validation_split must be in [0, 1), got {validation_split}")
        if validation_split > 0 and validation_data is not None:
            raise ValueError("Specify either validation_data or validation_split, not both")
        self.validation_split = validation_split
        self.validation_freq = self._positive_int(validation_freq, "validation_freq")
        #: Set by :meth:`train` once validation data has been resolved; lets
        #: callbacks distinguish "validation has not run yet" from "the
        #: monitored key does not exist".
        self.validation_active = False
        self.clip_norm = None if clip_norm is None else check_positive_finite(clip_norm, "clip_norm")
        self.clip_value = None if clip_value is None else check_positive_finite(clip_value, "clip_value")
        self.gradient_accumulation_steps = self._positive_int(
            gradient_accumulation_steps, "gradient_accumulation_steps"
        )
        self.rng = np.random.default_rng(seed)
        if isinstance(verbose, (bool, np.bool_)) or not isinstance(verbose, (int, np.integer)) or verbose < 0:
            raise ValueError(f"verbose must be a non-negative integer, got {verbose!r}")
        self.verbose = int(verbose)
        if log_every is not None and (isinstance(log_every, bool) or not isinstance(log_every, int) or log_every < 0):
            raise ValueError(f"log_every must be a non-negative integer or None, got {log_every!r}")
        self.log_every = log_every
        self.restore_best_weights = bool(restore_best_weights)
        self.scheduler = scheduler
        self.epoch = 0
        self.stop_training = False
        self.history = {}
        self._history_obj = None
        self.best_val_loss = None
        self.best_epoch = None
        self._best_state = None
        self._epochs_done_this_call = 0

        cbs = list(callbacks) if callbacks is not None else []
        if early_stopping is not None:
            if early_stopping is True:
                monitor = "val_loss" if validation_data is not None or validation_split > 0 else "loss"
                early_stopping = EarlyStopping(monitor=monitor)
            if not isinstance(early_stopping, Callback):
                raise TypeError("early_stopping must be an EarlyStopping/Callback instance, True or None")
            if early_stopping not in cbs:
                cbs.append(early_stopping)
        self.early_stopping = early_stopping if isinstance(early_stopping, EarlyStopping) else None
        if checkpoint_dir is not None:
            cbs.append(CheckpointManager(checkpoint_dir, every=checkpoint_every))
        for cb in cbs:
            if not isinstance(cb, Callback):
                raise TypeError(f"callbacks must be Callback instances, got {type(cb).__name__}")
        self.callbacks = cbs
        self._batch_callbacks = [cb for cb in cbs if type(cb).on_batch_end is not Callback.on_batch_end]
        self.checkpoint_dir = checkpoint_dir
        self.resume_from = resume_from
        if parallel is not None:
            if not hasattr(parallel, "accumulate_gradients"):
                raise TypeError(
                    "parallel must be a DataParallelRunner-like object with accumulate_gradients()"
                )
            runner_model = getattr(parallel, "model", None)
            if runner_model is not None and runner_model is not model:
                raise ValueError("parallel runner must wrap the same model instance passed to Trainer")
        self.parallel = parallel

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _positive_int(value, name):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
        return int(value)

    @staticmethod
    def _states_equal(left: dict, right: dict) -> bool:
        if left.keys() != right.keys():
            return False
        for key in left:
            a = np.asarray(left[key])
            b = np.asarray(right[key])
            if a.shape != b.shape or a.dtype != b.dtype:
                return False
            if np.issubdtype(a.dtype, np.floating):
                if not np.array_equal(a, b, equal_nan=True):
                    return False
            elif not np.array_equal(a, b):
                return False
        return True

    def _fire(self, hook: str, *args):
        for cb in self.callbacks:
            getattr(cb, hook)(self, *args)

    @property
    def _self_supervised(self) -> bool:
        return bool(getattr(self.model, "self_supervised", False))

    def _prepare_xy(self, X, y, name="training"):
        X = np.asarray(X)
        if X.ndim == 0:
            raise ValueError(f"{name} inputs must have at least one dimension")
        if y is None:
            if not self._self_supervised:
                raise ValueError(f"y is required for {name} (this model is not self-supervised)")
            y = X
        y = np.asarray(y)
        if y.ndim == 0:
            raise ValueError(f"{name} targets must have at least one dimension")
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"{name} inputs and targets must have the same number of samples, got {X.shape[0]} and {y.shape[0]}"
            )
        if X.shape[0] == 0:
            raise ValueError(f"{name} data is empty")
        return X, y

    def _resolve_validation(self, X, y, validation_data):
        if validation_data is None:
            validation_data = self.validation_data
        if validation_data is not None:
            if not isinstance(validation_data, (tuple, list)) or len(validation_data) != 2:
                raise TypeError("validation_data must be a tuple (X_val, y_val)")
            Xv, yv = validation_data
            if yv is None and self._self_supervised:
                yv = Xv
            return (X, y), self._prepare_xy(Xv, yv, "validation")
        if self.validation_split > 0:
            n = X.shape[0]
            val_n = int(np.floor(n * self.validation_split))
            if val_n < 1 or val_n >= n:
                raise ValueError(
                    f"validation_split={self.validation_split} leaves an empty train or validation set for n={n}"
                )
            order = self.rng.permutation(n) if self.shuffle else np.arange(n)
            val_idx, train_idx = order[n - val_n :], order[: n - val_n]
            return (X[train_idx], y[train_idx]), (X[val_idx], y[val_idx])
        return (X, y), None

    # ---------------------------------------------------------------- evaluate
    def evaluate(self, X, y=None, batch_size=None, return_dict: bool = True):
        """Evaluate the model; returns a metric dict (or float loss if ``return_dict=False``)."""
        if y is None and self._self_supervised:
            y = X
        return evaluate_predictions(self.model, X, y, batch_size=batch_size, return_dict=return_dict)

    # --------------------------------------------------------------- checkpoint
    def save_checkpoint(self, path) -> str:
        """Save model, optimizer, scheduler, callbacks, history and RNG state."""
        return save_training_checkpoint(
            path,
            self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            epoch=self.epoch,
            history={k: list(v) for k, v in self.history.items()},
            callbacks=self.callbacks,
            rng=self.rng,
        )

    def load_checkpoint(self, path, load_optimizer: bool = True) -> dict:
        """Restore a training checkpoint and update the trainer's epoch/history."""
        state = load_training_checkpoint(
            path,
            self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            callbacks=self.callbacks,
            load_optimizer=load_optimizer,
            rng=self.rng,
        )
        self.epoch = state["epoch"]
        history_dict = state.get("history") or {}
        if self._history_obj is not None:
            self._history_obj.replace(history_dict, last_epoch=self.epoch)
            self.history = self._history_obj.history
        else:
            self.history = {k: list(v) for k, v in history_dict.items()}
        return state

    # -------------------------------------------------------------------- train
    def train(self, X, y=None, epochs: int | None = None, validation_data=None) -> History:
        """Run the training loop and return the :class:`History` object."""
        epochs = self.epochs if epochs is None else self._positive_int(epochs, "epochs")
        X, y = self._prepare_xy(X, y)
        (X_train, y_train), val = self._resolve_validation(X, y, validation_data)
        self.validation_active = val is not None
        if isinstance(self.scheduler, ReduceLROnPlateau):
            if val is None:
                raise ValueError("ReduceLROnPlateau requires validation data (validation_data or validation_split)")
            if self.validation_freq != 1:
                raise ValueError("ReduceLROnPlateau requires validation_freq=1")
        start_epoch = self.epoch
        history = History({"epochs": epochs, "batch_size": self.batch_size})
        self._history_obj = history
        self.history = history.history
        self.stop_training = False
        if self.resume_from is None:
            self._best_state = None
            self.best_val_loss = None
            self.best_epoch = None
        self._fire("on_train_begin")
        if self.resume_from is not None:
            self.load_checkpoint(self.resume_from)
            start_epoch = self.epoch
            self.resume_from = None
        total_epochs = start_epoch + epochs
        self._epochs_done_this_call = 0
        if self.verbose and self.log_every:
            print(f"Training {type(self.model).__name__} for {epochs} epochs on {X_train.shape[0]} samples")
        while self.epoch < total_epochs and not self.stop_training:
            self.epoch += 1
            t0 = time.perf_counter()
            self._fire("on_epoch_begin")
            logs = self._run_epoch(X_train, y_train)
            val_logs = {}
            if val is not None and self.epoch % self.validation_freq == 0:
                val_logs = self.evaluate(val[0], val[1], batch_size=self.batch_size, return_dict=True)
                if self.validation_freq == 1:
                    if self.best_val_loss is None or val_logs["loss"] < self.best_val_loss:
                        self.best_val_loss = float(val_logs["loss"])
                        self.best_epoch = self.epoch
                        self._best_state = {k: v.copy() for k, v in self.model.state_dict().items()}
            logs.update({f"val_{k}": v for k, v in val_logs.items()})
            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(logs["val_loss"])
                else:
                    self.scheduler.step()
            logs["lr"] = float(self.optimizer.lr)
            logs["time"] = time.perf_counter() - t0
            history.record(self.epoch, logs)
            self._epochs_done_this_call += 1
            self._fire("on_epoch_end")
            if self.verbose and self.log_every and (
                self.epoch % self.log_every == 0 or self.epoch == total_epochs or self.stop_training
            ):
                parts = [f"Epoch {self.epoch}/{total_epochs}", f"loss: {logs['loss']:.4f}"]
                if "accuracy" in logs:
                    parts.append(f"accuracy: {logs['accuracy']:.4f}")
                if "val_loss" in logs:
                    parts.append(f"val_loss: {logs['val_loss']:.4f}")
                if "val_accuracy" in logs:
                    parts.append(f"val_accuracy: {logs['val_accuracy']:.4f}")
                parts.append(f"lr: {logs['lr']:.6g}")
                parts.append(f"{logs['time']:.2f}s")
                print(" - ".join(parts))
        history.best = self.best_val_loss
        history.best_epoch = self.best_epoch
        if self.stop_training:
            history.stopped_epoch = self.epoch
            es = self.early_stopping
            if es is not None and es.stopped_epoch is not None:
                history.stopped_epoch = es.stopped_epoch
        # Snapshot the model state before on_train_end callbacks run so
        # callback-initiated weight restoration/mutation is not overwritten
        # by the Trainer's own best-state restore below.
        state_before_end = {k: v.copy() for k, v in self.model.state_dict().items()}
        self._fire("on_train_end")
        callbacks_changed_state = not self._states_equal(
            state_before_end, self.model.state_dict()
        )
        # An EarlyStopping callback that restored its own best weights owns
        # restoration (its min_delta-aware best may differ from the Trainer's);
        # do not silently overwrite it with the Trainer's tracked state.
        callback_restored = any(
            isinstance(cb, EarlyStopping)
            and cb.restore_best_weights
            and cb.best_weights is not None
            for cb in self.callbacks
        )
        if (
            self.restore_best_weights
            and self._best_state is not None
            and not callback_restored
            and not callbacks_changed_state
        ):
            self.model.load_state_dict(self._best_state, strict=True)
        return history

    def _run_epoch(self, X, y) -> dict:
        model = self.model
        model.train()
        n = X.shape[0]
        order = self.rng.permutation(n) if self.shuffle else np.arange(n)
        batch_size = self.batch_size
        num_batches = (n + batch_size - 1) // batch_size
        params = model.parameters()
        epoch_total = 0.0
        epoch_data = 0.0
        epoch_aux = 0.0
        epoch_reg = 0.0
        aux_seen = False
        reg_seen = False
        step = 0
        clip_norm = self.clip_norm
        clip_value = self.clip_value
        batch_callbacks = self._batch_callbacks
        optimizer = self.optimizer
        parallel = self.parallel

        if self.gradient_accumulation_steps == 1 and parallel is None:
            # Common single-micro-batch path: avoid allocating batch/group
            # index lists, avoid the nested group loop and avoid copying the
            # loss gradient just to multiply it by a scale of 1.0.
            needs_cast = (
                not np.issubdtype(X.dtype, np.floating)
                and X.dtype != np.int64
                and not np.issubdtype(X.dtype, np.integer)
            )
            for batch, start in enumerate(range(0, n, batch_size), 1):
                stop = min(start + batch_size, n)
                idx = order[start:stop]
                xb = X[idx]
                yb = y[idx]
                if needs_cast:
                    xb = xb.astype(np.float64)
                model.zero_grad()
                out = model.forward(xb, training=True)
                data_loss, grad = model.compute_loss(out, yb)
                model.backward(np.asarray(grad))
                aux = float(model.total_auxiliary_loss())
                reg = float(model.regularization_loss(add_grads=True))
                total = float(data_loss) + aux + reg
                group_size = int(idx.shape[0])
                if clip_norm is not None:
                    clip_grad_norm_(params, clip_norm)
                if clip_value is not None:
                    clip_grad_value_(params, clip_value)
                optimizer.step(model)
                step = batch
                epoch_total += total * group_size
                epoch_data += float(data_loss) * group_size
                epoch_aux += aux * group_size
                epoch_reg += reg * group_size
                if aux != 0.0:
                    aux_seen = True
                if reg != 0.0:
                    reg_seen = True
                if batch_callbacks:
                    logs = {"batch": step, "num_batches": num_batches, "loss": float(total), "size": group_size}
                    for cb in batch_callbacks:
                        cb.on_batch_end(self, logs)
            logs = {"loss": epoch_total / n, "data_loss": epoch_data / n}
            if aux_seen:
                logs["aux_loss"] = epoch_aux / n
            if reg_seen:
                logs["reg_loss"] = epoch_reg / n
            return logs

        batches = [order[i : i + batch_size] for i in range(0, n, batch_size)]
        groups = [
            batches[i : i + self.gradient_accumulation_steps]
            for i in range(0, len(batches), self.gradient_accumulation_steps)
        ]
        for group in groups:
            group_size = int(sum(len(idx) for idx in group))
            model.zero_grad()
            group_data = 0.0
            group_aux = 0.0
            for idx in group:
                xb = X[idx]
                yb = y[idx]
                if parallel is not None:
                    scale = len(idx) / group_size
                    stats = parallel.accumulate_gradients(xb, yb, scale=scale)
                    group_data += float(stats["data_loss"]) * scale
                    group_aux += float(stats["aux_loss"]) * scale
                    continue
                if not np.issubdtype(xb.dtype, np.floating) and xb.dtype != np.int64 and not np.issubdtype(xb.dtype, np.integer):
                    xb = xb.astype(np.float64)
                out = model.forward(xb, training=True)
                data_loss, grad = model.compute_loss(out, yb)
                scale = len(idx) / group_size
                model.backward(np.asarray(grad) * scale)
                group_data += float(data_loss) * scale
                group_aux += float(model.total_auxiliary_loss()) * scale
            reg = float(model.regularization_loss(add_grads=True))
            total = group_data + group_aux + reg
            if clip_norm is not None:
                clip_grad_norm_(params, clip_norm)
            if clip_value is not None:
                clip_grad_value_(params, clip_value)
            optimizer.step(model)
            step += len(group)
            epoch_total += total * group_size
            epoch_data += group_data * group_size
            epoch_aux += group_aux * group_size
            epoch_reg += reg * group_size
            aux_seen = aux_seen or group_aux != 0.0
            reg_seen = reg_seen or reg != 0.0
            if batch_callbacks:
                logs = {"batch": step, "num_batches": num_batches, "loss": float(total), "size": group_size}
                for cb in batch_callbacks:
                    cb.on_batch_end(self, logs)
        logs = {"loss": epoch_total / n, "data_loss": epoch_data / n}
        if aux_seen:
            logs["aux_loss"] = epoch_aux / n
        if reg_seen:
            logs["reg_loss"] = epoch_reg / n
        return logs


__all__ = ["Trainer", "History"]

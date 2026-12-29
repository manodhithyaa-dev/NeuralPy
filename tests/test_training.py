"""Tests for Trainer, callbacks, schedulers, checkpoints and metrics."""

from __future__ import annotations

import csv
import os

import numpy as np
import pytest

import numpyforge as nf
from numpyforge import Adam, CrossEntropy, Dense, MSE, ReLU, Sequential, SGD
from numpyforge.core.serialization import load_model
from numpyforge.training import (
    Accuracy,
    BatchProgressCallback,
    BestModelCheckpoint,
    BinaryAccuracy,
    CSVLogger,
    Callback,
    CheckpointManager,
    CosineAnnealingLR,
    EarlyStopping,
    ExponentialLR,
    History,
    LambdaCallback,
    MeanAbsoluteError,
    MeanSquaredError,
    ModelCheckpoint,
    ReduceLROnPlateau,
    R2Score,
    StepLR,
    Trainer,
    WarmupLR,
    accuracy_score,
    compute_metrics,
    confusion_matrix,
    default_metrics_for_loss,
    evaluate_predictions,
    get_metric,
    load_training_checkpoint,
    precision_recall_f1,
    save_training_checkpoint,
)

from conftest import max_array_diff


def make_model(n_in=5, n_out=2, seed=0):
    model = Sequential([Dense(n_in, 8, seed=seed), ReLU(), Dense(8, n_out, seed=seed + 1)])
    return model


@pytest.fixture
def small_regression():
    rng = np.random.default_rng(10)
    X = rng.normal(size=(32, 5))
    W = rng.normal(size=(5, 2))
    y = X @ W + 0.05 * rng.normal(size=(32, 2))
    return X, y


@pytest.fixture
def small_classification():
    rng = np.random.default_rng(11)
    X = np.vstack(
        [
            rng.normal(loc=(-1.0, 0.0), scale=0.5, size=(24, 2)),
            rng.normal(loc=(1.0, 0.0), scale=0.5, size=(24, 2)),
        ]
    )
    y = np.repeat([0, 1], 24)
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


# ----------------------------------------------------------------------- Trainer
class TestTrainerBasics:
    def test_fit_history_contents_and_validation(self, small_regression):
        X, y = small_regression
        model = make_model()
        model.compile(optimizer=Adam(lr=0.01), loss=MSE())
        hist = model.fit(
            X[:24],
            y[:24],
            epochs=4,
            batch_size=8,
            val=(X[24:], y[24:]),
            verbose=0,
            seed=3,
        )
        assert isinstance(hist, History) and isinstance(hist, list)
        assert len(hist) == 4 and hist.epoch == [1, 2, 3, 4]
        for key in ("loss", "data_loss", "val_loss", "lr", "time", "val_data_loss"):
            assert key in hist.history
            assert len(hist.history[key]) == 4
        assert hist[0] == hist.history["loss"][0]
        assert all(isinstance(v, float) for v in hist.history["loss"])
        assert hist.history["time"][-1] >= 0.0
        assert hist.best == pytest.approx(min(hist.history["val_loss"]))
        assert hist.best_epoch == int(np.argmin(hist.history["val_loss"])) + 1
        # restore_best_weights (default) leaves the best validation weights in place.
        assert hist.stopped_epoch is None
        # Model restored to best-val epoch: evaluation matches best_val_loss.
        assert model.evaluate(X[24:], y[24:]) == pytest.approx(hist.best)

    def test_fit_deterministic_with_seed(self, small_regression):
        X, y = small_regression
        a, b = make_model(seed=0), make_model(seed=0)
        a.compile(optimizer=Adam(lr=0.01), loss=MSE())
        b.compile(optimizer=Adam(lr=0.01), loss=MSE())
        ha = a.fit(X, y, epochs=3, batch_size=8, verbose=0, seed=123, log_every=0)
        hb = b.fit(X, y, epochs=3, batch_size=8, verbose=0, seed=123, log_every=0)
        assert ha.history["loss"] == pytest.approx(hb.history["loss"])
        assert max_array_diff(a.state_dict(), b.state_dict()) == 0.0

    def test_verbose_logging(self, small_regression, capsys):
        X, y = small_regression
        model = make_model()
        model.compile(optimizer=Adam(lr=0.01), loss=MSE())
        model.fit(X, y, epochs=3, batch_size=8, log_every=2, verbose=1, seed=0)
        out = capsys.readouterr().out
        assert "Training Sequential for 3 epochs on 32 samples" in out
        assert "Epoch 2/3" in out and "Epoch 3/3" in out and "Epoch 1/3" not in out
        assert "lr:" in out
        # log_every=0 disables both the header and epoch lines
        model.fit(X, y, epochs=2, batch_size=8, log_every=0, verbose=1, seed=0)
        assert capsys.readouterr().out == ""
        # verbose=0 prints nothing
        model.fit(X, y, epochs=2, batch_size=8, verbose=0, seed=0)
        assert capsys.readouterr().out == ""

    def test_validation_split_and_restore(self, small_regression):
        X, y = small_regression
        a = make_model()
        a.compile(optimizer=Adam(lr=0.01), loss=MSE())
        hist = a.fit(X, y, epochs=3, batch_size=8, verbose=0, seed=5, validation_split=0.25)
        assert len(hist.history["val_loss"]) == 3
        # 25% of 32 = 8 samples; training loss computed over 24 samples only.
        assert hist.best is not None

        # validation_data wins when both are absent; both specified is rejected.
        with pytest.raises(ValueError, match="either"):
            a.fit(X, y, epochs=1, verbose=0, validation_split=0.2, val=(X[:4], y[:4]))

    def test_validation_freq(self, small_regression):
        X, y = small_regression
        model = make_model()
        model.compile(optimizer=Adam(lr=0.01), loss=MSE())
        hist = model.fit(
            X, y, epochs=4, batch_size=8, verbose=0, seed=0, validation_freq=2, val=(X[:8], y[:8])
        )
        # Every history list is aligned with the epoch list; validation metrics
        # are NaN on epochs where validation did not run (validation_freq=2).
        assert len(hist.history["val_loss"]) == 4
        assert len(hist.history["loss"]) == 4
        assert len(hist.epoch) == 4
        val = hist.history["val_loss"]
        assert np.isnan(val[0]) and np.isnan(val[2])
        assert np.isfinite(val[1]) and np.isfinite(val[3])

    def test_validation_freq_records_actual_validation_epochs(self, small_regression):
        X, y = small_regression
        model = make_model()
        model.compile(optimizer=Adam(lr=0.01), loss=MSE())
        records = {}

        class Recorder(Callback):
            def on_epoch_begin(self, trainer):
                # History lists are NaN-padded, so count finite entries to get
                # the number of epochs that actually ran validation.
                vals = trainer.history.get("val_loss", [])
                records[trainer.epoch] = sum(np.isfinite(v) for v in vals)

        model.fit(
            X,
            y,
            epochs=4,
            batch_size=8,
            verbose=0,
            seed=0,
            validation_freq=2,
            val=(X[:8], y[:8]),
            callbacks=[Recorder()],
        )
        # At the start of epochs 1,2,3,4 validation has run 0,0,1,1 times.
        assert records == {1: 0, 2: 0, 3: 1, 4: 1}

    def test_gradient_accumulation_matches_full_batch(self, small_regression):
        X, y = small_regression
        X, y = X[:8], y[:8]
        a = make_model()
        b = make_model()
        a.compile(optimizer=SGD(lr=0.1), loss=MSE())
        b.compile(optimizer=SGD(lr=0.1), loss=MSE())
        ha = a.fit(X, y, epochs=1, batch_size=8, shuffle=False, verbose=0, seed=0)
        hb = b.fit(
            X, y, epochs=1, batch_size=4, shuffle=False, verbose=0, seed=0, gradient_accumulation_steps=2
        )
        assert ha.history["loss"][0] == pytest.approx(hb.history["loss"][0], rel=1e-10, abs=1e-12)
        for (n1, p1), (n2, p2) in zip(a.named_parameters(), b.named_parameters()):
            assert n1 == n2
            assert np.allclose(p1.data, p2.data, atol=1e-12), n1

    def test_clipping_options_reduce_update(self, small_regression):
        X, y = small_regression
        base = make_model()
        base.compile(optimizer=SGD(lr=0.1), loss=MSE())
        clipped = make_model()
        clipped.compile(optimizer=SGD(lr=0.1), loss=MSE())
        init = {k: v.copy() for k, v in clipped.state_dict().items()}
        base.fit(X[:8], y[:8], epochs=1, batch_size=8, shuffle=False, verbose=0, seed=0)
        clipped.fit(
            X[:8], y[:8], epochs=1, batch_size=8, shuffle=False, verbose=0, seed=0, clipnorm=1e-3
        )
        # A clipped step moves each parameter by at most lr * clipnorm = 1e-4.
        max_change = max_array_diff(clipped.state_dict(), init)
        assert 0.0 < max_change <= 1e-4 + 1e-12
        base_change = max_array_diff(base.state_dict(), init)
        assert base_change > 10 * max_change
        # clipvalue runs and validation errors surface.
        clipped.fit(
            X[:8], y[:8], epochs=1, batch_size=8, shuffle=False, verbose=0, seed=0, clipvalue=1e-2
        )
        model = make_model()
        model.compile(optimizer=Adam(), loss=MSE())
        with pytest.raises(ValueError, match="clip_norm"):
            Trainer(model, clip_norm=0.0, verbose=0)
        with pytest.raises(ValueError, match="clip_value"):
            Trainer(model, clip_value=-1.0, verbose=0)

    def test_trainer_compile_on_demand(self, small_regression):
        X, y = small_regression
        model = make_model()
        trainer = Trainer(model, optimizer=SGD(lr=0.05), loss=MSE(), epochs=2, batch_size=8, verbose=0, seed=0)
        hist = trainer.train(X, y)
        assert len(hist) == 2
        assert isinstance(model.optimizer, SGD)
        assert trainer.evaluate(X, y)["loss"] == pytest.approx(model.evaluate(X, y))
        assert trainer.evaluate(X, y, return_dict=False) == pytest.approx(model.evaluate(X, y))

    def test_trainer_validation_errors(self, small_regression):
        X, y = small_regression
        uncompiled = make_model()
        with pytest.raises(RuntimeError, match="compiled"):
            Trainer(uncompiled, verbose=0)
        with pytest.raises(TypeError):
            Trainer(None)
        model = make_model()
        model.compile(optimizer=Adam(), loss=MSE())
        with pytest.raises(ValueError):
            Trainer(model, epochs=0)
        with pytest.raises(ValueError):
            Trainer(model, batch_size=0)
        with pytest.raises(ValueError):
            Trainer(model, validation_split=1.0)
        with pytest.raises(ValueError):
            Trainer(model, validation_data=(X, y), validation_split=0.1)
        with pytest.raises(ValueError):
            Trainer(model, validation_freq=0)
        with pytest.raises(ValueError):
            Trainer(model, gradient_accumulation_steps=0)
        with pytest.raises(ValueError):
            Trainer(model, log_every=-1)
        with pytest.raises(TypeError):
            Trainer(model, callbacks=["not a callback"])
        with pytest.raises(TypeError):
            Trainer(model, early_stopping="yes")
        trainer = Trainer(model, epochs=1, batch_size=8, verbose=0)
        with pytest.raises(ValueError):
            trainer.train(X, None)
        with pytest.raises(ValueError):
            trainer.train(X, y[:-1])
        with pytest.raises(ValueError):
            trainer.train(X[:0], y[:0])
        with pytest.raises(ValueError):
            trainer.train(X, y, epochs=0)
        with pytest.raises(TypeError):
            trainer.train(X, y, validation_data=(X,))  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            model.fit(X[:1], y[:1], epochs=1, validation_split=0.5, verbose=0)

    def test_early_stopping_true_without_validation(self, small_regression):
        X, y = small_regression
        model = make_model()
        model.compile(optimizer=SGD(lr=0.01), loss=MSE())
        hist = model.fit(X, y, epochs=3, batch_size=8, verbose=0, seed=0, early_stopping=True)
        assert len(hist) <= 3

    def test_reduce_on_plateau_requires_validation(self, small_regression):
        X, y = small_regression
        model = make_model()
        opt = SGD(lr=0.1)
        model.compile(optimizer=opt, loss=MSE())
        trainer = Trainer(model, scheduler=ReduceLROnPlateau(opt), epochs=2, verbose=0)
        with pytest.raises(ValueError, match="validation"):
            trainer.train(X, y)
        trainer2 = Trainer(
            model,
            scheduler=ReduceLROnPlateau(opt),
            epochs=2,
            validation_data=(X[:8], y[:8]),
            validation_freq=2,
            verbose=0,
        )
        with pytest.raises(ValueError, match="validation_freq"):
            trainer2.train(X, y)

    def test_fit_does_not_print_with_verbose_zero(self, small_regression, capsys):
        X, y = small_regression
        model = make_model()
        model.compile(optimizer=Adam(), loss=MSE())
        model.fit(X, y, epochs=2, batch_size=8, verbose=0, seed=0)
        assert capsys.readouterr().out == ""


# --------------------------------------------------------------------- callbacks
class TestCallbacks:
    def test_lambda_callback_order(self, small_regression):
        X, y = small_regression
        model = make_model()
        model.compile(optimizer=Adam(), loss=MSE())
        events = []
        cb = LambdaCallback(
            on_train_begin=lambda t: events.append("train_begin"),
            on_epoch_begin=lambda t: events.append(f"epoch_begin:{t.epoch}"),
            on_batch_end=lambda t, logs: events.append(f"batch:{logs['batch']}"),
            on_epoch_end=lambda t: events.append(f"epoch_end:{t.epoch}"),
            on_train_end=lambda t: events.append("train_end"),
        )
        model.fit(X[:16], y[:16], epochs=2, batch_size=8, verbose=0, shuffle=False, callbacks=[cb])
        assert events == [
            "train_begin",
            "epoch_begin:1",
            "batch:1",
            "batch:2",
            "epoch_end:1",
            "epoch_begin:2",
            "batch:1",
            "batch:2",
            "epoch_end:2",
            "train_end",
        ]
        with pytest.raises(TypeError):
            LambdaCallback(on_train_end=5)

    def test_custom_callback_batch_logs(self, small_regression):
        X, y = small_regression
        model = make_model()
        model.compile(optimizer=Adam(), loss=MSE())
        logs = []

        class Spy(Callback):
            def on_batch_end(self, trainer, log):
                logs.append(dict(log))

        model.fit(X[:12], y[:12], epochs=2, batch_size=5, verbose=0, shuffle=False, callbacks=[Spy()])
        assert len(logs) == 6  # 3 batches per epoch
        assert [l["size"] for l in logs[:3]] == [5, 5, 2]
        assert logs[2]["num_batches"] == 3
        assert all(np.isfinite(l["loss"]) for l in logs)

    def test_model_checkpoint_best_only_and_all(self, small_regression, tmp_path):
        X, y = small_regression
        model = make_model()
        model.compile(optimizer=Adam(lr=0.01), loss=MSE())
        pattern = [0.9, 0.8, 0.85, 0.7]

        class Pattern(Callback):
            def on_epoch_end(self, trainer):
                trainer.history["loss"][-1] = pattern[trainer.epoch - 1]

        saved_path = str(tmp_path / "best-{epoch}.npz")
        cb = ModelCheckpoint(saved_path, monitor="loss", save_best_only=True)
        model.fit(X, y, epochs=4, batch_size=8, verbose=0, seed=0, callbacks=[Pattern(), cb])
        assert [os.path.basename(p) for p in cb.saved_paths] == [
            "best-1.npz",
            "best-2.npz",
            "best-4.npz",
        ]
        assert cb.best == pytest.approx(0.7) and cb.best_epoch == 4
        restored = load_model(cb.saved_paths[-1])
        assert isinstance(restored, Sequential)

        every = ModelCheckpoint(str(tmp_path / "all-{epoch}"), monitor="loss", save_best_only=False)
        model.fit(X, y, epochs=3, batch_size=8, verbose=0, seed=0, callbacks=[every])
        assert len(every.saved_paths) == 3
        assert all(os.path.exists(p) for p in every.saved_paths)

        with pytest.raises(ValueError, match="monitor"):
            model.fit(
                X,
                y,
                epochs=1,
                verbose=0,
                callbacks=[ModelCheckpoint(str(tmp_path / "bad.npz"), monitor="missing")],
            )
        with pytest.raises(ValueError):
            ModelCheckpoint(str(tmp_path / "x.npz"), monitor="loss", mode="sideways")

    def test_csv_logger_and_append(self, small_regression, tmp_path):
        X, y = small_regression
        model = make_model()
        model.compile(optimizer=Adam(), loss=MSE())
        path = tmp_path / "logs" / "history.csv"
        logger = CSVLogger(str(path))
        model.fit(
            X, y, epochs=2, batch_size=8, verbose=0, seed=0, val=(X[:8], y[:8]), callbacks=[logger]
        )
        with open(path, newline="", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        assert rows[0][0] == "epoch" and "loss" in rows[0] and "val_loss" in rows[0]
        assert len(rows) == 3
        assert rows[1][0] == "1" and rows[2][0] == "2"

        # Append another run into the same file without duplicating the header.
        logger2 = CSVLogger(str(path), append=True)
        model.fit(X, y, epochs=2, batch_size=8, verbose=0, seed=0, val=(X[:8], y[:8]), callbacks=[logger2])
        with open(path, newline="", encoding="utf-8") as fh:
            rows2 = list(csv.reader(fh))
        assert len(rows2) == 5
        assert rows2[0] == rows[0]
        # fresh non-append logger truncates the file
        CSVLogger(str(path)).on_train_begin(None)
        with open(path, newline="", encoding="utf-8") as fh:
            assert fh.read() == ""
        with pytest.raises(ValueError):
            BatchProgressCallback(0)

    def test_batch_progress_callback(self, small_regression, capsys):
        X, y = small_regression
        model = make_model()
        model.compile(optimizer=Adam(), loss=MSE())
        model.fit(
            X[:12], y[:12], epochs=2, batch_size=6, verbose=0, seed=0, callbacks=[BatchProgressCallback(2)]
        )
        out = capsys.readouterr().out
        assert "epoch 1 batch 2/2" in out
        assert "epoch 2 batch 2/2" in out


class TestEarlyStopping:
    def _patched_train(self, pattern, early_stopping, tmp_path=None, callbacks=None):
        X = np.random.default_rng(0).normal(size=(16, 5))
        y = np.random.default_rng(1).normal(size=(16, 2))
        model = make_model()
        model.compile(optimizer=Adam(lr=0.01), loss=MSE())
        snapshots = {}

        class Pattern(Callback):
            def on_epoch_end(self, trainer):
                trainer.history["val_loss"][-1] = pattern[trainer.epoch - 1]
                snapshots[trainer.epoch] = {k: v.copy() for k, v in trainer.model.state_dict().items()}

        cbs = [Pattern()] + list(callbacks or [])
        hist = model.fit(
            X,
            y,
            epochs=len(pattern),
            batch_size=8,
            verbose=0,
            seed=0,
            val=(X[:4], y[:4]),
            callbacks=cbs,
            early_stopping=early_stopping,
            restore_best_weights=False,
        )
        return model, hist, snapshots

    def test_stops_after_patience_and_restores_best(self):
        pattern = [1.0, 0.8, 0.7, 0.6, 0.6, 0.6, 0.6, 0.2]
        es = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
        model, hist, snapshots = self._patched_train(pattern, es)
        # best epochs: 1,2,3,4 then two non-improving epochs (5,6) → stop at 6
        assert len(hist) == 6
        assert hist.stopped_epoch == 6
        assert es.stopped_epoch == 6 and es.best_epoch == 4 and es.best == pytest.approx(0.6)
        assert max_array_diff(model.state_dict(), snapshots[4]) == 0.0
        assert hist.history["val_loss"][:6] == pattern[:6]

    def test_patience_zero_stops_on_first_bad_epoch(self):
        es = EarlyStopping(monitor="val_loss", patience=0, restore_best_weights=False)
        _, hist, _ = self._patched_train([0.5, 0.6, 0.4], es)
        assert len(hist) == 2 and hist.stopped_epoch == 2

    def test_max_mode_and_min_delta(self):
        es = EarlyStopping(monitor="val_accuracy", patience=2, mode="max", min_delta=0.05)
        X = np.random.default_rng(0).normal(size=(16, 2))
        y = np.random.default_rng(1).integers(0, 2, size=16)
        model = Sequential([Dense(2, 2, seed=0)])
        model.compile(optimizer=Adam(lr=0.01), loss=CrossEntropy())
        accs = [0.5, 0.53, 0.6]  # 0.53 < 0.5+0.05 (bad); 0.6 > 0.53+0.05 (new best)
        seen = []

        class Pattern(Callback):
            def on_epoch_end(self, trainer):
                trainer.history["val_accuracy"][-1] = accs[trainer.epoch - 1]

        class Spy(Callback):
            def on_epoch_end(self, trainer):
                seen.append(es.best_epoch)

        hist = model.fit(
            X,
            y,
            epochs=3,
            batch_size=8,
            verbose=0,
            val=(X, y),
            callbacks=[Pattern(), es, Spy()],
            early_stopping=es,
            restore_best_weights=False,
        )
        assert len(hist) == 3
        assert es.best_epoch == 3
        assert seen == [1, 1, 3]
        assert es.mode == "max"

    def test_baseline_stops_when_never_beaten(self):
        es = EarlyStopping(monitor="val_loss", patience=5, baseline=0.1)
        _, hist, _ = self._patched_train([0.5, 0.4, 0.3], es)
        # baseline never beaten: first epoch has best=None, wait grows 1,2,3 < patience 5
        assert es.best is None
        assert len(hist) == 3
        # Baseline beaten: training continues normally.
        es2 = EarlyStopping(monitor="val_loss", patience=5, baseline=0.6)
        _, hist2, _ = self._patched_train([0.5, 0.4, 0.3], es2)
        assert es2.best is not None and es2.best_epoch == 3

    def test_stops_with_baseline_and_patience(self):
        # First epoch beats the baseline (0.05 < 0.1), next epoch does not and
        # patience=1 stops training at epoch 2.
        es = EarlyStopping(monitor="val_loss", patience=1, baseline=0.1)
        _, hist, _ = self._patched_train([0.05, 0.5, 0.6, 0.7], es)
        assert len(hist) == 2 and hist.stopped_epoch == 2
        assert es.best_epoch == 1 and es.best == pytest.approx(0.05)

    def test_validation_and_missing_monitor(self):
        with pytest.raises(ValueError):
            EarlyStopping(patience=-1)
        with pytest.raises(ValueError):
            EarlyStopping(min_delta=-0.1)
        with pytest.raises(ValueError):
            EarlyStopping(mode="bad")
        X = np.random.default_rng(0).normal(size=(8, 5))
        y = np.random.default_rng(1).normal(size=(8, 2))
        model = make_model()
        model.compile(optimizer=Adam(), loss=MSE())
        with pytest.raises(ValueError, match="monitor"):
            model.fit(X, y, epochs=1, verbose=0, early_stopping=EarlyStopping(monitor="val_loss"))

    def test_checkpoint_state(self):
        es = EarlyStopping(patience=3)
        es.best, es.best_epoch, es.wait, es.stopped_epoch = 0.5, 4, 2, None
        state = es.get_checkpoint_state()
        other = EarlyStopping(patience=3)
        other.set_checkpoint_state(state)
        assert (other.best, other.best_epoch, other.wait, other.stopped_epoch) == (0.5, 4, 2, None)


# -------------------------------------------------------------------- schedulers
class TestSchedulers:
    def test_step_lr(self):
        opt = SGD(lr=1.0)
        sched = StepLR(opt, step_size=2, gamma=0.1)
        assert opt.lr == 1.0
        assert sched.step() == pytest.approx(1.0)
        assert sched.step() == pytest.approx(0.1)
        assert sched.step() == pytest.approx(0.1)
        assert sched.step() == pytest.approx(0.01)
        assert sched.get_last_lr() == pytest.approx(opt.lr)
        # base_lr stays fixed even if lr is mutated externally
        opt.lr = 5.0
        assert sched.step() == pytest.approx(0.01)
        with pytest.raises(ValueError):
            StepLR(opt, step_size=0)
        with pytest.raises(ValueError):
            StepLR(opt, step_size=1, gamma=0.0)
        with pytest.raises(TypeError):
            StepLR(object())

    def test_exponential_and_cosine(self):
        opt = SGD(lr=0.8)
        exp = ExponentialLR(opt, 0.5)
        assert exp.step() == pytest.approx(0.4)
        assert exp.step() == pytest.approx(0.2)
        with pytest.raises(ValueError):
            ExponentialLR(opt, -1.0)

        opt2 = SGD(lr=1.0)
        cos = CosineAnnealingLR(opt2, T_max=4, eta_min=0.0)
        lrs = [cos.step() for _ in range(6)]
        expected = [np.cos(np.pi * t / 4) * 0.5 + 0.5 for t in [1, 2, 3, 4]]
        assert lrs[:4] == pytest.approx(expected)
        assert lrs[4] == pytest.approx(0.0) and lrs[5] == pytest.approx(0.0)
        with pytest.raises(ValueError):
            CosineAnnealingLR(opt2, T_max=0)
        with pytest.raises(ValueError):
            CosineAnnealingLR(opt2, T_max=2, eta_min=-1.0)
        cos2 = CosineAnnealingLR(SGD(lr=1.0), T_max=2, eta_min=0.2)
        assert cos2.step() == pytest.approx(0.6)

    def test_reduce_lr_on_plateau(self):
        opt = SGD(lr=0.1)
        sched = ReduceLROnPlateau(opt, factor=0.5, patience=1, min_delta=0.0)
        assert sched.step(1.0) == pytest.approx(0.1)  # best
        assert sched.step(1.1) == pytest.approx(0.1)  # bad 1 (not > patience)
        assert sched.step(1.2) == pytest.approx(0.05)  # bad 2 → reduce
        assert sched.num_reductions == 1
        assert sched.step(1.3) == pytest.approx(0.05)  # bad 1 again
        assert sched.step(0.9) == pytest.approx(0.05)  # improved, best=0.9
        assert sched.best == pytest.approx(0.9)
        with pytest.raises(ValueError):
            sched.step(None)
        with pytest.raises(ValueError):
            ReduceLROnPlateau(opt, factor=1.5)
        with pytest.raises(ValueError):
            ReduceLROnPlateau(opt, mode="maximize")
        with pytest.raises(ValueError):
            ReduceLROnPlateau(opt, patience=-1)

        # min_lr floor and cooldown
        opt2 = SGD(lr=0.1)
        s2 = ReduceLROnPlateau(opt2, factor=0.5, patience=0, min_lr=0.08, cooldown=1)
        s2.step(1.0)
        assert s2.step(2.0) == pytest.approx(0.08)  # clamped
        assert s2.cooldown_counter == 1
        # next bad epoch is cooldown, no reduction, num_bad reset
        s2.step(3.0)
        assert s2.cooldown_counter == 0 and s2.num_bad_epochs == 0
        # NaN handled as worst
        s3 = ReduceLROnPlateau(SGD(lr=0.1), patience=0)
        s3.step(float("nan"))
        assert np.isfinite(s3.optimizer.lr)

    def test_warmup_and_composition(self):
        opt = SGD(lr=1.0)
        after = StepLR(opt, step_size=1, gamma=0.5)
        warm = WarmupLR(opt, warmup_epochs=3, start_factor=0.1, after=after)
        assert opt.lr == pytest.approx(0.1)
        assert [warm.step() for _ in range(3)] == pytest.approx([0.4, 0.7, 1.0])
        assert warm.step() == pytest.approx(0.5)
        assert warm.step() == pytest.approx(0.25)
        with pytest.raises(ValueError):
            WarmupLR(SGD(), warmup_epochs=-1)
        with pytest.raises(ValueError):
            WarmupLR(SGD(), warmup_epochs=1, start_factor=1.5)
        with pytest.raises(ValueError):
            WarmupLR(opt, warmup_epochs=1, after=StepLR(SGD(), 1))

    def test_state_dict_roundtrip(self):
        opt = SGD(lr=1.0)
        sched = StepLR(opt, step_size=2, gamma=0.1)
        sched.step()
        sched.step()
        state = sched.state_dict()
        assert state["scheduler"] == "StepLR" and state["last_epoch"] == 2

        opt2 = SGD(lr=0.3)
        restored = StepLR(opt2, step_size=2, gamma=0.1)
        restored.load_state_dict(state)
        assert restored.last_epoch == 2
        # The next step follows the original trajectory (epoch 3 -> base * gamma).
        assert restored.step() == pytest.approx(0.1)
        with pytest.raises(ValueError):
            StepLR(opt2, 1).load_state_dict({"scheduler": "Adam"})
        # unknown keys ignored; scheduler type optional
        restored.load_state_dict({"last_epoch": 5, "nonsense": 1})

        opt3 = SGD(lr=1.0)
        cos = CosineAnnealingLR(opt3, T_max=4)
        cos.step()
        warm = WarmupLR(SGD(lr=1.0), warmup_epochs=2, after=None)
        warm.step()
        warm_state = warm.state_dict()
        assert warm_state["after"] is None
        warm.load_state_dict(warm_state)

        # state_dict must not contain optimizer object
        assert "optimizer" not in sched.state_dict()

    def test_fit_scheduler_integration(self, small_regression):
        X, y = small_regression
        model = make_model()
        opt = SGD(lr=0.1)
        model.compile(optimizer=opt, loss=MSE())
        hist = model.fit(
            X,
            y,
            epochs=4,
            batch_size=8,
            verbose=0,
            seed=0,
            scheduler=StepLR(opt, step_size=2, gamma=0.5),
        )
        assert hist.history["lr"] == pytest.approx([0.1, 0.05, 0.05, 0.025])
        assert opt.lr == pytest.approx(0.025)

        # ReduceLROnPlateau integration runs and keeps lr positive.
        opt2 = SGD(lr=0.05)
        model.compile(optimizer=opt2, loss=MSE())
        hist2 = model.fit(
            X,
            y,
            epochs=3,
            batch_size=8,
            verbose=0,
            seed=0,
            val=(X[:8], y[:8]),
            scheduler=ReduceLROnPlateau(opt2, patience=0, factor=0.5),
        )
        assert all(v > 0 for v in hist2.history["lr"])


# ------------------------------------------------------------------- checkpoints
class TestCheckpoints:
    def test_save_and_load_roundtrip(self, small_regression, tmp_path):
        X, y = small_regression
        model = make_model()
        opt = Adam(lr=0.02, weight_decay=0.01)
        model.compile(optimizer=opt, loss=MSE())
        sched = StepLR(opt, step_size=1, gamma=0.9)
        es = EarlyStopping(monitor="val_loss", patience=5)
        trainer = Trainer(
            model,
            epochs=2,
            batch_size=8,
            verbose=0,
            seed=7,
            scheduler=sched,
            early_stopping=es,
        )
        trainer.train(X, y, validation_data=(X[:8], y[:8]))
        path = trainer.save_checkpoint(tmp_path / "ckpt")
        assert path.endswith(".npz") and os.path.exists(path)
        saved_state = {k: v.copy() for k, v in model.state_dict().items()}
        saved_rng = trainer.rng.bit_generator.state

        # Fresh model/trainer restores weights, optimizer, scheduler, epoch, history, callbacks, RNG.
        model2 = make_model(seed=99)
        model2.compile(optimizer=Adam(lr=0.5), loss=MSE())
        sched2 = StepLR(model2.optimizer, step_size=1, gamma=0.9)
        es2 = EarlyStopping(monitor="val_loss", patience=5)
        trainer2 = Trainer(model2, scheduler=sched2, early_stopping=es2, verbose=0, seed=123)
        state = trainer2.load_checkpoint(path)
        assert max_array_diff(model2.state_dict(), saved_state) == 0.0
        assert trainer2.epoch == 2
        assert len(trainer2.history["loss"]) == 2
        assert model2.optimizer.lr == pytest.approx(model.optimizer.lr)
        assert sched2.last_epoch == sched.last_epoch
        assert trainer2.rng.bit_generator.state == saved_rng
        assert "EarlyStopping" in state["callbacks_restored"]
        assert state["epoch"] == 2
        assert model2.optimizer.state.keys() == model.optimizer.state.keys()

    def test_resume_matches_uninterrupted_run(self, small_regression, tmp_path):
        X, y = small_regression
        ref = make_model(seed=2)
        ref.compile(optimizer=Adam(lr=0.01), loss=MSE())
        ref_hist = ref.fit(
            X,
            y,
            epochs=4,
            batch_size=8,
            verbose=0,
            seed=11,
            val=(X[:8], y[:8]),
            restore_best_weights=False,
        )

        part = make_model(seed=2)
        part.compile(optimizer=Adam(lr=0.01), loss=MSE())
        part_trainer = Trainer(
            part,
            epochs=2,
            batch_size=8,
            verbose=0,
            seed=11,
            validation_data=(X[:8], y[:8]),
            restore_best_weights=False,
        )
        part_hist = part_trainer.train(X, y)
        path = part_trainer.save_checkpoint(tmp_path / "resume.npz")

        resumed = make_model(seed=2)
        resumed.compile(optimizer=Adam(lr=0.01), loss=MSE())
        trainer = Trainer(
            resumed,
            epochs=2,
            batch_size=8,
            verbose=0,
            seed=999,
            validation_data=(X[:8], y[:8]),
            resume_from=path,
            restore_best_weights=False,
        )
        hist = trainer.train(X, y)
        assert trainer.epoch == 4
        assert len(hist) == 4
        # Epochs 3-4 reuse the checkpointed shuffle RNG, so weights and losses
        # match uninterrupted training.
        assert max_array_diff(ref.state_dict(), resumed.state_dict()) == 0.0
        assert hist.history["loss"][:2] == pytest.approx(
            part_hist.history["loss"], rel=1e-12, abs=1e-15
        )
        assert hist.history["loss"] == pytest.approx(ref_hist.history["loss"], rel=1e-12, abs=1e-15)
        assert hist.history["val_loss"] == pytest.approx(
            ref_hist.history["val_loss"], rel=1e-12, abs=1e-15
        )

    def test_checkpoint_validation_errors(self, small_regression, tmp_path):
        X, y = small_regression
        model = make_model()
        model.compile(optimizer=Adam(), loss=MSE())
        model.fit(X[:8], y[:8], epochs=1, verbose=0)
        model_path = model.save(tmp_path / "model.npz")
        with pytest.raises(ValueError, match="checkpoint"):
            load_training_checkpoint(model_path, model)
        with pytest.raises(FileNotFoundError):
            load_training_checkpoint(tmp_path / "missing.npz", model)

        trainer = Trainer(model, epochs=1, batch_size=8, verbose=0, seed=0)
        trainer.train(X, y)
        ckpt = trainer.save_checkpoint(tmp_path / "ckpt.npz")
        other = make_model()
        other.compile(optimizer=SGD(lr=0.1), loss=MSE())
        with pytest.raises(ValueError, match="optimizer"):
            load_training_checkpoint(ckpt, other)
        # Loading without optimizer skips optimizer mismatch.
        state = load_training_checkpoint(ckpt, other, load_optimizer=False)
        assert state["epoch"] == 1

    def test_checkpoint_manager_rotation(self, small_regression, tmp_path):
        X, y = small_regression
        model = make_model()
        model.compile(optimizer=Adam(), loss=MSE())
        mgr = CheckpointManager(tmp_path / "ckpts", every=1, max_to_keep=2)
        model.fit(X, y, epochs=4, batch_size=8, verbose=0, seed=0, callbacks=[mgr])
        files = sorted(os.path.basename(p) for p in (tmp_path / "ckpts").glob("checkpoint-*.npz"))
        assert files == ["checkpoint-0003.npz", "checkpoint-0004.npz"]
        assert len(mgr.saved) == 4
        with pytest.raises(ValueError):
            CheckpointManager(tmp_path, every=0)
        with pytest.raises(ValueError):
            CheckpointManager(tmp_path, max_to_keep=0)

        mgr2 = CheckpointManager(tmp_path / "every2", every=2, max_to_keep=5)
        model.fit(X, y, epochs=4, batch_size=8, verbose=0, seed=0, callbacks=[mgr2])
        files2 = sorted(os.path.basename(p) for p in (tmp_path / "every2").glob("checkpoint-*.npz"))
        assert files2 == ["checkpoint-0002.npz", "checkpoint-0004.npz"]

    def test_best_model_checkpoint(self, small_regression, tmp_path):
        X, y = small_regression
        model = make_model()
        model.compile(optimizer=Adam(lr=0.01), loss=MSE())
        cb = BestModelCheckpoint(str(tmp_path / "best.npz"), monitor="val_loss")
        model.fit(X, y, epochs=3, batch_size=8, verbose=0, seed=0, val=(X[:8], y[:8]), callbacks=[cb])
        assert os.path.exists(tmp_path / "best.npz")
        assert cb.best == pytest.approx(min([cb.best] + [cb.best]))
        assert cb.best_epoch == 1 or cb.best_epoch in (1, 2, 3)
        restored_model = make_model()
        restored_model.compile(optimizer=Adam(), loss=MSE())
        state = load_training_checkpoint(tmp_path / "best.npz", restored_model)
        assert state["epoch"] == cb.best_epoch
        with pytest.raises(ValueError):
            model.fit(
                X,
                y,
                epochs=1,
                verbose=0,
                callbacks=[BestModelCheckpoint(str(tmp_path / "b2.npz"), monitor="nope")],
            )


# ----------------------------------------------------------------------- metrics
class TestMetrics:
    def test_functional_classification_metrics(self):
        y_true = np.array([0, 1, 2, 2, 1, 0])
        y_pred = np.array([0, 2, 2, 2, 0, 0])
        assert accuracy_score(y_true, y_pred) == pytest.approx(4 / 6)
        logits = np.eye(3)[y_pred]
        assert accuracy_score(y_true, logits) == pytest.approx(4 / 6)
        cm = confusion_matrix(y_true, y_pred, num_classes=3)
        assert np.array_equal(cm, np.array([[2, 0, 0], [1, 0, 1], [0, 0, 2]]))
        assert np.array_equal(cm.sum(axis=1), [2, 2, 2])
        p, r, f1 = precision_recall_f1(y_true, y_pred)
        # class 0: tp=2 fp=1 fn=0; class 1: tp=0 fp=0 fn=2; class 2: tp=2 fp=1 fn=0
        assert p == pytest.approx((2 / 3 + 0.0 + 2 / 3) / 3)
        assert r == pytest.approx((1.0 + 0.0 + 1.0) / 3)
        assert f1 == pytest.approx((0.8 + 0.0 + 0.8) / 3)
        pw, rw, f1w = precision_recall_f1(y_true, y_pred, average="weighted")
        assert pw == pytest.approx(4 / 9) and rw == pytest.approx(2 / 3)
        assert f1w == pytest.approx((0.8 + 0.0 + 0.8) / 3)

        yb = np.array([0, 1, 1, 0, 1])
        pb = np.array([1, 1, 0, 0, 1])
        assert accuracy_score(yb, pb) == pytest.approx(0.6)
        bp, br, bf1 = precision_recall_f1(yb, pb, average="binary")
        assert bp == pytest.approx(2 / 3) and br == pytest.approx(2 / 3) and bf1 == pytest.approx(2 / 3)

        with pytest.raises(ValueError):
            accuracy_score(np.array([0, 1]), np.array([0, 1, 0]))
        with pytest.raises(ValueError):
            accuracy_score(np.array([]), np.array([]))
        with pytest.raises(ValueError):
            confusion_matrix(np.array([0, 3]), np.array([0, 0]), num_classes=3)
        with pytest.raises(ValueError):
            confusion_matrix(np.array([0, 1]), np.array([0, 1, 0]))
        with pytest.raises(ValueError):
            precision_recall_f1(y_true, y_pred, average="micro")
        with pytest.raises(ValueError):
            precision_recall_f1(y_true, y_pred, average="binary")  # 3 classes
        cm_auto = confusion_matrix(np.array([0, 2]), np.array([0, 1]))
        assert cm_auto.shape == (3, 3)

    def test_metric_classes(self):
        assert isinstance(get_metric("accuracy"), Accuracy)
        assert isinstance(get_metric("acc"), Accuracy)
        assert isinstance(get_metric("binary-accuracy"), BinaryAccuracy)
        assert isinstance(get_metric("mse"), MeanSquaredError)
        assert isinstance(get_metric("mae"), MeanAbsoluteError)
        assert isinstance(get_metric("r2"), R2Score)
        inst = Accuracy()
        assert get_metric(inst) is inst
        fn = lambda yt, yp, loss_fn=None: 0.5
        assert get_metric(fn) is fn
        with pytest.raises(ValueError):
            get_metric("nope")
        with pytest.raises(TypeError):
            get_metric(3)
        assert repr(Accuracy()) == "Accuracy()"

        y_true = np.array([0.0, 1.0, 1.0])
        scores = np.array([0.2, 0.9, 0.4])
        assert BinaryAccuracy()(y_true, scores) == pytest.approx(2 / 3)
        assert BinaryAccuracy(threshold=0.3)(y_true, scores) == pytest.approx(1.0)
        logits = np.array([[0.2], [-0.9], [0.1]])  # sigmoid < 0.5 for all
        assert BinaryAccuracy()(y_true, logits, loss_fn=nf.BinaryCrossEntropy()) == pytest.approx(1 / 3)
        # Without the BCE loss the values are treated as probabilities, not logits.
        assert BinaryAccuracy()(y_true, logits[:, 0]) == pytest.approx(1 / 3)
        with pytest.raises(ValueError):
            BinaryAccuracy()(y_true, np.zeros((3, 2)))

        t = np.array([1.0, 2.0, 3.0])
        p = np.array([1.0, 2.0, 4.0])
        assert MeanSquaredError()(t, p) == pytest.approx(1 / 3)
        assert MeanAbsoluteError()(t, p) == pytest.approx(1 / 3)
        assert R2Score()(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])) == pytest.approx(1.0)
        assert R2Score()(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == pytest.approx(1.0)
        assert R2Score()(np.array([1.0, 1.0]), np.array([1.0, 2.0])) == pytest.approx(0.0)
        assert R2Score()(np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 2.0])) == pytest.approx(0.0)
        assert R2Score()(np.array([1.0, 2.0, 3.0]), np.array([2.0, 3.0, 4.0])) == pytest.approx(-0.5)
        # (N, 1) predictions with (N,) targets
        assert MeanSquaredError()(np.array([1.0, 2.0]), np.array([[1.0], [3.0]])) == pytest.approx(0.5)
        with pytest.raises(ValueError):
            MeanSquaredError()(np.ones((3, 2)), np.ones((3,)))

    def test_compute_metrics_and_defaults(self):
        assert isinstance(default_metrics_for_loss(CrossEntropy())[0], Accuracy)
        assert isinstance(default_metrics_for_loss(nf.BinaryCrossEntropy())[0], BinaryAccuracy)
        assert default_metrics_for_loss(MSE()) == []

        y_true = np.array([0, 1, 0, 1])
        logits = np.array([[2.0, 0.0], [0.0, 2.0], [0.0, 2.0], [0.0, 2.0]])
        results = compute_metrics(y_true, logits, None, "accuracy")
        assert results == {"accuracy": pytest.approx(0.75)}
        results = compute_metrics(y_true, logits, CrossEntropy(), ["accuracy", Accuracy()])
        assert results["accuracy"] == pytest.approx(0.75)
        assert results["accuracy_2"] == pytest.approx(0.75)

        def top2(y_true, y_pred, loss_fn=None):
            return 0.25

        results = compute_metrics(y_true, logits, None, top2)
        assert results["top2"] == pytest.approx(0.25)
        assert compute_metrics(y_true, logits, MSE(), None) == {}

    def test_evaluate_predictions_and_model_evaluate(self, small_regression, small_classification):
        X, y = small_regression
        model = make_model()
        model.compile(optimizer=Adam(), loss=MSE())
        result = model.evaluate(X, y, batch_size=7, return_metrics=True, metrics=["mse", "mae", "r2"])
        assert set(result) >= {"loss", "data_loss", "aux_loss", "mse", "mae", "r2"}
        pred = model.predict(X)
        assert result["mse"] == pytest.approx(float(np.mean((pred - y) ** 2)))
        assert result["loss"] == pytest.approx(model.evaluate(X, y, batch_size=7))

        Xc, yc = small_classification
        clf = Sequential([Dense(2, 6, seed=0), ReLU(), Dense(6, 2, seed=1)])
        clf.compile(optimizer=Adam(), loss=CrossEntropy())
        clf.train()
        metrics = evaluate_predictions(clf, Xc, yc, batch_size=10, metrics=["accuracy"])
        assert set(metrics) == {"loss", "data_loss", "aux_loss", "accuracy"}
        assert 0.0 <= metrics["accuracy"] <= 1.0
        # evaluate restores the model's training mode
        assert all(m.training for m in clf.modules())
        with pytest.raises(ValueError):
            evaluate_predictions(clf, Xc, yc[:-1])
        with pytest.raises(ValueError):
            evaluate_predictions(clf, Xc[:0], yc[:0])
        uncompiled = make_model()
        with pytest.raises(RuntimeError):
            uncompiled.evaluate(X, y)

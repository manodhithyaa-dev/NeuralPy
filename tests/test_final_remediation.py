"""Final remediation checks for F-01, F-04 and F-05..F-08 contracts."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import neuralpy as nf


# =============================================================== helpers
def _state_copy(model):
    return {k: v.copy() for k, v in model.state_dict().items()}


def _state_diff(left, right):
    assert left.keys() == right.keys()
    return max((float(np.max(np.abs(left[k] - right[k]))) for k in left), default=0.0)


def _regression_model_and_data(lr=0.1):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(16, 3))
    y = rng.normal(size=(16, 1))
    model = nf.Sequential([nf.Dense(3, 1, seed=0)])
    model.compile(optimizer=nf.SGD(lr=lr), loss=nf.MSE())
    return X, y, model


def _softmax_reference(x, axis=-1):
    arr = np.asarray(x, dtype=np.float64)
    shifted = arr - np.max(arr, axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=axis, keepdims=True)


def _log_softmax_reference(x, axis=-1):
    arr = np.asarray(x, dtype=np.float64)
    shifted = arr - np.max(arr, axis=axis, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def _capture_weights_callback(store, *, at_epoch=None):
    class Capture(nf.Callback):
        def on_epoch_end(self, trainer):
            if at_epoch is None or at_epoch(trainer):
                store[trainer.epoch] = _state_copy(trainer.model)

    return Capture()


class _RestoreEpoch(nf.Callback):
    def __init__(self, snapshots, epoch):
        self.snapshots = snapshots
        self.epoch = epoch

    def on_train_end(self, trainer):
        trainer.model.load_state_dict(self.snapshots[self.epoch], strict=True)


class _AddOnTrainEnd(nf.Callback):
    def __init__(self, value):
        self.value = value

    def on_train_end(self, trainer):
        for parameter in trainer.model.parameters():
            parameter.data += self.value


# =============================================================== F-01
class TestF01SoftmaxMatrix:
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize(
        "transform",
        [
            lambda x: x,
            lambda x: x + 1e4,
            lambda x: x - 1e4,
            lambda x: x * 1e3,
        ],
        ids=["ordinary", "large_positive", "large_negative", "wide_scale"],
    )
    def test_finite_batched_values_axes_dtype_and_layer_parity(self, dtype, transform):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(2, 3, 4)).astype(dtype)
        x = transform(x).astype(dtype)
        rtol = 2e-6 if dtype is np.float32 else 1e-12
        atol = 2e-6 if dtype is np.float32 else 1e-12
        for axis in (0, 1, 2, -1, -2):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                sm = nf.softmax(x, axis=axis)
                lsm = nf.log_softmax(x, axis=axis)
                layer = nf.Softmax(axis=axis)(x)
            assert sm.dtype == dtype and lsm.dtype == dtype and layer.dtype == dtype
            assert sm.shape == x.shape and lsm.shape == x.shape
            assert np.all(np.isfinite(sm)) and np.all(np.isfinite(lsm))
            np.testing.assert_allclose(sm, _softmax_reference(x, axis=axis), rtol=rtol, atol=atol)
            np.testing.assert_allclose(lsm, _log_softmax_reference(x, axis=axis), rtol=rtol, atol=atol)
            np.testing.assert_allclose(sm.sum(axis=axis), 1.0, rtol=rtol, atol=atol)
            np.testing.assert_allclose(np.exp(lsm), sm, rtol=rtol, atol=atol)
            np.testing.assert_array_equal(layer, sm)

    @pytest.mark.parametrize(
        "dtype,row",
        [
            (np.float32, [3e38, -3e38, 0.0, 1.0]),
            (np.float64, [1e308, -1e308, 0.0, 1.0]),
        ],
    )
    def test_finite_extreme_rows_saturate_without_warnings(self, dtype, row):
        x = np.array([row], dtype=dtype)
        with warnings.catch_warnings():
            # RuntimeWarning is an error here; extreme subtraction must not leak one.
            warnings.simplefilter("error")
            sm = nf.softmax(x)
            lsm = nf.log_softmax(x)
            layer = nf.Softmax()(x)
        assert sm.dtype == dtype and lsm.dtype == dtype and layer.dtype == dtype
        np.testing.assert_array_equal(sm, np.array([[1.0, 0.0, 0.0, 0.0]], dtype=dtype))
        np.testing.assert_array_equal(layer, sm)
        assert lsm[0, 0] == 0.0
        assert np.isneginf(lsm[0, 1])  # difference exceeds the dtype range
        assert np.all(np.isfinite(sm))
        np.testing.assert_array_equal(lsm[0, 0], 0.0)
        assert float(sm.sum()) == 1.0

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_nonfinite_propagation_and_all_neg_inf_conventions(self, dtype):
        x = np.array(
            [
                [-np.inf, -np.inf, -np.inf],
                [-np.inf, 0.0, 1.0],
                [np.inf, 0.0, 1.0],
                [np.inf, -np.inf, 0.0],
                [np.nan, 0.0, 1.0],
                [0.0, np.nan, 1.0],
                [1.0, 2.0, 3.0],
            ],
            dtype=dtype,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sm = nf.softmax(x)
            lsm = nf.log_softmax(x)
            layer = nf.Softmax()(x)
        assert sm.dtype == dtype and lsm.dtype == dtype and layer.dtype == dtype
        np.testing.assert_array_equal(layer, sm)

        # All -inf convention: zeros / -inf, not NaN.
        np.testing.assert_array_equal(sm[0], np.zeros(3, dtype=dtype))
        assert np.all(lsm[0] == -np.inf)
        # Mixed finite / -inf remains a valid distribution.
        expected_mixed = np.array([0.0, 1.0 / (1.0 + np.e), np.e / (1.0 + np.e)])
        np.testing.assert_allclose(sm[1], expected_mixed, rtol=2e-6, atol=2e-6)
        assert lsm[1, 0] == -np.inf
        np.testing.assert_allclose(np.exp(lsm[1]), sm[1], rtol=2e-6, atol=2e-6)
        # +inf and NaN poison only their own rows, in both helpers and the layer.
        for index in (2, 3, 4, 5):
            assert np.all(np.isnan(sm[index])), f"softmax row {index}: {sm[index]}"
            assert np.all(np.isnan(lsm[index])), f"log_softmax row {index}: {lsm[index]}"
        np.testing.assert_allclose(sm[6], _softmax_reference(x[6]), rtol=2e-6, atol=2e-6)
        np.testing.assert_allclose(lsm[6], _log_softmax_reference(x[6]), rtol=2e-6, atol=2e-6)
        np.testing.assert_allclose(np.exp(lsm[6]), sm[6], rtol=2e-6, atol=2e-6)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_poisoning_is_per_slice_along_axis(self, dtype):
        x = np.array([[np.nan, 0.0, 1.0], [1.0, 2.0, 3.0]], dtype=dtype)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sm = nf.softmax(x, axis=0)
            lsm = nf.log_softmax(x, axis=0)
            layer = nf.Softmax(axis=0)(x)
        assert np.all(np.isnan(sm[:, 0]))
        assert np.all(np.isnan(lsm[:, 0]))
        assert np.all(np.isnan(layer[:, 0]))
        np.testing.assert_allclose(sm[:, 1:], _softmax_reference(x[:, 1:], axis=0), rtol=2e-6, atol=2e-6)
        np.testing.assert_allclose(lsm[:, 1:], _log_softmax_reference(x[:, 1:], axis=0), rtol=2e-6, atol=2e-6)
        np.testing.assert_allclose(sm[:, 1:].sum(axis=0), 1.0, rtol=2e-6, atol=2e-6)

    def test_integer_inputs_and_backward_consistency(self):
        x = np.array([[1, 2, 3], [4, 5, 6]])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sm = nf.softmax(x)
            lsm = nf.log_softmax(x)
            layer = nf.Softmax()(x)
        assert sm.dtype == np.float64 and lsm.dtype == np.float64 and layer.dtype == np.float64
        np.testing.assert_allclose(sm, _softmax_reference(x), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(lsm, _log_softmax_reference(x), rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(layer, sm)

        layer = nf.Softmax()
        x_poison = np.array([[np.nan, 0.0, 1.0], [1.0, 2.0, 3.0]])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            layer(x_poison)
            grad = layer.backward(np.ones_like(x_poison))
            layer(np.array([[1.0, 2.0, 3.0]]))
            grad_ok = layer.backward(np.ones((1, 3)))
        assert np.all(np.isnan(grad[0]))
        np.testing.assert_allclose(grad[1], 0.0, atol=1e-15)
        np.testing.assert_allclose(grad_ok, 0.0, atol=1e-15)

    @pytest.mark.parametrize(
        "loss,logits,target",
        [
            (nf.CrossEntropy(), np.array([[1e6, -1e6, 0.0], [-1e6, 1e6, 0.0]]), np.array([0, 1])),
            (nf.BinaryCrossEntropy(), np.array([[1e6], [-1e6]]), np.array([[1.0], [0.0]])),
        ],
        ids=["cross_entropy", "binary_cross_entropy"],
    )
    def test_extreme_logits_through_losses_are_finite(self, loss, logits, target):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            value, grad = loss(logits, target)
        assert np.isfinite(value) and value >= 0.0
        assert np.all(np.isfinite(grad))


# =============================================================== F-04
class TestF04RestorationPrecedence:
    @pytest.mark.parametrize(
        "es_restore,trainer_restore,expected_epoch",
        [
            (True, True, 2),
            (True, False, 2),
            (False, True, 1),
            (False, False, 3),
        ],
    )
    def test_early_stopping_and_trainer_restore_matrix(
        self, es_restore, trainer_restore, expected_epoch
    ):
        # lr=1.0 makes the real validation loss increase after epoch 1, so
        # the Trainer's best state is epoch 1.  The Pattern callback feeds
        # EarlyStopping a different sequence (best at epoch 2) so the two
        # restoration owners are distinguishable.
        X, y, model = _regression_model_and_data(lr=1.0)
        snapshots = {}

        class Pattern(nf.Callback):
            def on_epoch_end(self, trainer):
                trainer.history["val_loss"][-1] = [1.0, 0.5, 0.8][trainer.epoch - 1]
                snapshots[trainer.epoch] = _state_copy(trainer.model)

        es = nf.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=es_restore,
        )
        hist = model.fit(
            X,
            y,
            epochs=3,
            batch_size=16,
            shuffle=False,
            val=(X, y),
            seed=0,
            verbose=0,
            callbacks=[Pattern(), es],
            early_stopping=es,
            restore_best_weights=trainer_restore,
        )
        assert hist.best_epoch == 1
        assert es.best_epoch == 2
        assert (es.best_weights is not None) == es_restore
        assert _state_diff(model.state_dict(), snapshots[expected_epoch]) == 0.0
        assert _state_diff(snapshots[1], snapshots[3]) > 0.0
        assert _state_diff(snapshots[2], snapshots[3]) > 0.0

    def test_early_stopping_min_delta_is_preserved_against_trainer_restore(self):
        X, y, model = _regression_model_and_data(lr=0.1)
        snapshots = {}

        class Pattern(nf.Callback):
            def on_epoch_end(self, trainer):
                snapshots[trainer.epoch] = _state_copy(trainer.model)

        es = nf.EarlyStopping(
            monitor="val_loss",
            patience=10,
            min_delta=1e9,
            restore_best_weights=True,
        )
        hist = model.fit(
            X,
            y,
            epochs=3,
            batch_size=16,
            shuffle=False,
            val=(X, y),
            seed=0,
            verbose=0,
            callbacks=[Pattern(), es],
            early_stopping=es,
        )
        # Real validation loss decreases each epoch, so Trainer best is epoch
        # 3; min_delta=1e9 means ES considers only epoch 1 an improvement.
        assert hist.best_epoch == 3
        assert es.best_epoch == 1
        assert _state_diff(model.state_dict(), snapshots[1]) == 0.0

    def test_custom_restore_in_on_train_end_wins_over_trainer_restore(self):
        X, y, model = _regression_model_and_data()
        snapshots = {}
        hist = model.fit(
            X,
            y,
            epochs=3,
            batch_size=16,
            shuffle=False,
            val=(X, y),
            seed=0,
            verbose=0,
            callbacks=[_capture_weights_callback(snapshots), _RestoreEpoch(snapshots, 1)],
        )
        assert hist.best_epoch == 3
        assert _state_diff(snapshots[1], snapshots[3]) > 0.0
        assert _state_diff(model.state_dict(), snapshots[1]) == 0.0
        assert _state_diff(model.state_dict(), snapshots[3]) > 0.0

    def test_custom_weight_mutation_in_on_train_end_is_preserved(self):
        X, y, model = _regression_model_and_data()
        snapshots = {}
        hist = model.fit(
            X,
            y,
            epochs=3,
            batch_size=16,
            shuffle=False,
            val=(X, y),
            seed=0,
            verbose=0,
            callbacks=[_capture_weights_callback(snapshots), _AddOnTrainEnd(7.0)],
        )
        expected = {k: snapshots[3][k] + 7.0 for k in snapshots[3]}
        assert hist.best_epoch == 3
        assert _state_diff(model.state_dict(), expected) == 0.0
        assert _state_diff(model.state_dict(), snapshots[3]) > 0.0

    def test_custom_buffer_mutation_in_on_train_end_is_preserved(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(16, 3))
        y = rng.normal(size=(16, 1))
        model = nf.Sequential(
            [nf.Dense(3, 4, seed=0), nf.BatchNorm(4), nf.Dense(4, 1, seed=1)]
        )
        model.compile(optimizer=nf.SGD(lr=1.0), loss=nf.MSE())
        snapshots = {}
        observed = {}

        class Capture(nf.Callback):
            def on_epoch_end(self, trainer):
                snapshots[trainer.epoch] = _state_copy(trainer.model)

        class MutateBuffer(nf.Callback):
            def on_train_end(self, trainer):
                for module in trainer.model.modules():
                    if isinstance(module, nf.BatchNorm):
                        module.running_mean += 7.0
                        observed["running_mean"] = module.running_mean.copy()
                        observed["key"] = "layers.1.running_mean"

        hist = model.fit(
            X,
            y,
            epochs=3,
            batch_size=16,
            shuffle=False,
            val=(X, y),
            seed=0,
            verbose=0,
            callbacks=[Capture(), MutateBuffer()],
        )
        final = _state_copy(model)
        buffer_keys = tuple(key for key in snapshots[3] if "running_mean" in key)
        assert len(buffer_keys) == 1 and observed["key"] == buffer_keys[0]
        assert hist.best_epoch == 1
        assert _state_diff(snapshots[1], snapshots[3]) > 0.0
        expected = {
            key: snapshots[3][key] + 7.0 if key == buffer_keys[0] else snapshots[3][key]
            for key in snapshots[3]
        }
        assert _state_diff(final, expected) == 0.0
        assert np.array_equal(final[buffer_keys[0]], observed["running_mean"])
        assert not np.allclose(final[buffer_keys[0]], snapshots[1][buffer_keys[0]])

    @pytest.mark.parametrize(
        "order,expected_epoch",
        [((1, 2), 2), ((2, 1), 1)],
        ids=["last_callback_epoch2", "last_callback_epoch1"],
    )
    def test_multiple_custom_callbacks_follow_registration_order(self, order, expected_epoch):
        X, y, model = _regression_model_and_data()
        snapshots = {}
        callbacks = [_capture_weights_callback(snapshots)]
        callbacks.extend(_RestoreEpoch(snapshots, epoch) for epoch in order)
        model.fit(
            X,
            y,
            epochs=3,
            batch_size=16,
            shuffle=False,
            val=(X, y),
            seed=0,
            verbose=0,
            callbacks=callbacks,
        )
        assert _state_diff(model.state_dict(), snapshots[expected_epoch]) == 0.0

    def test_early_stopping_and_custom_callback_order_is_deterministic(self):
        # Custom callback registered before ES: ES restores last on_train_end.
        X, y, model = _regression_model_and_data()
        snapshots = {}
        es = nf.EarlyStopping(
            monitor="val_loss", patience=10, min_delta=1e9, restore_best_weights=True
        )
        model.fit(
            X,
            y,
            epochs=3,
            batch_size=16,
            shuffle=False,
            val=(X, y),
            seed=0,
            verbose=0,
            callbacks=[_capture_weights_callback(snapshots), _AddOnTrainEnd(5.0), es],
            early_stopping=es,
        )
        assert _state_diff(model.state_dict(), snapshots[1]) == 0.0

        # Custom callback registered after ES: its mutation runs after ES restore.
        X, y, model = _regression_model_and_data()
        snapshots = {}
        es = nf.EarlyStopping(
            monitor="val_loss", patience=10, min_delta=1e9, restore_best_weights=True
        )
        model.fit(
            X,
            y,
            epochs=3,
            batch_size=16,
            shuffle=False,
            val=(X, y),
            seed=0,
            verbose=0,
            callbacks=[_capture_weights_callback(snapshots), es, _AddOnTrainEnd(5.0)],
            early_stopping=es,
        )
        expected = {k: snapshots[1][k] + 5.0 for k in snapshots[1]}
        assert _state_diff(model.state_dict(), expected) == 0.0

    def test_early_stopping_never_captures_weights_trainer_restores(self):
        X, y, model = _regression_model_and_data(lr=1.0)
        snapshots = {}

        class Capture(nf.Callback):
            def on_epoch_end(self, trainer):
                snapshots[trainer.epoch] = _state_copy(trainer.model)

        es = nf.EarlyStopping(
            monitor="val_loss",
            patience=10,
            baseline=-1.0,
            restore_best_weights=True,
        )
        hist = model.fit(
            X,
            y,
            epochs=3,
            batch_size=16,
            shuffle=False,
            val=(X, y),
            seed=0,
            verbose=0,
            callbacks=[Capture(), es],
            early_stopping=es,
        )
        assert es.best is None and es.best_weights is None
        assert hist.best_epoch == 1
        assert _state_diff(model.state_dict(), snapshots[1]) == 0.0
        assert _state_diff(model.state_dict(), snapshots[3]) > 0.0

    def test_callback_can_opt_out_of_trainer_restore(self):
        X, y, model = _regression_model_and_data(lr=1.0)
        snapshots = {}

        class Capture(nf.Callback):
            def on_epoch_end(self, trainer):
                snapshots[trainer.epoch] = _state_copy(trainer.model)

        class OptOut(nf.Callback):
            def on_train_end(self, trainer):
                trainer.restore_best_weights = False

        hist = model.fit(
            X,
            y,
            epochs=3,
            batch_size=16,
            shuffle=False,
            val=(X, y),
            seed=0,
            verbose=0,
            callbacks=[Capture(), OptOut()],
        )
        assert hist.best_epoch == 1
        assert _state_diff(model.state_dict(), snapshots[3]) == 0.0
        assert _state_diff(model.state_dict(), snapshots[1]) > 0.0

    def test_training_without_validation_still_runs_callbacks(self):
        X, y, model = _regression_model_and_data()
        snapshots = {}
        hist = model.fit(
            X,
            y,
            epochs=3,
            batch_size=16,
            shuffle=False,
            seed=0,
            verbose=0,
            restore_best_weights=True,
            callbacks=[_capture_weights_callback(snapshots), _RestoreEpoch(snapshots, 1)],
        )
        assert hist.best_epoch is None
        assert _state_diff(model.state_dict(), snapshots[1]) == 0.0

    def test_no_best_checkpoint_captured_preserves_callback_changes(self):
        X, y, model = _regression_model_and_data()
        snapshots = {}
        hist = model.fit(
            X,
            y,
            epochs=1,
            batch_size=16,
            shuffle=False,
            val=(X, y),
            validation_freq=2,  # no validation runs in this single epoch
            seed=0,
            verbose=0,
            restore_best_weights=True,
            callbacks=[_capture_weights_callback(snapshots), _AddOnTrainEnd(7.0)],
        )
        expected = {k: snapshots[1][k] + 7.0 for k in snapshots[1]}
        assert hist.best_epoch is None
        assert _state_diff(model.state_dict(), expected) == 0.0

    def test_exception_in_on_train_end_propagates_without_trainer_restore(self):
        X, y, model = _regression_model_and_data()
        snapshots = {}

        class Pattern(nf.Callback):
            def on_epoch_end(self, trainer):
                trainer.history["val_loss"][-1] = [1.0, 0.8, 0.9][trainer.epoch - 1]
                snapshots[trainer.epoch] = _state_copy(trainer.model)

        class Boom(nf.Callback):
            def on_train_end(self, trainer):
                raise RuntimeError("boom in on_train_end")

        with pytest.raises(RuntimeError, match="boom in on_train_end"):
            model.fit(
                X,
                y,
                epochs=3,
                batch_size=16,
                shuffle=False,
                val=(X, y),
                seed=0,
                verbose=0,
                callbacks=[Pattern(), _AddOnTrainEnd(3.0), Boom()],
            )
        # Callback mutation before the exception persists; Trainer does not restore.
        expected = {k: snapshots[3][k] + 3.0 for k in snapshots[3]}
        assert _state_diff(model.state_dict(), expected) == 0.0
        assert _state_diff(model.state_dict(), snapshots[2]) > 0.0

    def test_early_termination_still_fires_on_train_end_with_callback_precedence(self):
        X, y, model = _regression_model_and_data()
        snapshots = {}

        class StopAt2(nf.Callback):
            def on_epoch_end(self, trainer):
                snapshots[trainer.epoch] = _state_copy(trainer.model)
                if trainer.epoch == 2:
                    trainer.stop_training = True

        hist = model.fit(
            X,
            y,
            epochs=5,
            batch_size=16,
            shuffle=False,
            val=(X, y),
            seed=0,
            verbose=0,
            callbacks=[StopAt2(), _RestoreEpoch(snapshots, 1)],
        )
        assert len(hist) == 2 and hist.stopped_epoch == 2
        assert _state_diff(model.state_dict(), snapshots[1]) == 0.0
        assert _state_diff(model.state_dict(), snapshots[2]) > 0.0


# =============================================================== F-05..F-08
class TestRetainedContractsRecheck:
    def test_f05_scheduler_load_state_dict_defers_lr_push_to_next_step(self):
        opt = nf.SGD(lr=1.0)
        scheduler = nf.StepLR(opt, step_size=2, gamma=0.1)
        scheduler.step()
        scheduler.step()
        state = scheduler.state_dict()

        opt2 = nf.SGD(lr=0.3)
        restored = nf.StepLR(opt2, step_size=2, gamma=0.1)
        restored.load_state_dict(state)
        assert restored.last_epoch == 2
        assert restored.get_lr() == pytest.approx(0.1)
        assert opt2.lr == pytest.approx(0.3)  # not pushed until next step
        assert restored.get_last_lr() == pytest.approx(0.3)
        assert restored.step() == pytest.approx(0.1)
        assert opt2.lr == pytest.approx(0.1)

    def test_f06_empty_batch_policy(self):
        empty = np.zeros((0, 4))
        for layer in (
            nf.Dense(4, 3, seed=0),
            nf.ReLU(),
            nf.Dropout(0.5, seed=0),
            nf.Softmax(),
        ):
            out = layer(empty)
            assert out.shape[0] == 0
        model = nf.Sequential([nf.Dense(4, 3, seed=0)])
        model.compile(optimizer=nf.SGD(lr=0.1), loss=nf.MSE())
        assert model.predict(empty).shape == (0, 3)
        for layer in (nf.BatchNorm(4), nf.LayerNorm(4)):
            with pytest.raises(ValueError):
                layer(empty)
        with pytest.raises(ValueError):
            nf.MoELayer(4, 3, num_experts=2, seed=0)(empty)
        with pytest.raises(ValueError):
            nf.CrossEntropy()(np.zeros((0, 3)), np.zeros((0,), dtype=int))
        with pytest.raises(ValueError, match="empty"):
            model.fit(empty, np.zeros((0, 3)), epochs=1, verbose=0)

    def test_f07_state_dict_returns_live_views(self):
        model = nf.Sequential([nf.Dense(3, 2, seed=0)])
        state = model.state_dict()
        weight_view = state["layers.0.W"]
        before = weight_view.copy()
        model.parameters()[0].data += 1.0
        assert state["layers.0.W"] is model.parameters()[0].data
        assert not np.array_equal(state["layers.0.W"], before)
        snapshot = {k: v.copy() for k, v in model.state_dict().items()}
        model.parameters()[0].data += 1.0
        assert np.array_equal(snapshot["layers.0.W"], before + 1.0)

    def test_f08_from_config_roundtrips_structure_not_weights(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(4, 3))
        model = nf.MLP(3, 2, hidden_dims=(4,), loss="mse", seed=1)
        config = model.get_config()
        nf.set_seed(20261229)  # deterministic different initialization stream
        clone = type(model).from_config(config)
        assert type(clone) is type(model)
        assert clone.get_config() == config
        assert clone.count_params() == model.count_params()
        assert set(clone.state_dict()) == set(model.state_dict())
        assert any(
            not np.array_equal(model.state_dict()[key], clone.state_dict()[key])
            for key in model.state_dict()
        )
        assert not np.array_equal(model.predict(X), clone.predict(X))

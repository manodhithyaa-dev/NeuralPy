"""Regression tests for the nine defects fixed in the remediation phase.

Each test is written to fail on the pre-fix implementation and pass afterwards.
See ``audit/BUG_AUDIT_REPORT.md`` and ``audit/REMEDIATION_REPORT.md`` for the
full descriptions.
"""
from __future__ import annotations

import copy
import os
import warnings

import numpy as np
import pytest

import numpyforge as nf
from numpyforge import (
    Dense,
    Dropout,
    EarlyStopping,
    MLP,
    ModelCheckpoint,
    ReLU,
    Sequential,
    SparseMoE,
)
from numpyforge.core.gradients import grad_check_layer, grad_check_model
from numpyforge.core.operations import log_softmax, softmax
from numpyforge.moe import MoELayer
from numpyforge.moe.expert import Expert
from numpyforge.profiling import estimate_training_memory, optimizer_state_memory
from numpyforge.utils.random import get_global_rng


# --------------------------------------------------------------------- helpers
def _rng_state():
    return copy.deepcopy(get_global_rng().bit_generator.state)


# ============================================================= BUG-001 (RNG)
class TestBug001ExpertRngPropagation:
    def test_seeded_expert_dropout_is_reproducible(self):
        x = np.random.default_rng(0).normal(size=(16, 4))
        e1 = Expert(4, 3, hidden_dims=(5,), dropout=0.3, seed=7)
        e2 = Expert(4, 3, hidden_dims=(5,), dropout=0.3, seed=7)
        e1.train()
        e2.train()
        assert np.allclose(e1(x, training=True), e2(x, training=True))

    def test_seeded_moe_layer_dropout_is_reproducible(self):
        x = np.random.default_rng(0).normal(size=(16, 4))
        m1 = MoELayer(4, 3, num_experts=3, hidden_dims=(5,), top_k=2, dropout=0.3, seed=7)
        m2 = MoELayer(4, 3, num_experts=3, hidden_dims=(5,), top_k=2, dropout=0.3, seed=7)
        m1.train()
        m2.train()
        assert np.allclose(m1(x, training=True), m2(x, training=True))

    def test_seeded_expert_does_not_consume_global_rng(self):
        x = np.random.default_rng(0).normal(size=(8, 4))
        e = Expert(4, 3, hidden_dims=(5,), dropout=0.5, seed=3)
        e.train()
        before = _rng_state()
        for _ in range(3):
            e(x, training=True)
        assert _rng_state() == before

    def test_different_seeds_give_different_dropout(self):
        x = np.random.default_rng(0).normal(size=(16, 4))
        e1 = Expert(4, 3, hidden_dims=(5,), dropout=0.3, seed=1)
        e2 = Expert(4, 3, hidden_dims=(5,), dropout=0.3, seed=2)
        e1.train()
        e2.train()
        assert not np.allclose(e1(x, training=True), e2(x, training=True))

    def test_expert_accepts_explicit_rng(self):
        x = np.random.default_rng(0).normal(size=(8, 4))
        e1 = Expert(4, 3, hidden_dims=(5,), dropout=0.3, rng=np.random.default_rng(11))
        e2 = Expert(4, 3, hidden_dims=(5,), dropout=0.3, rng=np.random.default_rng(11))
        e1.train()
        e2.train()
        assert np.allclose(e1(x, training=True), e2(x, training=True))


# ======================================================== BUG-002 (activation)
class TestBug002ActivationAliasing:
    def test_expert_layer_activations_are_independent(self):
        e = Expert(4, 3, hidden_dims=(5, 5), activation=ReLU(), seed=0)
        acts = [m for _, m in e.named_modules() if isinstance(m, ReLU)]
        assert len(acts) == 2
        assert len({id(a) for a in acts}) == 2

    def test_expert_with_layer_activation_gradient_is_correct(self):
        x = np.random.default_rng(0).normal(size=(8, 4))
        e = Expert(4, 3, hidden_dims=(5, 5), activation=ReLU(), seed=0)
        report = grad_check_layer(e, x, training=False, rtol=1e-4, atol=1e-6)
        assert report["passed"], report["failures"][:3]

    def test_moe_layer_with_layer_activation_backward_runs(self):
        x = np.random.default_rng(0).normal(size=(8, 4))
        layer = MoELayer(4, 3, num_experts=2, hidden_dims=(5, 5), top_k=1, activation=ReLU(), seed=0)
        out = layer(x, training=False)
        dx = layer.backward(np.ones_like(out))  # must not raise a broadcast error
        assert dx.shape == x.shape

    def test_string_activation_still_works(self):
        x = np.random.default_rng(0).normal(size=(8, 4))
        e = Expert(4, 3, hidden_dims=(5, 5), activation="relu", seed=0)
        report = grad_check_layer(e, x, training=False, rtol=1e-4, atol=1e-6)
        assert report["passed"]


# ===================================================== BUG-003 (serialization)
class TestBug003ResidualMLPBlockSerialization:
    def test_norm_none_config_round_trip(self):
        block = nf.ResidualMLPBlock(4, norm=None, seed=0)
        cfg = nf.layer_to_config(block)
        assert cfg["norm"] is None
        rebuilt = nf.layer_from_config(cfg)
        assert rebuilt.norm is None

    @pytest.mark.parametrize("norm", [None, "batchnorm", "layernorm"])
    def test_from_config_round_trip(self, norm):
        block = nf.ResidualMLPBlock(4, norm=norm, seed=0)
        cfg = nf.layer_to_config(block)
        rebuilt = nf.layer_from_config(cfg)  # must not raise
        # Structural round-trip (weights are restored separately from a state dict).
        assert nf.layer_to_config(rebuilt)["norm"] == cfg["norm"]
        assert type(rebuilt.norm).__name__ == type(block.norm).__name__

    def test_sequential_with_norm_none_saves_and_loads(self, tmp_path):
        model = Sequential([nf.ResidualMLPBlock(4, norm=None, seed=0), Dense(4, 2, seed=0)])
        path = str(tmp_path / "m.npz")
        model.save(path)
        restored = nf.load_model(path)
        x = np.random.default_rng(0).normal(size=(6, 4))
        assert np.allclose(model.predict(x), restored.predict(x))


# ================================================ BUG-004 (history/callbacks)
class TestBug004HistoryAndCallbacks:
    @pytest.mark.parametrize("freq", [1, 2, 3])
    def test_history_lists_are_aligned(self, freq):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(40, 4))
        y = rng.integers(0, 3, size=40)
        model = MLP(4, 3, hidden_dims=(8,), loss="cross_entropy", optimizer="adam", lr=0.01, seed=0)
        hist = model.fit(
            X, y, epochs=6, batch_size=8, val=(X, y), validation_freq=freq, verbose=0, seed=0
        )
        lengths = {len(v) for v in hist.history.values()}
        assert lengths == {len(hist.epoch)}
        assert len(hist.history["loss"]) == 6

    def test_skipped_validation_epochs_are_nan(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(32, 4))
        y = rng.integers(0, 3, size=32)
        model = MLP(4, 3, hidden_dims=(8,), loss="cross_entropy", optimizer="adam", lr=0.01, seed=0)
        hist = model.fit(
            X, y, epochs=6, batch_size=8, val=(X, y), validation_freq=2, verbose=0, seed=0
        )
        val = hist.history["val_loss"]
        # epochs 1,3,5 skip validation (1-based epoch, 1 % 2 != 0)
        assert np.isnan(val[0]) and np.isnan(val[2]) and np.isnan(val[4])
        assert np.isfinite(val[1]) and np.isfinite(val[3]) and np.isfinite(val[5])

    def test_early_stopping_does_not_advance_on_non_validation_epochs(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(32, 4))
        y = rng.integers(0, 3, size=32)
        model = MLP(4, 3, hidden_dims=(8,), loss="cross_entropy", optimizer="adam", lr=0.01, seed=0)
        es = EarlyStopping(monitor="val_loss", patience=3)
        # Must not raise "monitor not found" before the first validation epoch.
        hist = model.fit(
            X, y, epochs=6, batch_size=8, val=(X, y), validation_freq=2,
            early_stopping=es, verbose=0, seed=0,
        )
        assert len(hist) == 6

    def test_early_stopping_with_validation_freq_does_not_crash(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(32, 4))
        y = rng.integers(0, 2, size=32)
        model = MLP(4, 2, hidden_dims=(8,), loss="cross_entropy", optimizer="adam", lr=0.05, seed=0)
        es = EarlyStopping(monitor="val_loss", patience=2)
        hist = model.fit(
            X, y, epochs=4, batch_size=8, val=(X, y), validation_freq=2,
            early_stopping=es, verbose=0, seed=0,
        )
        assert hist.stopped_epoch is None or hist.stopped_epoch >= 1

    def test_model_checkpoint_with_validation_freq(self, tmp_path):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(32, 4))
        y = rng.integers(0, 3, size=32)
        model = MLP(4, 3, hidden_dims=(8,), loss="cross_entropy", optimizer="adam", lr=0.01, seed=0)
        cb = ModelCheckpoint(str(tmp_path / "best.npz"), monitor="val_loss", save_best_only=True)
        model.fit(
            X, y, epochs=6, batch_size=8, val=(X, y), validation_freq=2,
            callbacks=[cb], verbose=0, seed=0,
        )
        assert os.path.exists(str(tmp_path / "best.npz"))

    def test_missing_monitor_without_validation_still_raises(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(16, 4))
        y = rng.integers(0, 3, size=16)
        model = MLP(4, 3, hidden_dims=(8,), loss="cross_entropy", optimizer="adam", seed=0)
        with pytest.raises(ValueError, match="monitor"):
            model.fit(X, y, epochs=1, verbose=0, early_stopping=EarlyStopping(monitor="val_loss"))


# ================================================== BUG-005 (softmax -inf row)
class TestBug005SoftmaxAllNegInf:
    def test_softmax_all_neg_inf_is_zero(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # any RuntimeWarning fails the test
            out = softmax(np.array([[-np.inf, -np.inf, -np.inf]]))
        assert np.array_equal(out, np.zeros((1, 3)))

    def test_log_softmax_all_neg_inf_is_neg_inf(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = log_softmax(np.array([[-np.inf, -np.inf]]))
        assert np.all(out == -np.inf)

    def test_mixed_rows_still_normalise(self):
        x = np.array([[-np.inf, 0.0, -np.inf], [1.0, 2.0, 3.0]])
        out = softmax(x)
        assert np.allclose(out[0], [0.0, 1.0, 0.0])
        assert np.allclose(out[1].sum(), 1.0)

    def test_softmax_layer_handles_neg_inf(self):
        layer = nf.Softmax()
        out = layer(np.array([[-np.inf, -np.inf]]), training=False)
        assert np.array_equal(out, np.zeros((1, 2)))


# ============================================== BUG-006 (evaluate + reg)
class TestBug006EvaluateIncludesRegularization:
    def test_evaluate_loss_includes_regularization(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(32, 4))
        y = rng.integers(0, 3, size=32)
        model = MLP(
            4, 3, hidden_dims=(8,), loss="cross_entropy", optimizer="adam", lr=0.01, l2=0.5, seed=0
        )
        result = model.evaluate(X, y, return_metrics=True)
        reg = model.regularization_loss()
        assert reg > 0.0
        assert result["loss"] == pytest.approx(result["data_loss"] + result["aux_loss"] + reg, rel=1e-9)

    def test_unregularized_loss_equals_data_plus_aux(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(32, 4))
        y = rng.integers(0, 3, size=32)
        model = MLP(4, 3, hidden_dims=(8,), loss="cross_entropy", optimizer="adam", seed=0)
        result = model.evaluate(X, y, return_metrics=True)
        assert result["loss"] == pytest.approx(result["data_loss"] + result["aux_loss"])

    def test_evaluate_does_not_add_gradients(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(16, 4))
        y = rng.integers(0, 3, size=16)
        model = MLP(4, 3, hidden_dims=(8,), loss="cross_entropy", optimizer="adam", l1=0.1, seed=0)
        model.zero_grad()
        model.evaluate(X, y)
        assert all(np.all(p.grad == 0.0) for p in model.parameters())


# ============================================ BUG-007 (grad_check ReLU kink)
class TestBug007GradientCheckKink:
    def test_relu_model_gradient_check_passes(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(8, 4))
        model = MLP(4, 4, hidden_dims=(6, 2), activation="relu", loss="mse", seed=0)
        report = grad_check_model(model, X, X, rtol=1e-4, atol=1e-6)
        assert report["passed"], report["failures"][:3]
        assert report["non_smooth"] >= 1

    def test_smooth_activation_still_passes_with_no_kinks(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(8, 4))
        model = MLP(4, 4, hidden_dims=(6, 2), activation="tanh", loss="mse", seed=0)
        report = grad_check_model(model, X, X, rtol=1e-4, atol=1e-6)
        assert report["passed"]
        assert report["non_smooth"] == 0

    def test_wrong_gradient_is_still_reported(self):
        class Bad(Sequential):
            def __init__(self):
                super().__init__([Dense(3, 3, seed=0)])
                self.W = nf.Parameter(np.ones((3, 3)), name="W")

            def forward(self, x, training=None):
                self._x = np.asarray(x)
                return self._x @ self.W.data

            def backward(self, grad):
                self.W.grad += (self._x.T @ grad) * 2.0  # deliberately wrong
                return grad @ self.W.data.T

        rng = np.random.default_rng(0)
        model = Bad()
        model.compile(optimizer="sgd", loss="mse")
        report = grad_check_model(model, rng.normal(size=(4, 3)), rng.normal(size=(4, 3)))
        assert not report["passed"]

    def test_layer_check_reports_non_smooth(self):
        rng = np.random.default_rng(0)
        # A single ReLU whose input contains an exact zero.
        layer = ReLU()
        x = np.array([[0.0, 1.0, -1.0]])
        report = grad_check_layer(layer, x, training=False)
        assert "non_smooth" in report


# ============================================ BUG-008 (summary double count)
class TestBug008SummarySharedParameters:
    def test_summary_rows_sum_to_total(self):
        import re

        shared = Dense(4, 4, seed=0)
        model = Sequential([shared, ReLU(), shared])
        text = model.summary(print_fn=None)
        total = model.count_params(trainable_only=False)
        row_counts = []
        for line in text.splitlines():
            if line.startswith(("Total", "Trainable", "Non-trainable", "Layer", "Model:", "=")):
                continue
            match = re.search(r"([\d,]+)\s*$", line)
            if match and " (" in line:
                row_counts.append(int(match.group(1).replace(",", "")))
        assert sum(row_counts) == total
        assert f"{total:,}" in text

    def test_summary_counts_nested_modules(self):
        model = SparseMoE(4, 2, num_experts=3, hidden_dims=(5,), top_k=2, seed=0)
        text = model.summary(print_fn=None)
        assert f"{model.count_params(trainable_only=False):,}" in text


# ============================================ BUG-009 (optimizer memory)
class TestBug009OptimizerMemory:
    def test_stateless_sgd_reports_zero_optimizer_bytes(self):
        model = MLP(4, 3, hidden_dims=(8,), loss="mse", optimizer=nf.SGD(lr=0.1), seed=0)
        est = estimate_training_memory(model)
        assert est["optimizer_state_bytes"] == 0
        assert "estimated(0 slots" in est["optimizer_bytes_source"]

    def test_adam_reports_two_slots(self):
        model = MLP(4, 3, hidden_dims=(8,), loss="mse", optimizer=nf.Adam(lr=0.01), seed=0)
        est = estimate_training_memory(model)
        assert est["optimizer_state_bytes"] == est["trainable_parameter_bytes"] * 2

    def test_explicit_optimizer_slots_override(self):
        model = MLP(4, 3, hidden_dims=(8,), loss="mse", optimizer=nf.SGD(lr=0.1), seed=0)
        est = estimate_training_memory(model, optimizer_slots=3)
        assert est["optimizer_state_bytes"] == est["trainable_parameter_bytes"] * 3

    @pytest.mark.parametrize(
        "optimizer,slots",
        [
            (nf.SGD(lr=0.1), 0),
            (nf.SGD(lr=0.1, momentum=0.9), 1),
            (nf.Adam(lr=0.01), 2),
            (nf.Adam(lr=0.01, amsgrad=True), 3),
            (nf.AdamW(lr=0.01), 2),
            (nf.RMSProp(lr=0.01), 1),
            (nf.RMSProp(lr=0.01, centered=True), 2),
            (nf.RMSProp(lr=0.01, momentum=0.9), 2),
        ],
    )
    def test_state_slots(self, optimizer, slots):
        assert optimizer.state_slots == slots

    def test_actual_state_used_after_step(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(8, 4))
        y = rng.normal(size=(8, 3))
        model = MLP(4, 3, hidden_dims=(8,), loss="mse", optimizer=nf.Adam(lr=0.01), seed=0)
        model.train_step(X, y)
        est = estimate_training_memory(model)
        assert est["optimizer_bytes_source"] == "actual"
        assert est["optimizer_state_bytes"] == optimizer_state_memory(model.optimizer)["total_bytes"]

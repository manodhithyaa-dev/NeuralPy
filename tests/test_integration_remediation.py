"""Integration and robustness tests added during the remediation phase.

These exercise cross-component behaviour (MoE + dropout + seed, validation
frequency + callbacks, serialization, parallel execution) and the concurrency /
process-pool areas flagged as unverified by the audit.
"""
from __future__ import annotations

import os
import threading

import numpy as np
import pytest

import numpyforge as nf
from numpyforge.moe import MoELayer
from numpyforge.parallel import (
    DataParallelRunner,
    InferenceParallel,
    MultiprocessingBackend,
    ThreadBackend,
)


# --------------------------------------------------------------- module-level
def _raise_in_worker(_item):
    raise RuntimeError("worker boom")


def _identity(item):
    return item


# ================================================== MoE + dropout + seed (E2E)
class TestMoeDropoutReproducibilityIntegration:
    def test_sparse_moe_training_is_reproducible_with_dropout(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(48, 4))
        y = rng.integers(0, 3, size=48)

        def build():
            return nf.SparseMoE(
                4, 3, num_experts=4, hidden_dims=(16,), top_k=2, dropout=0.3,
                loss="cross_entropy", optimizer="adam", lr=0.01, seed=5,
            )

        a, b = build(), build()
        ha = a.fit(X, y, epochs=4, batch_size=16, verbose=0, seed=0)
        hb = b.fit(X, y, epochs=4, batch_size=16, verbose=0, seed=0)
        assert np.allclose(ha.history["loss"], hb.history["loss"])
        assert np.allclose(a.predict(X), b.predict(X))

    def test_moe_layer_direct_use_is_reproducible(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(24, 4))
        a = MoELayer(4, 3, num_experts=3, hidden_dims=(8,), top_k=2, dropout=0.4, seed=9)
        b = MoELayer(4, 3, num_experts=3, hidden_dims=(8,), top_k=2, dropout=0.4, seed=9)
        a.train()
        b.train()
        for _ in range(3):
            assert np.allclose(a(x, training=True), b(x, training=True))

    def test_moe_gradients_reproducible_with_dropout(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(16, 4))
        a = MoELayer(4, 3, num_experts=3, hidden_dims=(8,), top_k=2, dropout=0.3, seed=2)
        b = MoELayer(4, 3, num_experts=3, hidden_dims=(8,), top_k=2, dropout=0.3, seed=2)
        a.train()
        b.train()
        ga = np.ones((16, 3))
        a.zero_grad()
        a(x, training=True)
        a.backward(ga)
        b.zero_grad()
        b(x, training=True)
        b.backward(ga)
        pa = dict(a.named_parameters())
        pb = dict(b.named_parameters())
        for name in pa:
            assert np.allclose(pa[name].grad, pb[name].grad), name


# ============================================ validation freq + callbacks (E2E)
class TestValidationFreqIntegration:
    @pytest.mark.parametrize("freq", [1, 2, 4])
    def test_history_and_callbacks_are_consistent(self, freq, tmp_path):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(40, 4))
        y = rng.integers(0, 3, size=40)
        model = nf.MLP(4, 3, hidden_dims=(8,), loss="cross_entropy", optimizer="adam", lr=0.01, seed=0)
        cb = nf.ModelCheckpoint(str(tmp_path / "b.npz"), monitor="val_loss")
        es = nf.EarlyStopping(monitor="val_loss", patience=10)
        hist = model.fit(
            X, y, epochs=8, batch_size=8, val=(X, y), validation_freq=freq,
            callbacks=[cb], early_stopping=es, verbose=0, seed=0,
        )
        assert {len(v) for v in hist.history.values()} == {len(hist.epoch)}
        assert os.path.exists(str(tmp_path / "b.npz"))

    def test_csv_logger_with_validation_freq(self, tmp_path):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(32, 4))
        y = rng.integers(0, 3, size=32)
        path = str(tmp_path / "h.csv")
        model = nf.MLP(4, 3, hidden_dims=(8,), loss="cross_entropy", optimizer="adam", lr=0.01, seed=0)
        model.fit(
            X, y, epochs=4, batch_size=8, val=(X, y), validation_freq=2,
            callbacks=[nf.CSVLogger(path)], verbose=0, seed=0,
        )
        with open(path) as fh:
            lines = [ln for ln in fh.read().strip().splitlines() if ln]
        assert len(lines) == 5  # header + 4 epochs


# ==================================================== serialization integration
class TestSerializationIntegration:
    def test_moe_save_load_training_continues_identically(self, tmp_path):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(32, 4))
        y = rng.integers(0, 3, size=32)
        a = nf.SparseMoE(4, 3, num_experts=3, hidden_dims=(8,), top_k=2, loss="cross_entropy", seed=0)
        a.fit(X, y, epochs=3, batch_size=8, verbose=0, seed=0)
        path = str(tmp_path / "m.npz")
        a.save(path)
        b = nf.load_model(path)
        for _ in range(3):
            a.train_step(X, y)
            b.train_step(X, y)
        assert np.allclose(a.predict(X), b.predict(X))

    def test_pruned_model_survives_save_load(self, tmp_path):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(32, 4))
        y = rng.normal(size=(32, 3))
        model = nf.MLP(4, 3, hidden_dims=(8,), loss="mse", optimizer="adam", seed=0)
        model.prune(0.5)
        path = str(tmp_path / "m.npz")
        model.save(path)
        restored = nf.load_model(path)
        W = restored.layers[0].W
        assert W.mask is not None
        assert np.all(W.data[~W.mask] == 0.0)


# ==================================================== concurrency / threads
class TestConcurrency:
    def test_independent_moe_layers_are_thread_safe(self):
        """Separate MoELayer instances have no shared state and can run concurrently."""
        rng = np.random.default_rng(0)
        x = rng.normal(size=(16, 4))
        layers = [
            MoELayer(4, 3, num_experts=3, hidden_dims=(8,), top_k=2, seed=i) for i in range(4)
        ]
        expected = [layer(x, training=False) for layer in layers]
        results = [None] * len(layers)
        errors = []

        def run(i):
            try:
                for _ in range(5):
                    results[i] = layers[i](x, training=False)
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=run, args=(i,)) for i in range(len(layers))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        for i in range(len(layers)):
            assert np.allclose(expected[i], results[i])

    def test_shared_moe_layer_concurrent_forward_is_documented_unsafe(self):
        """A single MoELayer caches forward state on ``self``; concurrent use is unsafe.

        This test documents the limitation rather than asserting thread safety:
        sequential use is correct, and the framework does not claim concurrent
        use of one layer instance is safe.
        """
        rng = np.random.default_rng(0)
        x = rng.normal(size=(16, 4))
        layer = MoELayer(4, 3, num_experts=3, hidden_dims=(8,), top_k=2, seed=0)
        reference = layer(x, training=False)
        # Sequential reuse is deterministic.
        assert np.allclose(layer(x, training=False), reference)

    def test_thread_backend_preserves_order(self):
        with ThreadBackend(4) as backend:
            out = backend.execute(_identity, list(range(20)))
        assert out == list(range(20))


# ==================================================== process pool robustness
class TestProcessPoolRobustness:
    def test_worker_exception_propagates(self):
        with MultiprocessingBackend(1) as backend:
            with pytest.raises(RuntimeError, match="worker boom"):
                backend.execute(_raise_in_worker, [1])

    def test_pool_shutdown_is_idempotent(self):
        backend = MultiprocessingBackend(1)
        backend.close()
        backend.close()  # must not raise
        with pytest.raises(RuntimeError):
            backend.execute(_identity, [1])

    def test_data_parallel_worker_error_propagates(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(8, 4))
        y = rng.integers(0, 3, size=8)
        model = nf.MLP(4, 3, hidden_dims=(8,), loss="cross_entropy", optimizer="adam", seed=0)

        class Boom(nf.MLP):
            def forward(self, x, training=None):
                raise RuntimeError("forward boom")

        boom = Boom(4, 3, hidden_dims=(8,), loss="cross_entropy", optimizer="adam", seed=0)
        with DataParallelRunner(boom, num_workers=2, backend="thread") as runner:
            with pytest.raises(RuntimeError, match="forward boom"):
                runner.compute_gradients(X, y)


# ==================================================== numerical edge cases
class TestNumericalEdgeCases:
    def test_nan_input_propagates_without_crashing(self):
        rng = np.random.default_rng(0)
        model = nf.MLP(4, 3, hidden_dims=(8,), loss="mse", seed=0)
        X = rng.normal(size=(4, 4))
        X[0, 0] = np.nan
        out = model.predict(X)
        assert np.isnan(out).any()

    def test_extreme_logits_cross_entropy_is_finite(self):
        z = np.array([[1e6, -1e6, 0.0]])
        loss, grad = nf.CrossEntropy()(z, np.array([0]))
        assert np.isfinite(loss)
        assert np.all(np.isfinite(grad))

    def test_softmax_extreme_values_are_stable(self):
        out = nf.softmax(np.array([[1000.0, 1001.0, 999.0]]))
        assert np.all(np.isfinite(out))
        assert out.sum() == pytest.approx(1.0)

    def test_empty_batch_predict_returns_empty(self):
        model = nf.MLP(4, 3, hidden_dims=(8,), loss="mse", seed=0)
        out = model.predict(np.zeros((0, 4)))
        assert out.shape == (0, 3)

    def test_inference_parallel_matches_sequential_with_extreme_values(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(16, 4)) * 1e3
        model = nf.MLP(4, 3, hidden_dims=(8,), loss="mse", seed=0)
        with InferenceParallel(model, num_workers=2, backend="thread") as par:
            assert np.allclose(model.predict(X), par.predict(X))

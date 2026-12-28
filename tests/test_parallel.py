"""Tests for the parallel execution backends and parallel helpers."""

from __future__ import annotations

import copy
import os
import threading

import numpy as np
import pytest

from numpyforge import MLP, Autoencoder
from numpyforge.parallel import (
    Backend,
    DataParallelRunner,
    InferenceParallel,
    MultiprocessingBackend,
    SequentialBackend,
    ThreadBackend,
    default_num_workers,
    make_backend,
    shard_indices,
)
from numpyforge.training import Trainer

from conftest import max_array_diff


def _square_item(x):
    """Module-level callable so it can be shipped to spawned workers."""
    return int(x) * int(x)


def _slow_identity(x):
    # Enough work to exercise interleaving without slowing the suite.
    total = 0
    for i in range(2000):
        total += (x * i) % 7
    return x, total, threading.current_thread().name


def _model_params(model):
    return {name: p.data.copy() for name, p in model.named_parameters()}


def _model_grads(model):
    return {name: p.grad.copy() for name, p in model.named_parameters()}


def make_regression_model(seed=3, l2=0.01, l1=0.0, loss="mse"):
    return MLP(
        5,
        2,
        hidden_dims=(6, 4),
        activation="tanh",
        loss=loss,
        optimizer="sgd",
        lr=0.05,
        l2=l2,
        l1=l1,
        seed=seed,
    )


def make_data(n=13, dim=5, out=2, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, dim))
    y = X @ rng.normal(size=(dim, out)) + 0.05 * rng.normal(size=(n, out))
    return X, y


# -------------------------------------------------------------------- sharding
class TestSharding:
    def test_shard_indices_sizes_and_coverage(self):
        splits = shard_indices(10, 3)
        assert [s.tolist() for s in splits] == [[0, 1, 2, 3], [4, 5, 6], [7, 8, 9]]
        assert all(s.dtype == np.intp for s in splits)
        # fewer samples than shards -> one sample per shard, no empties
        splits = shard_indices(2, 5)
        assert [s.tolist() for s in splits] == [[0], [1]]
        # more shards requested than samples is capped
        assert len(shard_indices(3, 10)) == 3
        assert shard_indices(5, 1)[0].tolist() == [0, 1, 2, 3, 4]
        # contiguous and complete for many combinations
        for n in range(1, 15):
            for k in range(1, 8):
                out = shard_indices(n, k)
                assert 1 <= len(out) <= min(n, k)
                assert sorted(np.concatenate(out).tolist()) == list(range(n))
                sizes = [len(s) for s in out]
                assert max(sizes) - min(sizes) <= 1

    def test_shard_indices_validation(self):
        with pytest.raises(ValueError):
            shard_indices(0, 2)
        with pytest.raises(ValueError):
            shard_indices(-3, 2)
        # non-positive shard counts are clamped to one shard
        assert shard_indices(4, 0)[0].tolist() == [0, 1, 2, 3]

    def test_default_num_workers(self):
        assert default_num_workers(None) == max(1, os.cpu_count() or 1)
        assert default_num_workers(3) == 3
        assert default_num_workers(np.int64(2)) == 2
        with pytest.raises(ValueError):
            default_num_workers(0)
        with pytest.raises(ValueError):
            default_num_workers(-1)
        with pytest.raises(TypeError):
            default_num_workers(1.5)
        with pytest.raises(TypeError):
            default_num_workers(True)


# --------------------------------------------------------------------- backends
class TestBackends:
    def test_base_backend_interface(self):
        backend = Backend(2)
        assert backend.num_workers == 2
        with pytest.raises(NotImplementedError):
            backend.execute(lambda x: x, [1])
        backend.close()  # no-op
        with backend as entered:
            assert entered is backend
        assert "num_workers=2" in repr(backend)

    def test_sequential_backend(self):
        backend = SequentialBackend(3)
        assert backend.num_workers == 3  # stored but unused; runs inline
        assert backend.execute(_square_item, [3, 1, 2]) == [9, 1, 4]
        assert backend.execute(_square_item, []) == []
        with backend:
            pass
        assert repr(SequentialBackend(1)) == "SequentialBackend(num_workers=1)"

    def test_thread_backend_preserves_order_and_uses_pool(self):
        backend = ThreadBackend(3)
        try:
            assert backend.num_workers == 3
            assert backend.execute(_square_item, [5, 2, 9, 0]) == [25, 4, 81, 0]
            results = backend.execute(_slow_identity, list(range(8)))
            assert [r[0] for r in results] == list(range(8))
            # tasks run on pool threads, not the caller thread
            assert all(r[2] != threading.current_thread().name for r in results)
            assert backend.execute(_square_item, []) == []
        finally:
            backend.close()

    def test_process_backend_preserves_order_and_lifecycle(self):
        backend = MultiprocessingBackend(2)
        try:
            assert backend.num_workers == 2
            assert backend.execute(_square_item, [4, 1, 7, 2]) == [16, 1, 49, 4]
            assert backend.execute(_square_item, []) == []
        finally:
            backend.close()  # idempotent
            backend.close()

    def test_make_backend_aliases_and_validation(self):
        seq = make_backend("serial")
        assert isinstance(seq, SequentialBackend) and seq.num_workers == 1
        assert isinstance(make_backend("single"), SequentialBackend)
        thread = make_backend("threads", num_workers=2)
        assert isinstance(thread, ThreadBackend) and thread.num_workers == 2
        thread.close()
        assert isinstance(make_backend("Threading", num_workers=1), ThreadBackend)
        make_backend("threading", num_workers=1).close()
        assert isinstance(make_backend("single", num_workers=5), SequentialBackend)

        process = make_backend("mp", num_workers=1)
        assert isinstance(process, MultiprocessingBackend)
        assert process.execute(_square_item, [3]) == [9]
        process.close()
        p2 = make_backend("Processes", num_workers=1)
        assert isinstance(p2, MultiprocessingBackend)
        p2.close()
        p3 = make_backend("multiprocessing", num_workers=1)
        assert isinstance(p3, MultiprocessingBackend)
        p3.close()

        sentinel = SequentialBackend(1)
        assert make_backend(sentinel) is sentinel

        with pytest.raises(ValueError):
            make_backend("gpu")
        with pytest.raises(TypeError):
            make_backend(3)
        with pytest.raises(ValueError):
            make_backend("thread", num_workers=0)
        with pytest.raises(TypeError):
            make_backend("thread", num_workers=1.5)


# --------------------------------------------------------------- data parallel
class TestDataParallelRunner:
    def test_constructor_validation(self):
        model = make_regression_model()
        with pytest.raises(TypeError):
            DataParallelRunner(None)
        with pytest.raises(ValueError):
            DataParallelRunner(model, backend="gpu")
        with pytest.raises(TypeError):
            DataParallelRunner(model, backend=3)
        with pytest.raises(ValueError):
            DataParallelRunner(model, num_workers=0)
        with pytest.raises(TypeError):
            DataParallelRunner(model, num_workers=1.5)
        # Default backend is threads; aliases are accepted.
        runner = DataParallelRunner(model, num_workers=2, backend="Threading")
        try:
            assert runner.backend_name == "thread" and runner.num_workers == 2
        finally:
            runner.close()
        runner = DataParallelRunner(model, backend="serial")
        assert runner.backend_name == "sequential" and runner.num_workers == 1
        runner.close()

    def test_uncompiled_model_rejected(self):
        class Raw(MLP):
            pass

        model = Raw(5, 2, hidden_dims=(4,))
        model.compile(optimizer="sgd", loss="mse")
        # A model without loss/optimizer must fail early.
        bare = copy.deepcopy(model)
        bare.loss_fn = None
        runner = DataParallelRunner(bare, backend="sequential")
        try:
            with pytest.raises(RuntimeError):
                runner.compute_gradients(*make_data())
        finally:
            runner.close()

    @pytest.mark.parametrize("backend", ["sequential", "thread", "process"])
    @pytest.mark.parametrize("loss", ["mse", "cross_entropy"])
    def test_compute_gradients_matches_single_process(self, backend, loss):
        X, yreg = make_data(n=17)
        y = yreg if loss == "mse" else np.argmax(yreg, axis=1) % 2
        base = make_regression_model(l2=0.02, l1=0.005, loss=loss)
        base.zero_grad()
        out = base.forward(X, training=True)
        data_loss, grad = base.compute_loss(out, y)
        base.backward(grad)
        ref_loss = float(data_loss) + float(base.regularization_loss(add_grads=True))
        ref_grads = _model_grads(base)

        model = copy.deepcopy(base)
        model.zero_grad()
        with DataParallelRunner(model, num_workers=3, backend=backend) as runner:
            stats = runner.compute_gradients(X, y)
        assert stats["loss"] == pytest.approx(ref_loss, rel=1e-12, abs=1e-12)
        assert stats["reg_loss"] == pytest.approx(ref_loss - float(data_loss), abs=1e-12)
        assert stats["aux_loss"] == 0.0
        got_grads = _model_grads(model)
        assert max_array_diff(ref_grads, got_grads) < 1e-11

    def test_gradients_accumulate_with_existing_and_scale(self):
        X, y = make_data(n=9)
        base = make_regression_model(l2=0.0)
        base.zero_grad()
        # Reference: compute gradients for a two-shard batch.
        with DataParallelRunner(base, num_workers=2, backend="sequential") as runner:
            runner.compute_gradients(X[:4], y[:4])
        g1 = _model_grads(base)
        base.zero_grad()
        with DataParallelRunner(base, num_workers=2, backend="sequential") as runner:
            runner.compute_gradients(X[4:], y[4:])
        g2 = _model_grads(base)
        expected = {k: 0.5 * g1[k] + 0.25 * g2[k] for k in g1}

        model = copy.deepcopy(base)
        model.zero_grad()
        with DataParallelRunner(model, num_workers=2, backend="thread") as runner:
            # Pre-existing gradient must be preserved by accumulate_gradients.
            for name, p in model.named_parameters():
                p.grad.fill(1.25)
            stats = runner.accumulate_gradients(X[:4], y[:4], scale=0.5)
            assert stats["data_loss"] > 0.0
            runner.accumulate_gradients(X[4:], y[4:], scale=0.25)
        got = _model_grads(model)
        for k in expected:
            assert np.allclose(got[k], expected[k] + 1.25, atol=1e-12), k
        # compute_gradients zeroes previous gradients first
        with DataParallelRunner(model, num_workers=2, backend="thread") as runner:
            runner.compute_gradients(X[:4], y[:4])
        got = _model_grads(model)
        for k in expected:
            assert np.allclose(got[k], 0.5 * g1[k] * 2, atol=1e-12), k

    def test_train_step_matches_sequential_backends(self):
        X, y = make_data(n=12)
        results = {}
        for backend in ("sequential", "thread", "process"):
            model = make_regression_model(l2=0.01, l1=0.002)
            with DataParallelRunner(model, num_workers=3, backend=backend) as runner:
                loss = runner.train_step(X, y, clip_norm=5.0)
            results[backend] = (loss, _model_params(model))
        ref_loss, ref_params = results["sequential"]
        for backend in ("thread", "process"):
            loss, params = results[backend]
            assert loss == pytest.approx(ref_loss, rel=1e-12, abs=1e-12)
            assert max_array_diff(ref_params, params) < 1e-11

    def test_fit_matches_sequential_backends(self):
        X, y = make_data(n=20)
        Xv, yv = make_data(n=6, seed=9)
        fits = {}
        for backend in ("sequential", "thread", "process"):
            model = make_regression_model(l2=0.01, l1=0.001)
            model.zero_grad()
            with DataParallelRunner(model, num_workers=3, backend=backend) as runner:
                history = runner.fit(
                    X,
                    y,
                    epochs=4,
                    batch_size=7,
                    shuffle=False,
                    validation_data=(Xv, yv),
                    verbose=0,
                )
            fits[backend] = (list(history), _model_params(model), dict(history.history))
        ref_hist, ref_params, ref_dict = fits["sequential"]
        assert len(ref_hist) == 4 and "val_loss" in ref_dict
        for backend in ("thread", "process"):
            hist, params, hist_dict = fits[backend]
            assert hist == pytest.approx(ref_hist, rel=1e-11, abs=1e-12)
            assert hist_dict["val_loss"] == pytest.approx(ref_dict["val_loss"], rel=1e-11, abs=1e-12)
            assert max_array_diff(ref_params, params) < 1e-10

    @pytest.mark.parametrize("backend", ["sequential", "thread", "process"])
    def test_model_fit_with_parallel_and_accumulation(self, backend):
        X, y = make_data(n=18)
        plain = make_regression_model(l2=0.01)
        hist_plain = plain.fit(X, y, epochs=3, batch_size=5, shuffle=False, verbose=0)
        accum = make_regression_model(l2=0.01)

        model = make_regression_model(l2=0.01)
        with DataParallelRunner(model, num_workers=3, backend=backend) as runner:
            hist_par = model.fit(
                X,
                y,
                epochs=3,
                batch_size=10,
                shuffle=False,
                gradient_accumulation_steps=2,
                verbose=0,
                parallel=runner,
            )
        hist_accum = accum.fit(
            X, y, epochs=3, batch_size=10, shuffle=False, gradient_accumulation_steps=2, verbose=0
        )
        assert list(hist_par) == pytest.approx(list(hist_accum), rel=1e-11, abs=1e-12)
        assert max_array_diff(_model_params(model), _model_params(accum)) < 1e-10
        assert len(hist_plain) == 3

    def test_self_supervised_y_optional(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(9, 4))
        model = Autoencoder(4, encoder_dims=(5,), latent_dim=2, activation="tanh", seed=1)
        with DataParallelRunner(model, num_workers=2, backend="thread") as runner:
            implicit = runner.compute_gradients(X)
            grads_implicit = _model_grads(model)
            model.zero_grad()
            explicit = runner.compute_gradients(X, X)
        assert implicit["loss"] == pytest.approx(explicit["loss"], abs=1e-12)
        assert max_array_diff(grads_implicit, _model_grads(model)) < 1e-12

    def test_batch_and_state_validation(self):
        X, y = make_data(n=6)
        model = make_regression_model()
        runner = DataParallelRunner(model, num_workers=2, backend="thread")
        try:
            with pytest.raises(ValueError, match="same number of samples"):
                runner.compute_gradients(X, y[:-1])
            with pytest.raises(ValueError, match="y is required"):
                runner.compute_gradients(X)
            with pytest.raises(ValueError, match="empty batch"):
                runner.compute_gradients(np.zeros((0, 5)), np.zeros((0, 2)))
            with pytest.raises(ValueError):
                runner.compute_gradients(np.array(1.0), np.array(1.0))
        finally:
            runner.close()

    def test_closed_runner_context_and_fit_via_trainer(self):
        X, y = make_data(n=10)
        model = make_regression_model(l2=0.0)
        with DataParallelRunner(model, num_workers=2, backend="thread") as runner:
            assert runner.model is model
        # Based on threads, the runner's pool is shut down after exit.
        with pytest.raises(RuntimeError):
            runner.compute_gradients(X, y)

        # Trainer validates the parallel object it receives.
        with pytest.raises(TypeError, match="accumulate_gradients"):
            Trainer(model, epochs=1, parallel=object())
        other = make_regression_model()
        runner = DataParallelRunner(other, num_workers=1, backend="thread")
        try:
            with pytest.raises(ValueError, match="same model"):
                Trainer(model, epochs=1, parallel=runner)
        finally:
            runner.close()

        # A DataParallelRunner can be passed to Trainer directly.
        trainer = Trainer(model, epochs=2, batch_size=5, shuffle=False, verbose=0)
        runner = DataParallelRunner(model, num_workers=2, backend="thread")
        with runner:
            trainer.parallel = runner
            hist = trainer.train(X, y)
        assert len(hist) == 2

    def test_unpicklable_model_reports_clear_error(self):
        class Unpicklable(MLP):
            def __reduce__(self):
                raise TypeError("cannot pickle this model")

        model = Unpicklable(5, 2, hidden_dims=(4,), loss="mse", optimizer="sgd", lr=0.1)
        with pytest.raises(RuntimeError, match="picklable"):
            DataParallelRunner(model, num_workers=1, backend="process")
        # Sequential mode never copies the model.
        with DataParallelRunner(model, num_workers=1, backend="sequential") as runner:
            stats = runner.compute_gradients(*make_data(n=4))
            assert stats["loss"] > 0.0
        # Thread mode deep-copies replicas, so non-deepcopyable models fail too.
        with pytest.raises(TypeError):
            DataParallelRunner(model, num_workers=1, backend="thread")


# ---------------------------------------------------------- parallel inference
class TestInferenceParallel:
    def _setup(self):
        X, y = make_data(n=11, dim=5, out=3, seed=4)
        model = MLP(
            5,
            3,
            hidden_dims=(6, 4),
            activation="tanh",
            loss="cross_entropy",
            optimizer="adam",
            lr=0.02,
            seed=5,
        )
        return model, X, np.argmax(y, axis=1)

    def test_constructor_validation(self):
        model, X, _ = self._setup()
        with pytest.raises(TypeError):
            InferenceParallel(None)
        with pytest.raises(TypeError):
            InferenceParallel(model, backend=3)
        with pytest.raises(ValueError):
            InferenceParallel(model, backend="gpu")
        with pytest.raises(ValueError):
            InferenceParallel(model, num_workers=0)
        with pytest.raises(TypeError):
            InferenceParallel(model, num_workers=1.5)
        with InferenceParallel(model, backend="serial") as ip:
            assert ip.backend_name == "sequential" and ip.num_workers == 1
            assert ip.model is model
            assert np.allclose(ip.predict(X), model.predict(X))
            with pytest.raises(ValueError):
                ip.predict(X, batch_size=0)
            with pytest.raises(TypeError):
                ip.predict(X, batch_size=1.5)

    @pytest.mark.parametrize("backend", ["sequential", "thread", "process"])
    @pytest.mark.parametrize("batch_size", [None, 3])
    def test_predictions_match_and_order_preserved(self, backend, batch_size):
        model, X, _ = self._setup()
        # Training must not be disturbed: predict temporarily switches to eval.
        model.train()
        reference = model.predict(X, batch_size=batch_size)
        with InferenceParallel(model, num_workers=4, backend=backend) as ip:
            first = ip.predict(X, batch_size=batch_size)
            second = ip(X, batch_size=batch_size)  # __call__ alias
        assert first.shape == reference.shape
        assert np.allclose(first, reference, atol=1e-13)
        assert np.array_equal(first, second)
        assert all(m.training for m in model.modules())  # mode restored

    @pytest.mark.parametrize("backend", ["thread", "process"])
    def test_workers_see_updated_weights(self, backend):
        model, X, y = self._setup()
        with InferenceParallel(model, num_workers=3, backend=backend) as ip:
            before = ip.predict(X)
            # Update the master weights and verify the next call reflects them.
            model.fit(X, y, epochs=3, batch_size=4, shuffle=False, verbose=0)
            after_parallel = ip.predict(X)
            after_direct = model.predict(X)
        assert not np.allclose(before, after_direct)
        assert np.allclose(after_parallel, after_direct, atol=1e-13)

    def test_validation_errors(self):
        model, X, _ = self._setup()
        with InferenceParallel(model, num_workers=2, backend="thread") as ip:
            with pytest.raises(ValueError):
                ip.predict(np.array(1.0))
            with pytest.raises(ValueError, match="empty"):
                ip.predict(np.zeros((0, 5)))
            assert ip.predict(X[:1]).shape[0] == 1
        # closed backend rejects new work
        with pytest.raises(RuntimeError):
            ip.predict(X)

    def test_inference_parallel_on_pretrained_legacy_iris_model(self):
        import os

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(root, "legacy", "iris_model.npz")
        if not os.path.exists(path):
            pytest.skip("legacy/iris_model.npz not present")
        from numpyforge import CrossEntropy, Dense, Dropout, ReLU, NeuralNetwork

        model = NeuralNetwork(
            [
                Dense(4, 32, seed=0),
                ReLU(),
                Dense(32, 64, seed=1),
                ReLU(),
                Dropout(0.1),
                Dense(64, 32, seed=2),
                ReLU(),
                Dense(32, 3, init="xavier", seed=3),
            ],
            loss=CrossEntropy(),
            optimizer="adam",
        )
        model.load(path)
        rng = np.random.default_rng(0)
        X = rng.normal(size=(15, 4))
        reference = model.predict(X)
        with InferenceParallel(model, num_workers=3, backend="thread") as ip:
            assert np.allclose(ip.predict(X, batch_size=4), reference, atol=1e-13)

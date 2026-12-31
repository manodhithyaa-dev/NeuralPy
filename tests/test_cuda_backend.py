"""Tests for the CUDA backend: op-level parity, the device-resident executor
and genuine end-to-end GPU training."""

from __future__ import annotations

import numpy as np
import pytest

from neuralpy import (
    Adam,
    AdamW,
    BinaryCrossEntropy,
    CrossEntropy,
    Dense,
    GELU,
    Huber,
    LeakyReLU,
    MAE,
    MSE,
    ReLU,
    RMSProp,
    SGD,
    Sequential,
    Sigmoid,
    Softmax,
    Tanh,
)
from neuralpy.backends import (
    CudaBackend,
    CudaSequentialExecutor,
    NumPyBackend,
    UnsupportedOperationError,
    cuda_available,
    cuda_status,
    get_backend,
)

_CUDA = cuda_available()
pytestmark = pytest.mark.skipif(not _CUDA, reason="CUDA extension not built")


def _close(a, b, rtol=1e-3, atol=1e-4):
    if isinstance(a, np.ndarray):
        assert a.shape == b.shape
        assert np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _close(x, y, rtol=rtol, atol=atol)
    else:
        assert np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True)


@pytest.fixture(scope="module")
def backends():
    return CudaBackend(), NumPyBackend()


class TestCudaCapabilities:
    def test_info(self):
        info = cuda_status()["info"]
        assert info["device_count"] >= 1
        assert "float32" in info["dtypes"]

    def test_capabilities(self):
        caps = CudaBackend().capabilities()
        assert caps["kind"] == "cuda"
        assert caps["accelerated"] is True
        assert caps["total_memory"] > 0

    def test_strict_cuda_returns_backend(self):
        assert isinstance(get_backend("cuda", strict=True), CudaBackend)


class TestCudaOpParity:
    @pytest.mark.parametrize("shape", [(1, 1, 1), (4, 3, 2), (17, 8, 5), (64, 32, 16)])
    def test_dense_forward_backward(self, backends, shape):
        cu, ref = backends
        rng = np.random.default_rng(6)
        m, k, n = shape
        x = rng.normal(size=(m, k)).astype(np.float32)
        w = rng.normal(size=(k, n)).astype(np.float32)
        b = rng.normal(size=(n,)).astype(np.float32)
        g = rng.normal(size=(m, n)).astype(np.float32)
        _close(ref.dense_forward(x, w, b), cu.dense_forward(x, w, b))
        _close(ref.dense_forward(x, w, None), cu.dense_forward(x, w, None))
        for overwrite in (False, True):
            wg_ref = rng.normal(size=(k, n)).astype(np.float32)
            wg_cu = wg_ref.copy()
            bg_ref = rng.normal(size=(n,)).astype(np.float32)
            bg_cu = bg_ref.copy()
            dx_ref = ref.dense_backward(g, x, w, wg_ref, bg_ref, overwrite)
            dx_cu = cu.dense_backward(g, x, w, wg_cu, bg_cu, overwrite)
            _close(dx_ref, dx_cu)
            _close(wg_ref, wg_cu)
            _close(bg_ref, bg_cu)

    @pytest.mark.parametrize(
        "x",
        [
            np.random.default_rng(7).normal(size=(3, 4)).astype(np.float32),
            np.random.default_rng(8).normal(size=(17, 31)).astype(np.float32),
            np.array([-100.0, -0.0, 0.0, 1e-8, 100.0], dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
        ],
    )
    def test_activation_parity(self, backends, x):
        cu, ref = backends
        rng = np.random.default_rng(9)
        g = rng.normal(size=x.shape).astype(np.float32)
        for name, extra in (("relu", ()), ("leaky_relu", (0.1,)), ("sigmoid", ()), ("tanh", ()), ("gelu", ())):
            f = getattr(cu, name + "_forward")
            rf = getattr(ref, name + "_forward")
            out = f(x, *extra)
            rout = rf(x, *extra)
            _close(out, rout)
            if name == "relu":
                _close(cu.relu_backward(g, out[1]), ref.relu_backward(g, rout[1]))
            elif name == "leaky_relu":
                _close(cu.leaky_relu_backward(g, out[1]), ref.leaky_relu_backward(g, rout[1]))
            elif name == "gelu":
                _close(cu.gelu_backward(g, x, out[1]), ref.gelu_backward(g, x, rout[1]))
            else:
                _close(
                    getattr(cu, name + "_backward")(g, out),
                    getattr(ref, name + "_backward")(g, rout),
                )

    def test_softmax_parity(self, backends):
        cu, ref = backends
        rng = np.random.default_rng(10)
        for x in (
            rng.normal(size=(3, 4)).astype(np.float32),
            rng.normal(size=(2, 3, 5)).astype(np.float32),
            np.array([[-np.inf, -np.inf], [1.0, 2.0], [np.nan, 1.0], [np.inf, 1.0]], dtype=np.float32),
        ):
            a = ref.softmax_forward(x)
            b = cu.softmax_forward(x)
            _close(a, b)
            g = rng.normal(size=x.shape).astype(np.float32)
            _close(ref.softmax_backward(g, a), cu.softmax_backward(g, b))

    def test_loss_parity(self, backends):
        cu, ref = backends
        rng = np.random.default_rng(11)
        pred = rng.normal(size=(6, 3)).astype(np.float32)
        target = rng.normal(size=(6, 3)).astype(np.float32)
        _close(cu.mse_loss(pred, target), ref.mse_loss(pred, target))
        _close(cu.mae_loss(pred, target), ref.mae_loss(pred, target))
        _close(cu.huber_loss(pred, target, 0.5), ref.huber_loss(pred, target, 0.5))
        probs = rng.random((6, 3)).astype(np.float32)
        _close(cu.binary_cross_entropy_loss(pred, probs), ref.binary_cross_entropy_loss(pred, probs))

        logits = rng.normal(size=(8, 5)).astype(np.float32)
        labels = rng.integers(0, 5, size=8).astype(np.int64)
        _close(cu.cross_entropy_loss(logits, labels), ref.cross_entropy_loss(logits, labels))
        weights = rng.random(5).astype(np.float32) + 0.5
        _close(
            cu.cross_entropy_loss(logits, labels, 0.1, weights),
            ref.cross_entropy_loss(logits, labels, 0.1, weights),
        )

    def test_optimizer_parity(self):
        rng = np.random.default_rng(13)
        for opt_cls, kwargs in (
            (SGD, {"lr": 0.1, "momentum": 0.9}),
            (Adam, {"lr": 1e-3}),
            (AdamW, {"lr": 1e-3, "weight_decay": 0.01}),
            (RMSProp, {"lr": 1e-2, "momentum": 0.9}),
        ):
            from neuralpy.core.model import Sequential as Seq

            def make(device):
                model = Seq([Dense(5, 4, seed=1)], loss="mse", optimizer=opt_cls(**kwargs), device=device)
                model.astype(np.float32)
                return model

            ref_model = make("numpy")
            cu_model = make("cuda")
            # Share the same initial weights.
            for (n1, p1), (n2, p2) in zip(ref_model.named_parameters(), cu_model.named_parameters()):
                p2.data[...] = p1.data
            x = rng.normal(size=(16, 5)).astype(np.float32)
            y = rng.normal(size=(16, 4)).astype(np.float32)
            for _ in range(5):
                ref_model.train_step(x, y)
                cu_model.train_step(x, y)
            for (n1, p1), (n2, p2) in zip(ref_model.named_parameters(), cu_model.named_parameters()):
                _close(p1.data, p2.data, rtol=1e-2, atol=1e-3)


class TestCudaDtypeHandling:
    def test_float64_rejected(self):
        cu = CudaBackend()
        x = np.zeros((2, 2), dtype=np.float64)
        with pytest.raises(UnsupportedOperationError):
            cu.dense_forward(x, x)

    def test_non_contiguous_rejected(self):
        cu = CudaBackend()
        x = np.asfortranarray(np.zeros((4, 4), dtype=np.float32))
        with pytest.raises(UnsupportedOperationError):
            cu.dense_forward(x, x)


class TestCudaExecutor:
    def _model(self, device):
        model = Sequential(
            [Dense(6, 8, seed=1), ReLU(), Dense(8, 4, seed=2), Tanh(), Dense(4, 2, seed=3)],
            loss="mse",
            optimizer=Adam(lr=0.05),
            device=device,
        )
        model.astype(np.float32)
        return model

    def test_forward_backward_parity(self):
        x = np.random.default_rng(0).normal(size=(16, 6)).astype(np.float32)
        y = np.random.default_rng(1).normal(size=(16, 2)).astype(np.float32)
        ref = self._model("numpy")
        ref.zero_grad()
        out = ref.forward(x)
        _, g = ref.compute_loss(out, y)
        ref.backward(g)
        ref_grads = {n: p.grad.copy() for n, p in ref.named_parameters()}

        cu = self._model("cuda")
        cu.zero_grad()
        out2 = cu.forward(x)
        _, g2 = cu.compute_loss(out2, y)
        cu.backward(g2)
        _close(out, out2, rtol=1e-3, atol=1e-4)
        for n, p in cu.named_parameters():
            _close(p.grad, ref_grads[n], rtol=1e-2, atol=1e-3)

    def test_executor_is_used(self):
        cu = self._model("cuda")
        executor = cu.execution_backend.model_executor(cu)
        assert isinstance(executor, CudaSequentialExecutor)

    def test_training_converges(self):
        x = np.random.default_rng(2).normal(size=(64, 6)).astype(np.float32)
        y = np.random.default_rng(3).normal(size=(64, 2)).astype(np.float32)
        model = self._model("cuda")
        history = model.fit(x, y, epochs=20, batch_size=16, verbose=0, shuffle=False, seed=0)
        assert history[-1] < history[0]

    def test_batch_size_change(self):
        model = self._model("cuda")
        x1 = np.random.default_rng(4).normal(size=(8, 6)).astype(np.float32)
        x2 = np.random.default_rng(5).normal(size=(32, 6)).astype(np.float32)
        assert model.predict(x1).shape == (8, 2)
        assert model.predict(x2).shape == (32, 2)

    def test_unsupported_layer_falls_back(self):
        # Dropout is not supported by the executor; the model must still work.
        from neuralpy import Dropout

        model = Sequential(
            [Dense(4, 4, seed=1), Dropout(0.0), Dense(4, 2, seed=2)],
            loss="mse",
            optimizer=SGD(lr=0.01),
            device="cuda",
        )
        model.astype(np.float32)
        assert model.execution_backend.model_executor(model) is None
        out = model.predict(np.random.default_rng(0).normal(size=(5, 4)).astype(np.float32))
        assert out.shape == (5, 2)

    def test_concurrent_predict_is_thread_safe(self):
        from concurrent.futures import ThreadPoolExecutor

        model = self._model("cuda")
        x = np.random.default_rng(9).normal(size=(16, 6)).astype(np.float32)
        expected = model.predict(x)
        with ThreadPoolExecutor(max_workers=4) as pool:
            outs = list(pool.map(lambda _: model.predict(x), range(16)))
        assert all(np.array_equal(o, expected) for o in outs)

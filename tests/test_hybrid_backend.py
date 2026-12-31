"""Tests for hybrid CPU/GPU execution and automatic backend selection."""

from __future__ import annotations

import numpy as np
import pytest

from neuralpy import Adam, Dense, ReLU, Sequential, Tanh
from neuralpy.backends import (
    AutoBackend,
    CudaBackend,
    HybridBackend,
    HybridSequentialExecutor,
    NativeCPUBackend,
    NumPyBackend,
    cuda_available,
    estimate_layer_bytes,
    get_backend,
    plan_placement,
    select_backend,
)

_CUDA = cuda_available()


def _model(device, dtype=np.float32, layers=None):
    layers = layers or [Dense(6, 8, seed=1), ReLU(), Dense(8, 4, seed=2), Tanh(), Dense(4, 2, seed=3)]
    model = Sequential(layers, loss="mse", optimizer=Adam(lr=0.05), device=device)
    if dtype is not None:
        model.astype(dtype)
    return model


class TestPlacementPolicy:
    def test_no_budget_places_nothing(self):
        model = _model("numpy")
        placements, expl = plan_placement(model, gpu_budget_bytes=0, batch=8)
        assert placements == ["cpu"] * len(model.layers)
        assert expl["gpu_layers"] == 0

    def test_estimate_layer_bytes(self):
        model = _model("numpy")
        dense = model.layers[0]
        est = estimate_layer_bytes(dense, batch=8)
        assert est["params"] > 0
        assert est["total"] >= est["params"] + est["grads"]

    @pytest.mark.skipif(not _CUDA, reason="CUDA extension not built")
    def test_budget_limits_placement(self):
        big = [Dense(512, 512, seed=1), ReLU(), Dense(512, 256, seed=2)]
        model = _model("numpy", layers=big)
        placements, expl = plan_placement(model, gpu_budget_bytes=10**9, batch=32)
        assert expl["gpu_layers"] >= 1
        assert placements[0] == "gpu"
        # A tiny budget places nothing.
        placements2, _ = plan_placement(model, gpu_budget_bytes=1, batch=32)
        assert placements2 == ["cpu"] * len(model.layers)


@pytest.mark.skipif(not _CUDA, reason="CUDA extension not built")
class TestHybridExecution:
    def test_backend_available(self):
        assert isinstance(get_backend("hybrid"), HybridBackend)

    def test_forward_backward_parity(self):
        layers = [Dense(512, 512, seed=1), ReLU(), Dense(512, 256, seed=2), Tanh(), Dense(256, 64, seed=3)]
        x = np.random.default_rng(2).normal(size=(64, 512)).astype(np.float32)
        y = np.random.default_rng(3).normal(size=(64, 64)).astype(np.float32)
        ref = _model("numpy", layers=layers)
        ref.zero_grad()
        out = ref.forward(x)
        _, g = ref.compute_loss(out, y)
        ref.backward(g)
        ref_grads = {n: p.grad.copy() for n, p in ref.named_parameters()}

        hy = _model("hybrid", layers=layers)
        hy.zero_grad()
        out2 = hy.forward(x)
        _, g2 = hy.compute_loss(out2, y)
        hy.backward(g2)
        assert np.allclose(out, out2, rtol=1e-3, atol=1e-4)
        for n, p in hy.named_parameters():
            assert np.allclose(p.grad, ref_grads[n], rtol=1e-2, atol=1e-3)

    def test_genuine_gpu_placement(self):
        layers = [Dense(512, 512, seed=1), ReLU(), Dense(512, 256, seed=2)]
        model = _model("hybrid", layers=layers)
        executor = model.execution_backend.model_executor(model)
        assert isinstance(executor, HybridSequentialExecutor)
        x = np.random.default_rng(0).normal(size=(32, 512)).astype(np.float32)
        model.predict(x)
        placement = model.execution_backend.capabilities().get("placement")
        assert placement is not None
        assert placement["gpu_layers"] >= 1

    def test_training_converges(self):
        layers = [Dense(128, 64, seed=1), ReLU(), Dense(64, 16, seed=2)]
        x = np.random.default_rng(4).normal(size=(64, 128)).astype(np.float32)
        y = np.random.default_rng(5).normal(size=(64, 16)).astype(np.float32)
        model = _model("hybrid", layers=layers)
        history = model.fit(x, y, epochs=20, batch_size=16, verbose=0, shuffle=False, seed=0)
        assert history[-1] < history[0]


class TestAutoSelection:
    def test_auto_backend_type(self):
        assert isinstance(get_backend("auto"), AutoBackend)

    def test_small_model_prefers_cpu(self):
        model = _model("numpy", dtype=np.float32)
        backend, expl = select_backend(model, batch_size=8)
        assert expl["selected"] in ("cpu", "numpy")
        assert "small" in expl["reason"] or "CPU" in expl["reason"]

    def test_float64_model_stays_on_cpu(self):
        model = _model("numpy", dtype=np.float64)
        backend, expl = select_backend(model, batch_size=8)
        assert expl["selected"] in ("cpu", "numpy")
        assert expl["dtype"] == "float64"

    @pytest.mark.skipif(not _CUDA, reason="CUDA extension not built")
    def test_large_float32_model_selects_cuda(self):
        layers = [
            Dense(3072, 1024, seed=1), ReLU(),
            Dense(1024, 512, seed=2), ReLU(),
            Dense(512, 256, seed=3), ReLU(),
            Dense(256, 128, seed=4),
        ]
        model = _model("numpy", dtype=np.float32, layers=layers)
        backend, expl = select_backend(model, batch_size=128)
        assert expl["selected"] == "cuda"
        assert isinstance(backend, CudaBackend)

    @pytest.mark.skipif(not _CUDA, reason="CUDA extension not built")
    def test_auto_model_trains(self):
        layers = [Dense(256, 128, seed=1), ReLU(), Dense(128, 32, seed=2)]
        model = _model("auto", dtype=np.float32, layers=layers)
        x = np.random.default_rng(6).normal(size=(64, 256)).astype(np.float32)
        y = np.random.default_rng(7).normal(size=(64, 32)).astype(np.float32)
        history = model.fit(x, y, epochs=10, batch_size=32, verbose=0, shuffle=False, seed=0)
        assert history[-1] < history[0]
        assert model.execution_backend.capabilities()["kind"] == "auto"


@pytest.mark.skipif(not _CUDA, reason="CUDA extension not built")
class TestHybridThreadSafety:
    def test_concurrent_predict_is_thread_safe(self):
        from concurrent.futures import ThreadPoolExecutor

        layers = [Dense(128, 64, seed=1), ReLU(), Dense(64, 16, seed=2)]
        model = _model("hybrid", layers=layers)
        x = np.random.default_rng(11).normal(size=(16, 128)).astype(np.float32)
        expected = model.predict(x)
        with ThreadPoolExecutor(max_workers=4) as pool:
            outs = list(pool.map(lambda _: model.predict(x), range(16)))
        assert all(np.array_equal(o, expected) for o in outs)

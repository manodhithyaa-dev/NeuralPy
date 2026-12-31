"""Regression tests for MLP/Architecture device execution (NeuralPy 2.0.0rc2).

These cover two correctness-critical fixes:

* the CUDA device optimizer must never read uninitialised VRAM (it previously
  corrupted ``MLP`` weights because ``MLP.forward`` did not go through the
  device-resident executor), and
* ``MLP``-family architectures now use the same device-resident executor as
  :class:`~neuralpy.core.model.Sequential`, so CUDA/hybrid/auto execution is
  both correct and fast.
"""

from __future__ import annotations

import copy
import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from neuralpy import (
    Adam,
    AdamW,
    DeepMLP,
    Dense,
    Dropout,
    FullyConnectedClassifier,
    FullyConnectedRegressor,
    MLP,
    ReLU,
    ResidualMLP,
    RMSProp,
    SGD,
    Sequential,
    WideMLP,
)
from neuralpy.backends import cuda_available, native_available
from neuralpy.backends.cuda_backend import CudaSequentialExecutor

_CUDA = cuda_available()
_NATIVE = native_available()
_cuda_only = pytest.mark.skipif(not _CUDA, reason="CUDA extension not built")


def _close(a, b, rtol=1e-3, atol=1e-4):
    a = np.asarray(a)
    b = np.asarray(b)
    assert a.shape == b.shape
    assert np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True), float(
        np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))
    )


def _data(n=64, d=32, c=3, seed=0):
    X = np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32)
    y = np.random.default_rng(seed + 1).integers(0, c, size=n).astype(np.int64)
    return X, y


def _mlp(device=None, hidden=(64, 32), seed=0, optimizer="adam", **kw):
    return MLP(
        input_dim=32,
        output_dim=3,
        hidden_dims=hidden,
        activation="relu",
        loss="cross_entropy",
        optimizer=optimizer,
        lr=0.01,
        seed=seed,
        device=device,
        **kw,
    )


def _copy_weights(src, dst):
    for (_, p1), (_, p2) in zip(src.named_parameters(), dst.named_parameters()):
        p2.data[...] = p1.data


# ------------------------------------------------------------------ A3: device=
class TestDeviceConstructor:
    def test_default_is_numpy(self):
        m = _mlp()
        assert m.device == "numpy"
        assert m.parameters()[0].data.dtype == np.float64

    def test_cpu_device(self):
        m = _mlp("cpu")
        assert m.device == "cpu"

    def test_device_and_execution_config_conflict(self):
        from neuralpy.backends import ExecutionConfig

        with pytest.raises(TypeError):
            MLP(32, 3, hidden_dims=(8,), device="cpu", execution_config=ExecutionConfig(device="cpu"))

    @_cuda_only
    def test_cuda_device_casts_to_float32(self):
        m = _mlp("cuda")
        assert m.device == "cuda"
        assert all(p.data.dtype == np.float32 for p in m.parameters())

    @_cuda_only
    def test_execution_config_device(self):
        from neuralpy.backends import ExecutionConfig

        m = MLP(32, 3, hidden_dims=(8,), loss="cross_entropy", optimizer="adam",
                execution_config=ExecutionConfig(device="cuda"))
        assert m.device == "cuda"
        assert m.parameters()[0].data.dtype == np.float32


# ------------------------------------------------- A1: CUDA correctness / parity
@_cuda_only
class TestMlpCudaParity:
    def _pair(self, optimizer="adam", seed=0):
        ref = _mlp("numpy", optimizer=optimizer, seed=seed)
        cu = _mlp("cuda", optimizer=optimizer, seed=seed)
        _copy_weights(ref, cu)
        return ref, cu

    def test_forward_parity(self):
        ref, cu = self._pair()
        X, _ = _data()
        _close(ref.forward(X), cu.forward(X))

    def test_gradient_parity(self):
        ref, cu = self._pair()
        X, y = _data()
        for m in (ref, cu):
            m.zero_grad()
            out = m.forward(X)
            _, g = m.compute_loss(out, y)
            m.backward(g)
        for (n, p1), (_, p2) in zip(ref.named_parameters(), cu.named_parameters()):
            _close(p1.grad, p2.grad, rtol=1e-2, atol=1e-3)

    def test_optimizer_step_parity(self):
        ref, cu = self._pair()
        for (_, p1), (_, p2) in zip(ref.named_parameters(), cu.named_parameters()):
            g = np.random.default_rng(3).normal(size=p1.shape).astype(np.float32)
            p1.grad[...] = g
            p2.grad[...] = g
        ref.optimizer.step(ref)
        cu.optimizer.step(cu)
        for (n, p1), (_, p2) in zip(ref.named_parameters(), cu.named_parameters()):
            _close(p1.data, p2.data)

    def test_optimizer_never_reads_uninitialized_buffers(self):
        """The exact bug: executor built but forward not run before the step."""
        ref, cu = self._pair()
        executor = cu.execution_backend.model_executor(cu)
        assert isinstance(executor, CudaSequentialExecutor)
        assert executor._weights_current is False  # forward has not run yet
        for (_, p1), (_, p2) in zip(ref.named_parameters(), cu.named_parameters()):
            g = np.random.default_rng(4).normal(size=p1.shape).astype(np.float32)
            p1.grad[...] = g
            p2.grad[...] = g
        ref.optimizer.step(ref)
        cu.optimizer.step(cu)
        for (n, p1), (_, p2) in zip(ref.named_parameters(), cu.named_parameters()):
            assert np.isfinite(p2.data).all(), n
            _close(p1.data, p2.data)

    @pytest.mark.parametrize("optimizer", ["adam", "adamw", "sgd", "rmsprop"])
    def test_multi_step_parameter_parity(self, optimizer):
        ref, cu = self._pair(optimizer=optimizer)
        X, y = _data()
        for _ in range(8):
            ref.train_step(X, y)
            cu.train_step(X, y)
        for (n, p1), (_, p2) in zip(ref.named_parameters(), cu.named_parameters()):
            assert np.isfinite(p2.data).all(), n
            _close(p1.data, p2.data, rtol=1e-2, atol=1e-3)

    def test_adam_state_and_step_counter_parity(self):
        ref, cu = self._pair()
        X, y = _data()
        for _ in range(5):
            ref.train_step(X, y)
            cu.train_step(X, y)
        sd_ref = ref.optimizer.state_dict()
        sd_cu = cu.optimizer.state_dict()
        assert set(sd_ref["state"]) == set(sd_cu["state"])
        for name in sd_ref["state"]:
            for field in ("exp_avg", "exp_avg_sq"):
                _close(sd_ref["state"][name][field], sd_cu["state"][name][field], rtol=1e-2, atol=1e-4)
            assert sd_ref["state"][name]["step"] == sd_cu["state"][name]["step"]

    def test_loss_convergence(self):
        _, cu = self._pair()
        X, y = _data(n=128)
        history = cu.fit(X, y, epochs=20, batch_size=32, verbose=0, shuffle=False, seed=0)
        assert history[-1] < history[0]

    def test_mlp_uses_device_executor(self):
        m = _mlp("cuda")
        m.predict(_data()[0])
        assert isinstance(m.execution_backend.model_executor(m), CudaSequentialExecutor)
        assert m.__dict__.get("_executor_active") is True


# -------------------------------------------------------- A2: architecture classes
@_cuda_only
class TestArchitecturesOnCuda:
    @staticmethod
    def _factories():
        X, yc = _data()
        yr = np.random.default_rng(9).normal(size=(64, 1)).astype(np.float32)
        return [
            ("MLP", lambda: MLP(32, 3, hidden_dims=(64, 32), loss="cross_entropy", optimizer="adam", lr=0.01, seed=0), yc),
            ("DeepMLP", lambda: DeepMLP(32, 3, hidden_dims=(64, 32), loss="cross_entropy", optimizer="adam", lr=0.01, seed=0), yc),
            ("WideMLP", lambda: WideMLP(32, 3, hidden_dims=(64,), loss="cross_entropy", optimizer="adam", lr=0.01, seed=0), yc),
            ("FullyConnectedClassifier", lambda: FullyConnectedClassifier(32, 3, hidden_dims=(64, 32), lr=0.01, seed=0), yc),
            ("FullyConnectedRegressor", lambda: FullyConnectedRegressor(32, 1, hidden_dims=(64, 32), lr=0.01, seed=0), yr),
            ("ResidualMLP", lambda: ResidualMLP(32, 3, hidden_dim=32, num_blocks=2, loss="cross_entropy", optimizer="adam", lr=0.01, seed=0), yc),
        ]

    def test_trains_on_cuda(self):
        X, _ = _data()
        for name, factory, y in self._factories():
            model = factory()
            model.to("cuda")
            assert model.parameters()[0].data.dtype == np.float32, name
            history = model.fit(X, y, epochs=3, batch_size=16, verbose=0, shuffle=False, seed=0)
            assert np.isfinite(history[-1]), name
            assert history[-1] <= history[0] + 1e-6, name

    def test_parity_vs_numpy(self):
        X, _ = _data()
        for name, factory, y in self._factories():
            ref = factory()
            cu = factory()
            cu.to("cuda")
            _copy_weights(ref, cu)
            for _ in range(3):
                ref.train_step(X, y)
                cu.train_step(X, y)
            for (n, p1), (_, p2) in zip(ref.named_parameters(), cu.named_parameters()):
                assert np.isfinite(p2.data).all(), (name, n)
                _close(p1.data, p2.data, rtol=1e-2, atol=1e-3)


# -------------------------------------------------------- backends: cpu/cuda/hybrid/auto
class TestBackendBehaviour:
    def test_cpu_parity(self):
        ref = _mlp("numpy")
        cpu = _mlp("cpu")
        _copy_weights(ref, cpu)
        X, y = _data()
        for _ in range(4):
            ref.train_step(X, y)
            cpu.train_step(X, y)
        for (n, p1), (_, p2) in zip(ref.named_parameters(), cpu.named_parameters()):
            _close(p1.data, p2.data, rtol=1e-2, atol=1e-3)

    @_cuda_only
    @pytest.mark.parametrize("device", ["cuda", "hybrid"])
    def test_gpu_device_trains_and_converges(self, device):
        X, y = _data(n=128)
        model = _mlp(device)
        assert model.parameters()[0].data.dtype == np.float32
        history = model.fit(X, y, epochs=15, batch_size=32, verbose=0, shuffle=False, seed=0)
        assert history[-1] < history[0]

    @_cuda_only
    def test_auto_respects_dtype_and_trains(self):
        # ``auto`` keeps the model dtype, so a float64 model stays on the CPU.
        X, y = _data(n=128)
        model = _mlp("auto")
        history = model.fit(X, y, epochs=10, batch_size=32, verbose=0, shuffle=False, seed=0)
        assert history[-1] < history[0]
        assert model.execution_backend.capabilities()["kind"] == "auto"

    @_cuda_only
    def test_auto_selects_cuda_for_float32(self):
        X = np.random.default_rng(0).normal(size=(128, 3072)).astype(np.float32)
        y = np.random.default_rng(1).integers(0, 3, size=128).astype(np.int64)
        model = MLP(3072, 3, hidden_dims=(1024, 512), loss="cross_entropy",
                    optimizer="adam", lr=0.01, seed=0, device="auto")
        model.astype(np.float32)
        model.fit(X, y, epochs=1, batch_size=64, verbose=0, shuffle=False, seed=0)
        resolution = model.execution_backend.capabilities().get("model_resolution", {})
        assert resolution.get("selected") == "cuda"


# -------------------------------------------------------- executor lifecycle
class TestExecutorLifecycle:
    @_cuda_only
    def test_cache_invalidation_on_astype_and_load(self):
        m = _mlp("cuda")
        m.predict(_data()[0])
        ex1 = m.execution_backend.model_executor(m)
        assert ex1 is not None
        m.astype(np.float32)
        assert m.__dict__.get("_model_executor_cache") is None
        ex2 = m.execution_backend.model_executor(m)
        assert ex2 is not None and ex2 is not ex1
        m.load_state_dict(m.state_dict())
        assert m.__dict__.get("_model_executor_cache") is None

    @_cuda_only
    def test_device_switching(self):
        m = _mlp("numpy")
        X, _ = _data()
        out_np = m.predict(X)
        m.to("cuda")
        assert m.device == "cuda"
        _close(m.predict(X), out_np)
        m.to("cpu")
        assert m.device == "cpu"
        _close(m.predict(X), out_np)

    @_cuda_only
    def test_checkpoint_resume_parity(self):
        import os
        import tempfile

        from neuralpy.training.checkpoint import load_training_checkpoint, save_training_checkpoint

        ref = _mlp("numpy")
        cu = _mlp("cuda")
        _copy_weights(ref, cu)
        X, y = _data()
        for _ in range(4):
            ref.train_step(X, y)
            cu.train_step(X, y)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ck.npz")
            save_training_checkpoint(path, cu, optimizer=cu.optimizer, epoch=4, history={})
            resumed = _mlp("cuda")
            state = load_training_checkpoint(path, resumed, load_optimizer=True)
            assert state["epoch"] == 4
            for _ in range(3):
                ref.train_step(X, y)
                resumed.train_step(X, y)
            for (n, p1), (_, p2) in zip(ref.named_parameters(), resumed.named_parameters()):
                _close(p1.data, p2.data, rtol=1e-2, atol=1e-3)

    @_cuda_only
    def test_pickle_and_deepcopy(self):
        m = _mlp("cuda")
        X, _ = _data()
        expected = m.predict(X)
        assert np.array_equal(pickle.loads(pickle.dumps(m)).predict(X), expected)
        assert np.array_equal(copy.deepcopy(m).predict(X), expected)

    @_cuda_only
    def test_concurrent_prediction_is_thread_safe(self):
        m = _mlp("cuda")
        X, _ = _data()
        expected = m.predict(X)
        with ThreadPoolExecutor(max_workers=4) as pool:
            outs = list(pool.map(lambda _: m.predict(X), range(16)))
        assert all(np.array_equal(o, expected) for o in outs)

    def test_unsupported_layer_fallback(self):
        device = "cuda" if _CUDA else "numpy"
        m = MLP(32, 3, hidden_dims=(64, 32), dropout=0.5, loss="cross_entropy",
                optimizer="adam", lr=0.01, seed=0, device=device)
        # Dropout is not supported by the device executor -> per-layer dispatch.
        assert m.execution_backend.model_executor(m) is None
        X, y = _data()
        history = m.fit(X, y, epochs=3, batch_size=16, verbose=0, shuffle=False, seed=0)
        assert np.isfinite(history[-1])

    def test_non_2d_input_falls_back(self):
        device = "cuda" if _CUDA else "numpy"
        m = _mlp(device)
        X3 = np.random.default_rng(0).normal(size=(4, 5, 32)).astype(np.float32)
        out = m.predict(X3)
        assert out.shape == (4, 5, 3)
        assert m.__dict__.get("_executor_active") is False

    @_cuda_only
    def test_memory_stability_over_many_steps(self):
        from neuralpy.backends import cuda_memory_info

        m = _mlp("cuda")
        X, y = _data(n=128)
        for _ in range(5):
            m.train_step(X, y)
        before = cuda_memory_info().used_bytes
        for _ in range(60):
            m.train_step(X, y)
        after = cuda_memory_info().used_bytes
        assert after is not None and before is not None
        # Buffer pools reuse allocations; allow allocator noise but no growth.
        assert after - before < 64 * 1024 * 1024

    def test_sequential_still_uses_executor(self):
        device = "cuda" if _CUDA else "numpy"
        model = Sequential(
            [Dense(32, 64, seed=0), ReLU(), Dense(64, 3, seed=1)],
            loss="cross_entropy", optimizer="adam", device=device,
        )
        X, y = _data()
        history = model.fit(X, y, epochs=3, batch_size=16, verbose=0, shuffle=False, seed=0)
        assert np.isfinite(history[-1])

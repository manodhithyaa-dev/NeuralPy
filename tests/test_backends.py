"""Tests for execution backends, device selection and the native CPU engine."""

from __future__ import annotations

import contextlib
import copy
import json
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import neuralpy as nf
from neuralpy import (
    Adam,
    AdamW,
    CrossEntropy,
    Dense,
    MSE,
    Parameter,
    RMSProp,
    SGD,
    Sequential,
    BinaryCrossEntropy,
    Huber,
    LeakyReLU,
    MAE,
    ReLU,
    Sigmoid,
    Softmax,
    Tanh,
    GELU,
)
from neuralpy.backends import (
    AutoBackend,
    CudaBackend,
    DeviceUnavailableError,
    ExecutionBackend,
    ExecutionConfig,
    HybridBackend,
    NativeCPUBackend,
    NumPyBackend,
    UnsupportedOperationError,
    available_devices,
    backend_context,
    clear_native_cache,
    cuda_available,
    current_backend,
    default_cpu_threads,
    device_capabilities,
    get_backend,
    get_default_backend,
    list_devices,
    native_available,
    native_status,
    normalize_device,
    resolve_backend,
    use_backend,
)
from neuralpy.backends.native_backend import _load_extension
from neuralpy.parallel import DataParallelRunner

_NATIVE = native_available()


def _close(a, b, rtol=1e-10, atol=1e-11):
    if isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray)
        assert a.shape == b.shape and a.dtype == b.dtype, (a.shape, b.shape, a.dtype, b.dtype)
        assert np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True), (
            np.nanmax(np.abs(a.astype(np.float64) - b.astype(np.float64)))
            if a.size
            else None
        )
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _close(x, y, rtol=rtol, atol=atol)
    elif isinstance(a, (bool, np.bool_)):
        assert bool(a) == bool(b)
    else:
        assert np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True), (a, b)


@contextlib.contextmanager
def _native_unavailable():
    """Temporarily simulate a machine where the native extension was not built."""
    import neuralpy.backends.device as device_mod
    import neuralpy.backends.native_backend as native_mod

    original_loader = native_mod._load_extension
    original_caps = device_mod._CAPABILITIES

    def missing():
        raise ImportError("simulated missing native extension")

    native_mod._load_extension = missing
    native_mod.clear_native_cache()
    device_mod._CAPABILITIES = None
    try:
        yield
    finally:
        native_mod._load_extension = original_loader
        native_mod.clear_native_cache()
        device_mod._CAPABILITIES = original_caps


# ----------------------------------------------------------------- device/config
class TestExecutionConfigAndDevices:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("numpy", "numpy"),
            ("reference", "numpy"),
            ("CPU", "cpu"),
            ("c++", "cpu"),
            ("native", "cpu"),
            ("cuda", "cuda"),
            ("gpu", "cuda"),
            ("hybrid", "hybrid"),
            ("auto", "auto"),
            ("  Automatic  ", "auto"),
        ],
    )
    def test_normalize_device_aliases(self, raw, expected):
        assert normalize_device(raw) == expected

    @pytest.mark.parametrize("bad", ["tpu", "", "cpu:0", 3, None])
    def test_normalize_device_rejects_invalid(self, bad):
        with pytest.raises((ValueError, TypeError)):
            normalize_device(bad)

    def test_list_and_defaults(self):
        assert list_devices() == ["numpy", "cpu", "cuda", "hybrid", "auto"]
        assert default_cpu_threads(3) == 3
        assert default_cpu_threads() >= 1
        assert current_backend() is get_default_backend()
        assert isinstance(get_default_backend(), NumPyBackend)
        assert get_backend() is get_default_backend()

    def test_config_validation_and_immutability(self):
        cfg = ExecutionConfig(device="cpu", cpu_threads=4)
        assert cfg.device == "cpu" and cfg.cpu_threads == 4
        assert cfg.with_device("numpy").device == "numpy"
        assert cfg.device == "cpu"  # original untouched
        assert cfg.to_dict()["gpu_memory_fraction"] == 0.85
        assert ExecutionConfig(**cfg.to_dict()) == cfg
        with pytest.raises(Exception):
            cfg.device = "numpy"  # frozen
        with pytest.raises(TypeError):
            ExecutionConfig(cpu_threads=True)
        with pytest.raises(ValueError):
            ExecutionConfig(cpu_threads=0)
        with pytest.raises(ValueError):
            ExecutionConfig(gpu_memory_fraction=0.0)
        with pytest.raises(ValueError):
            ExecutionConfig(gpu_memory_fraction=1.5)
        with pytest.raises(TypeError):
            ExecutionConfig(allow_offloading="yes")
        with pytest.raises(ValueError):
            ExecutionConfig(device="tpu")

    def test_capabilities_are_honest_and_json_serializable(self):
        caps = device_capabilities(refresh=True)
        json.dumps(caps)
        assert caps["devices"]["numpy"]["available"] is True
        assert caps["devices"]["cuda"]["available"] == bool(cuda_available())
        assert caps["devices"]["cuda"]["implemented"] is True
        assert caps["devices"]["hybrid"]["available"] == bool(cuda_available())
        assert caps["devices"]["hybrid"]["implemented"] is True
        assert caps["devices"]["cpu"]["available"] == bool(native_available())
        assert caps["devices"]["cpu"]["available"] == caps["cpu"]["native_backend"]
        assert caps["cpu"]["logical_cores"] >= 1
        assert "numpy" in available_devices()
        assert ("cpu" in available_devices()) == bool(native_available())
        assert ("cuda" in available_devices()) == bool(cuda_available())
        assert ("hybrid" in available_devices()) == bool(cuda_available())
        assert native_status()["available"] == _NATIVE

    def test_backend_selection_and_errors(self):
        numpy_backend = get_backend("numpy")
        assert isinstance(numpy_backend, NumPyBackend)
        assert numpy_backend.is_reference and not numpy_backend.prefers_native_ops
        assert get_backend({"device": "numpy"}).device == "numpy"

        if cuda_available():
            assert isinstance(get_backend("cuda"), CudaBackend)
            assert isinstance(get_backend("hybrid"), HybridBackend)
        else:
            # Without the extension, cuda/hybrid fall back to NumPy unless
            # strict=True is requested.
            cuda_fallback = get_backend("cuda")
            assert isinstance(cuda_fallback, NumPyBackend) and cuda_fallback.fallback_reason
            hybrid_fallback = get_backend("hybrid")
            assert isinstance(hybrid_fallback, NumPyBackend) and hybrid_fallback.fallback_reason
            with pytest.raises(DeviceUnavailableError):
                get_backend("cuda", strict=True)
            with pytest.raises(DeviceUnavailableError):
                get_backend("hybrid", strict=True)
        with pytest.raises(ValueError):
            get_backend("tpu")
        assert get_backend(ExecutionConfig(device="numpy"), device="cpu").config.device == "cpu"
        with pytest.raises(TypeError):
            get_backend(3)
        assert resolve_backend is get_backend

        cpu = get_backend("cpu")
        auto = get_backend("auto")
        assert isinstance(auto, AutoBackend)
        assert auto.config.device == "auto"
        if _NATIVE:
            assert isinstance(cpu, NativeCPUBackend)
            assert cpu.device == "cpu" and cpu.prefers_native_ops
        else:
            assert isinstance(cpu, NumPyBackend)
            assert cpu.fallback_reason
            with pytest.raises(DeviceUnavailableError):
                get_backend("cpu", strict=True)
            assert auto.capabilities()["resolved_backend"] == "numpy"

    def test_fallback_when_native_extension_is_missing(self):
        with _native_unavailable():
            caps = device_capabilities(refresh=True)
            assert caps["devices"]["cpu"]["available"] is False
            assert caps["devices"]["cpu"]["reason"]
            assert "numpy" in available_devices()
            assert "cpu" not in available_devices()
            cpu = get_backend("cpu")
            assert isinstance(cpu, NumPyBackend)
            assert cpu.fallback_reason and "not built" in cpu.fallback_reason
            assert cpu.capabilities()["fallback_reason"] == cpu.fallback_reason
            with pytest.raises(DeviceUnavailableError):
                get_backend("cpu", strict=True)
            auto = get_backend("auto")
            assert isinstance(auto, AutoBackend)
            assert auto.capabilities()["resolved_backend"] == "numpy"

            model = Sequential(
                [Dense(3, 2, seed=0), ReLU()], loss="mse", optimizer="sgd", device="cpu"
            )
            x = np.random.default_rng(0).normal(size=(4, 3))
            y = np.zeros((4, 2))
            assert model.execution_backend.fallback_reason
            assert model.fit(x, y, epochs=1, batch_size=2, verbose=0) is not None
        device_capabilities(refresh=True)

    def test_context_manager_and_contextvars(self):
        before = current_backend()
        cfg = ExecutionConfig(device="numpy", cpu_threads=1)
        with use_backend(cfg) as entered:
            assert entered.device == "numpy"
            assert entered.config.cpu_threads == 1
            assert current_backend() is entered
            assert current_backend().config.cpu_threads == 1
        assert current_backend() is before

        with pytest.raises(RuntimeError):
            with backend_context("numpy"):
                raise RuntimeError("boom")
        assert current_backend() is before

        # Backend selection is context-local across threads.
        seen = []

        def worker():
            seen.append(current_backend().name)
            with use_backend("numpy"):
                seen.append(current_backend().name)

        with use_backend(get_backend("cpu")):
            thread = threading.Thread(target=worker)
            thread.start()
            thread.join()
            assert current_backend() is not before
        assert seen == ["numpy", "numpy"]

    def test_backend_deepcopy_and_pickle(self):
        backend = get_backend("cpu")
        assert copy.deepcopy(backend) is backend
        restored = pickle.loads(pickle.dumps(backend))
        assert restored.name == backend.name
        assert restored.config == backend.config
        assert restored.fallback_reason == backend.fallback_reason
        assert isinstance(restored, type(backend))
        if _NATIVE:
            assert isinstance(restored, NativeCPUBackend)
            assert restored.capabilities()["native_extension"] is True
        numpy_backend = get_backend("numpy")
        assert isinstance(pickle.loads(pickle.dumps(numpy_backend)), NumPyBackend)

        if _NATIVE:
            native_bytes = pickle.dumps(NativeCPUBackend())
            with _native_unavailable():
                # A native backend pickled earlier degrades to NumPy if the
                # extension is absent when it is unpickled.
                fallback = pickle.loads(native_bytes)
                assert isinstance(fallback, NumPyBackend)
                assert fallback.fallback_reason


# ------------------------------------------------------------------ module wiring
class TestModelBackendIntegration:
    def test_module_device_binding_and_propagation(self):
        model = Sequential(
            [Dense(3, 4, seed=0), ReLU(), Dense(4, 2, seed=1)], loss="mse", optimizer="sgd"
        )
        assert model.__dict__["_execution_backend"] is None
        assert isinstance(model.execution_backend, NumPyBackend)
        assert model.device == "numpy"  # default context reported through config

        model.set_device("numpy")
        assert model.device == "numpy"
        for module in model.modules():
            assert module.__dict__["_execution_backend"] is model.execution_backend
        model.to("cpu")
        assert isinstance(model.execution_backend, (NativeCPUBackend, NumPyBackend))
        assert model.device == "cpu"
        if not _NATIVE:
            assert model.execution_backend.fallback_reason
        summary = model.execution_summary()
        assert summary["config"]["device"] == "cpu"
        assert summary["backend"] in {"native-cpu", "numpy"}

        # Layers added later inherit the model's attached backend.
        model.add(Sigmoid())
        assert model.layers[-1].__dict__["_execution_backend"] is model.execution_backend
        with pytest.raises(ValueError):
            model.set_device("tpu")
        with pytest.raises(TypeError):
            model.set_backend(123)

    def test_optimizer_step_backend_override(self):
        p = Parameter(np.ones((3, 2)), name="W")
        p.grad = np.full((3, 2), 0.5)
        opt = SGD(lr=0.1)
        opt.step(p, backend="numpy")
        assert np.allclose(p.data, 0.95)
        if _NATIVE:
            p2 = Parameter(np.ones((3, 2)), name="W")
            p2.grad = np.full((3, 2), 0.5)
            opt.step(p2, backend="cpu")
            assert np.allclose(p2.data, 0.95)

    def test_checkpoint_preserves_explicit_backend_config(self, tmp_path):
        model = Sequential(
            [Dense(3, 4, seed=0), ReLU(), Dense(4, 2, seed=1)],
            loss="mse",
            optimizer="adam",
            device="cpu",
        )
        x = np.random.default_rng(1).normal(size=(5, 3))
        path = tmp_path / "model.npz"
        model.save(str(path))
        loaded = nf.load_model(str(path))
        assert loaded.device == "cpu"
        if _NATIVE:
            assert isinstance(loaded.execution_backend, NativeCPUBackend)
        else:
            assert isinstance(loaded.execution_backend, NumPyBackend)
            assert loaded.execution_backend.fallback_reason
        assert np.allclose(loaded.predict(x), model.predict(x))

        default_model = Sequential([Dense(3, 2, seed=2)])
        default_path = tmp_path / "default.npz"
        default_model.save(str(default_path))
        with np.load(default_path, allow_pickle=False) as data:
            meta = json.loads(str(data["__meta__"][()]))
        assert "execution_config" not in meta
        loaded_default = nf.load_model(str(default_path))
        assert loaded_default.__dict__["_execution_backend"] is None
        assert isinstance(loaded_default.execution_backend, NumPyBackend)

    def test_corrupt_execution_metadata_is_rejected(self, tmp_path):
        model = Sequential([Dense(2, 2, seed=0)], device="numpy")
        path = tmp_path / "model.npz"
        model.save(str(path))
        with np.load(path, allow_pickle=False) as data:
            arrays = {name: data[name] for name in data.files}
        meta = json.loads(str(arrays["__meta__"][()]))
        meta["execution_config"] = {"device": "tpu"}
        arrays["__meta__"] = np.array(json.dumps(meta))
        bad = tmp_path / "bad.npz"
        with open(bad, "wb") as handle:
            np.savez(handle, **arrays)
        with pytest.raises(ValueError, match="execution_config"):
            nf.load_model(str(bad))

    def test_model_deepcopy_pickle_and_serialization(self, tmp_path):
        model = Sequential(
            [Dense(4, 6, seed=0), ReLU(), Dense(6, 2, seed=1)],
            loss="mse",
            optimizer=Adam(lr=0.01),
            device="cpu" if _NATIVE else "numpy",
        )
        x = np.random.default_rng(2).normal(size=(7, 4))
        y = np.zeros((7, 2))
        model.zero_grad()
        out = model.forward(x, training=True)
        _, grad = model.compute_loss(out, y)
        model.backward(grad)
        expected = model.predict(x)

        copied = copy.deepcopy(model)
        assert copied.execution_backend is model.execution_backend
        assert np.array_equal(copied.predict(x), expected)
        pickled = pickle.loads(pickle.dumps(model))
        assert type(pickled.execution_backend) is type(model.execution_backend)
        assert np.array_equal(pickled.predict(x), expected)

        path = tmp_path / "m.npz"
        model.save(str(path))
        loaded = nf.load_model(str(path))
        assert np.array_equal(loaded.predict(x), expected)
        assert loaded.device == model.device

    @pytest.mark.parametrize("backend_name", ["sequential", "thread", "process"])
    def test_data_parallel_runner_with_native_backend(self, backend_name):
        if not _NATIVE:
            pytest.skip("native extension not built")
        model = Sequential(
            [Dense(4, 8, seed=0), Tanh(), Dense(8, 2, seed=1)],
            loss="mse",
            optimizer="sgd",
            device="cpu",
        )
        reference = Sequential(
            [Dense(4, 8, seed=10), Tanh(), Dense(8, 2, seed=11)],
            loss="mse",
            optimizer="sgd",
            device="numpy",
        )
        reference.load_state_dict(model.state_dict())
        rng = np.random.default_rng(3)
        x = rng.normal(size=(11, 4))
        y = rng.normal(size=(11, 2))

        reference.zero_grad()
        out = reference.forward(x, training=True)
        loss, grad = reference.compute_loss(out, y)
        reference.backward(grad)
        expected = {name: p.grad.copy() for name, p in reference.named_parameters()}

        model.zero_grad()
        with DataParallelRunner(model, num_workers=3, backend=backend_name) as runner:
            stats = runner.compute_gradients(x, y)
        assert stats["loss"] == pytest.approx(float(loss), rel=1e-10, abs=1e-10)
        for name, p in model.named_parameters():
            assert np.allclose(p.grad, expected[name], rtol=1e-10, atol=1e-10), name


# ------------------------------------------------------------------ reference ops
class TestNumPyBackendOperations:
    def test_cross_entropy_signature_supports_all_options(self):
        backend = NumPyBackend()
        rng = np.random.default_rng(4)
        z = rng.normal(size=(6, 4))
        labels = rng.integers(0, 4, size=6)
        labels[2] = 2
        kwargs = {
            "label_smoothing": 0.15,
            "class_weights": np.array([1.0, 2.0, 0.5, 3.0]),
            "ignore_index": 2,
        }
        loss_a, grad_a = backend.cross_entropy_loss(z, labels, **kwargs)
        loss_b, grad_b = CrossEntropy(**kwargs)(z, labels)
        assert loss_a == pytest.approx(loss_b)
        assert np.allclose(grad_a, grad_b)
        # Soft targets are supported through the protocol too.
        probs = np.eye(4)[labels]
        assert np.allclose(
            backend.cross_entropy_loss(z, probs, **kwargs)[1],
            CrossEntropy(**kwargs)(z, probs)[1],
        )

    def test_reference_ops_match_layers_and_losses(self):
        backend = NumPyBackend()
        rng = np.random.default_rng(5)
        x = rng.normal(size=(5, 3))
        w = rng.normal(size=(3, 4))
        b = rng.normal(size=4)
        g = rng.normal(size=(5, 4))
        layer = Dense(3, 4, seed=99)
        layer.W.data[...] = w
        layer.b.data[...] = b
        expected_forward = layer.forward(x)
        _close(expected_forward, backend.dense_forward(x, w, b))
        expected_dx = layer.backward(g)
        wg = np.zeros_like(w)
        bg = np.zeros_like(b)
        dx = backend.dense_backward(g, x, w, wg, bg, overwrite_weight_grad=True)
        _close(expected_dx, dx)
        _close(wg, np.dot(x.T, g))
        _close(bg, g.sum(axis=0))
        g_act = rng.normal(size=x.shape)

        for layer_cls, forward_name in (
            (ReLU, "relu_forward"),
            (LeakyReLU, "leaky_relu_forward"),
            (Sigmoid, "sigmoid_forward"),
            (Tanh, "tanh_forward"),
            (GELU, "gelu_forward"),
        ):
            layer = layer_cls() if layer_cls is not LeakyReLU else layer_cls(0.2)
            out = layer.forward(x)
            got = getattr(backend, forward_name)(x, *((layer.alpha,) if layer_cls is LeakyReLU else ()))
            got = got[0] if isinstance(got, tuple) else got
            _close(got, out, rtol=1e-12, atol=1e-12)
            grad = layer.backward(g_act)
            if layer_cls is ReLU:
                _close(backend.relu_backward(g_act, layer.mask), grad)
            elif layer_cls is LeakyReLU:
                _close(backend.leaky_relu_backward(g_act, layer.slope), grad)
            elif layer_cls is Sigmoid:
                _close(backend.sigmoid_backward(g_act, layer.out), grad)
            elif layer_cls is Tanh:
                _close(backend.tanh_backward(g_act, layer.out), grad)
            else:
                _close(
                    backend.gelu_backward(g_act, layer.x, layer.tanh_u),
                    grad,
                    rtol=1e-12,
                    atol=1e-12,
                )

        softmax = Softmax()
        out = softmax.forward(x)
        _close(backend.softmax_forward(x), out, rtol=1e-12, atol=1e-12)
        _close(
            backend.softmax_backward(g_act, out),
            softmax.backward(g_act),
            rtol=1e-12,
            atol=1e-12,
        )

        pred = rng.normal(size=(6, 3))
        target = rng.normal(size=(6, 3))
        _close(backend.mse_loss(pred, target), MSE()(pred, target))
        _close(backend.mae_loss(pred, target), MAE()(pred, target))
        _close(backend.huber_loss(pred, target, 0.5), Huber(0.5)(pred, target))
        probs = rng.random((6, 3))
        _close(backend.binary_cross_entropy_loss(pred, probs), BinaryCrossEntropy()(pred, probs))


# ------------------------------------------------------------------ native parity
def _native_and_numpy():
    return NumPyBackend(), NativeCPUBackend()


@pytest.mark.skipif(not _NATIVE, reason="native C++ extension not built")
class TestNativeParity:
    def test_capabilities(self):
        native = NativeCPUBackend()
        caps = native.capabilities()
        assert caps["kind"] == "native"
        assert caps["native_extension"] is True
        assert caps["accelerated"] is True
        assert "float64" in caps["dtypes"]
        assert caps["dense_backend"] in {"cblas", "builtin-gemm"}
        assert caps["blas"]
        assert caps["active_threads"] >= 1
        assert native.capabilities()["extension_path"] == native_status()["path"]

    def test_explicit_cpu_threads_coordinates_openmp_and_blas(self):
        original_threads = default_cpu_threads()
        try:
            backend = NativeCPUBackend(
                ExecutionConfig(device="cpu", cpu_threads=2)
            )
            caps = backend.capabilities()
            assert caps["active_threads"] == 2
            if caps.get("blas_threads", -1) > 0:
                assert caps["blas_threads"] == 2
        finally:
            NativeCPUBackend(
                ExecutionConfig(device="cpu", cpu_threads=original_threads)
            )

    @pytest.mark.parametrize("shape", [(1, 1, 1), (4, 3, 2), (17, 8, 5), (64, 32, 16)])
    def test_dense_forward_backward(self, shape):
        rng = np.random.default_rng(6)
        ref, nat = _native_and_numpy()
        m, k, n = shape
        x = rng.normal(size=(m, k))
        w = rng.normal(size=(k, n))
        b = rng.normal(size=(n,))
        g = rng.normal(size=(m, n))
        _close(ref.dense_forward(x, w, b), nat.dense_forward(x, w, b), rtol=1e-9, atol=1e-9)
        _close(ref.dense_forward(x, w, None), nat.dense_forward(x, w, None), rtol=1e-9, atol=1e-9)
        for overwrite in (False, True):
            wg_ref = rng.normal(size=(k, n))
            wg_nat = wg_ref.copy()
            bg_ref = rng.normal(size=(n,))
            bg_nat = bg_ref.copy()
            dx_ref = ref.dense_backward(g, x, w, wg_ref, bg_ref, overwrite)
            dx_nat = nat.dense_backward(g, x, w, wg_nat, bg_nat, overwrite)
            _close(dx_ref, dx_nat, rtol=1e-9, atol=1e-9)
            _close(wg_ref, wg_nat, rtol=1e-9, atol=1e-9)
            _close(bg_ref, bg_nat, rtol=1e-9, atol=1e-9)

    @pytest.mark.parametrize(
        "x",
        [
            np.random.default_rng(7).normal(size=(3, 4)),
            np.random.default_rng(8).normal(size=(17, 31)),
            np.array([-np.inf, -100.0, -0.0, 0.0, 1e-8, 100.0, np.inf, np.nan]),
            np.zeros((0, 3)),
        ],
    )
    def test_activation_parity(self, x):
        rng = np.random.default_rng(9)
        ref, nat = _native_and_numpy()
        g = rng.normal(size=x.shape)
        for name, extra in (
            ("relu", ()),
            ("leaky_relu", (0.1,)),
            ("sigmoid", ()),
            ("tanh", ()),
            ("gelu", ()),
        ):
            fwd = getattr(ref, f"{name}_forward")
            fwd_nat = getattr(nat, f"{name}_forward")
            a = fwd(x, *extra)
            b = fwd_nat(x, *extra)
            _close(a, b, rtol=1e-12, atol=1e-12)
            if name == "relu":
                _close(ref.relu_backward(g, a[1]), nat.relu_backward(g, b[1]))
            elif name == "leaky_relu":
                _close(ref.leaky_relu_backward(g, a[1]), nat.leaky_relu_backward(g, b[1]))
            elif name == "sigmoid":
                _close(ref.sigmoid_backward(g, a), nat.sigmoid_backward(g, b))
            elif name == "tanh":
                _close(ref.tanh_backward(g, a), nat.tanh_backward(g, b))
            else:
                _close(
                    ref.gelu_backward(g, x, a[1]), nat.gelu_backward(g, x, b[1]),
                    rtol=1e-12, atol=1e-12,
                )

    def test_softmax_parity_edges(self):
        rng = np.random.default_rng(10)
        ref, nat = _native_and_numpy()
        for x in (
            rng.normal(size=(3, 4)),
            rng.normal(size=(2, 3, 5)),
            np.array([[-np.inf, -np.inf], [1.0, 2.0], [np.nan, 1.0], [np.inf, 1.0]]),
        ):
            a = ref.softmax_forward(x)
            b = nat.softmax_forward(x)
            _close(a, b, rtol=1e-12, atol=1e-12)
            g = rng.normal(size=x.shape)
            _close(
                ref.softmax_backward(g, a), nat.softmax_backward(g, b),
                rtol=1e-12, atol=1e-12,
            )
        with pytest.raises(UnsupportedOperationError):
            nat.softmax_forward(np.zeros((2, 3)), axis=0)

    def test_loss_parity(self):
        rng = np.random.default_rng(11)
        ref, nat = _native_and_numpy()
        pred = rng.normal(size=(7, 3))
        target = rng.normal(size=(7, 3))
        _close(ref.mse_loss(pred, target), nat.mse_loss(pred, target))
        _close(ref.mae_loss(pred, target), nat.mae_loss(pred, target))
        _close(ref.huber_loss(pred, target, 1.0), nat.huber_loss(pred, target, 1.0))
        _close(ref.huber_loss(pred, target, 0.2), nat.huber_loss(pred, target, 0.2))
        probs = rng.random((7, 3))
        _close(ref.binary_cross_entropy_loss(pred, probs), nat.binary_cross_entropy_loss(pred, probs))

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"label_smoothing": 0.1},
            {"class_weights": np.array([1.0, 2.0, 0.5, 3.0])},
            {"ignore_index": 2},
            {
                "label_smoothing": 0.2,
                "class_weights": np.array([0.0, 1.0, 2.0, 3.0]),
                "ignore_index": 2,
            },
        ],
    )
    def test_cross_entropy_options_and_model_dispatch(self, kwargs):
        rng = np.random.default_rng(12)
        z = rng.normal(size=(8, 4))
        labels = rng.integers(0, 4, size=8)
        labels[1] = 2
        loss_fn = CrossEntropy(**kwargs)
        with use_backend("numpy"):
            ref = loss_fn(z, labels)
        with use_backend("cpu"):
            got = loss_fn(z, labels)
        _close(ref, got)
        # Model-level compute_loss uses the bound backend too.
        model = Sequential([Dense(3, 4, seed=0)], loss=loss_fn, optimizer="sgd", device="cpu")
        out = model.predict(rng.normal(size=(8, 3)))
        _close(model.compute_loss(out, labels), loss_fn(out, labels))

    def test_cross_entropy_errors_and_edge_fallback(self):
        rng = np.random.default_rng(13)
        z = rng.normal(size=(4, 3))

        with pytest.raises(ValueError, match="no valid"):
            CrossEntropy(ignore_index=2)(z, np.full(4, 2))
        with pytest.raises(ValueError, match="labels must be in"):
            CrossEntropy()(z, np.array([0, 1, 2, 3]))
        # Non-finite logits and float32 logits fall back to reference results.
        for bad_z in (
            np.array([[np.inf, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
            z.astype(np.float32),
            np.asfortranarray(z),
        ):
            labels = np.array([0, 1, 2, 0])
            with use_backend("numpy"):
                expected = CrossEntropy()(bad_z, labels)
            with use_backend("cpu"):
                got = CrossEntropy()(bad_z, labels)
            _close(expected, got, rtol=1e-10, atol=1e-10)
        # Soft targets always use the reference implementation.
        targets = np.eye(3)[np.array([0, 1, 2, 0])]
        with use_backend("numpy"):
            expected = CrossEntropy(label_smoothing=0.1)(z, targets)
        with use_backend("cpu"):
            got = CrossEntropy(label_smoothing=0.1)(z, targets)
        _close(expected, got)

    def test_native_dispatches_and_fallback_in_layers(self):
        rng = np.random.default_rng(14)
        x = rng.normal(size=(9, 4))
        y = rng.normal(size=(9, 2))
        layers = [
            Dense(4, 6, seed=0), ReLU(), LeakyReLU(0.1), Sigmoid(), Tanh(), GELU(),
            Dense(6, 2, seed=1),
        ]
        native_model = Sequential(
            [copy.deepcopy(layer) for layer in layers],
            loss="mse",
            optimizer="sgd",
            device="cpu",
        )
        ref_model = Sequential(
            [copy.deepcopy(layer) for layer in layers],
            loss="mse",
            optimizer="sgd",
            device="numpy",
        )
        ref_model.load_state_dict(native_model.state_dict())
        assert np.allclose(native_model.predict(x), ref_model.predict(x), rtol=1e-10, atol=1e-10)

        # Force fallback for every layer with float32/non-contiguous inputs.
        for probe in (x.astype(np.float32), np.asfortranarray(x), x[:, ::1][::2]):
            if probe.shape[0] == 0:
                continue
            with use_backend("numpy"):
                expected = ref_model.predict(probe)
            with use_backend("cpu"):
                got = native_model.predict(probe)
            _close(expected, got, rtol=1e-10, atol=1e-10)

        # Softmax layer dispatch and fallback for unsupported axis.
        softmax = Softmax(axis=0)
        with use_backend("numpy"):
            expected = softmax(x)
        with use_backend("cpu"):
            got = softmax(x)
        _close(expected, got, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize(
        "factory",
        [
            lambda: SGD(lr=0.1, momentum=0.9, nesterov=True, weight_decay=0.01),
            lambda: SGD(lr=0.5, momentum=0.0, weight_decay=0.02),
            lambda: SGD(lr=0.2, momentum=0.7, dampening=0.3, weight_decay=0.01),
            lambda: Adam(lr=0.01, weight_decay=0.02),
            lambda: Adam(lr=0.01, weight_decay=0.02, amsgrad=True, betas=(0.8, 0.99)),
            lambda: AdamW(lr=0.01, weight_decay=0.05),
            lambda: AdamW(lr=0.01, weight_decay=0.05, amsgrad=True),
            lambda: RMSProp(lr=0.01, weight_decay=0.02),
            lambda: RMSProp(lr=0.01, momentum=0.5, centered=True, weight_decay=0.02),
        ],
    )
    def test_optimizer_parity(self, factory):
        rng = np.random.default_rng(15)

        def make_params():
            specs = [(True, None), (False, None), (True, True)]
            params = []
            for i, (decay, has_mask) in enumerate(specs):
                p = Parameter(rng.normal(size=(5, 4)), name=f"p{i}", decay=decay)
                if has_mask:
                    p.mask = rng.random((5, 4)) > 0.4
                p.grad = rng.normal(size=(5, 4))
                params.append(p)
            return params

        ref_params = make_params()
        # Clone the exact initial values/grads/masks for the native side.
        nat_params = []
        for p in ref_params:
            q = Parameter(p.data.copy(), name=p.name, decay=p.decay)
            q.grad = p.grad.copy()
            q.mask = None if p.mask is None else p.mask.copy()
            nat_params.append(q)

        ref_opt = factory()
        nat_opt = factory()
        nat_backend = NativeCPUBackend()
        for step in range(4):
            for rp, np_ in zip(ref_params, nat_params):
                g = rng.normal(size=(5, 4))
                rp.grad = g.copy()
                np_.grad = g.copy()
            ref_opt.step(ref_params, backend="numpy")
            nat_opt.step(nat_params, backend=nat_backend)
            for rp, np_ in zip(ref_params, nat_params):
                _close(rp.data, np_.data, rtol=1e-10, atol=1e-12)
                assert np.array_equal(rp.grad, np_.grad)
                if rp.mask is not None:
                    assert np.array_equal(rp.mask, np_.mask)
            ref_state = ref_opt.state_dict()
            nat_state = nat_opt.state_dict()
            assert ref_state["lr"] == nat_state["lr"]
            assert ref_state["weight_decay"] == nat_state["weight_decay"]
            assert set(ref_state["state"]) == set(nat_state["state"])
            for name in ref_state["state"]:
                for key, value in ref_state["state"][name].items():
                    other = nat_state["state"][name][key]
                    if isinstance(value, np.ndarray):
                        _close(value, other, rtol=1e-10, atol=1e-12)
                    else:
                        assert value == other, (step, name, key, value, other)

    def test_optimizer_seeded_state_and_fallbacks(self):
        rng = np.random.default_rng(16)
        for cls, amsgrad in ((Adam, False), (AdamW, True)):
            ref_p = Parameter(rng.normal(size=(4, 3)), name="W")
            nat_p = Parameter(ref_p.data.copy(), name="W")
            g = rng.normal(size=(4, 3))
            ref_p.grad = g.copy()
            nat_p.grad = g.copy()
            ref_opt = cls(lr=0.01, weight_decay=0.05, amsgrad=amsgrad)
            nat_opt = cls(lr=0.01, weight_decay=0.05, amsgrad=amsgrad)
            state = {
                "W": {
                    "step": 3,
                    "exp_avg": rng.normal(size=(4, 3)),
                    "exp_avg_sq": np.abs(rng.normal(size=(4, 3))) + 0.1,
                }
            }
            if amsgrad:
                state["W"]["max_exp_avg_sq"] = np.abs(rng.normal(size=(4, 3))) + 0.1
            ref_opt.load_state_dict({"lr": 0.01, "weight_decay": 0.05, "state": state})
            nat_opt.load_state_dict({"lr": 0.01, "weight_decay": 0.05, "state": state})
            ref_opt.step(ref_p, backend="numpy")
            nat_opt.step(nat_p, backend=NativeCPUBackend())
            _close(ref_p.data, nat_p.data)
            assert ref_opt.state_dict()["state"]["W"]["step"] == 4

        # float32 parameters and non-contiguous parameter views fall back to
        # the reference optimizer while preserving exact results.
        for make in (
            lambda arr: arr.astype(np.float32),
            lambda arr: arr.T,
        ):
            base = rng.normal(size=(4, 5))
            ref_p = Parameter(make(base).copy(), name="W")
            nat_p = Parameter(make(base).copy(), name="W")
            g = rng.normal(size=ref_p.shape)
            ref_p.grad = g.copy()
            nat_p.grad = g.copy()
            ref_opt = RMSProp(lr=0.05, centered=True)
            nat_opt = RMSProp(lr=0.05, centered=True)
            ref_opt.step(ref_p, backend="numpy")
            nat_opt.step(nat_p, backend=NativeCPUBackend())
            _close(ref_p.data, nat_p.data, rtol=1e-7, atol=1e-7)

    def test_training_parity_with_native_model(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(24, 5))
        y = (x[:, 0] + 0.5 * x[:, 1] > 0).astype(np.int64)
        layers = [
            Dense(5, 7, seed=1),
            GELU(),
            Dense(7, 5, seed=2),
            Tanh(),
            Dense(5, 2, seed=3),
        ]
        native_model = Sequential(
            [copy.deepcopy(layer) for layer in layers],
            loss=CrossEntropy(label_smoothing=0.05),
            optimizer=AdamW(lr=0.02, weight_decay=0.01),
            device="cpu",
        )
        ref_model = Sequential(
            [copy.deepcopy(layer) for layer in layers],
            loss=CrossEntropy(label_smoothing=0.05),
            optimizer=AdamW(lr=0.02, weight_decay=0.01),
            device="numpy",
        )
        ref_model.load_state_dict(native_model.state_dict())
        for _ in range(3):
            ref_loss = ref_model.fit(x, y, epochs=2, batch_size=8, shuffle=False, verbose=0)
            nat_loss = native_model.fit(x, y, epochs=2, batch_size=8, shuffle=False, verbose=0)
            assert list(nat_loss) == pytest.approx(list(ref_loss), rel=1e-10, abs=1e-10)
        for (name, rp), (_, np_) in zip(
            ref_model.named_parameters(), native_model.named_parameters()
        ):
            assert np.allclose(rp.data, np_.data, rtol=1e-10, atol=1e-10), name
        assert np.array_equal(
            np.argmax(ref_model.predict(x), axis=1),
            np.argmax(native_model.predict(x), axis=1),
        )

    def test_thread_safety_of_native_backend(self):
        rng = np.random.default_rng(18)
        x = rng.normal(size=(20, 6))
        base = Sequential(
            [Dense(6, 12, seed=0), ReLU(), Dense(12, 3, seed=1)],
            loss="mse",
            optimizer="sgd",
            device="cpu",
        )
        expected = base.predict(x)
        replicas = [copy.deepcopy(base) for _ in range(6)]

        def run(model):
            outputs = [model.predict(x) for _ in range(5)]
            return max(float(np.max(np.abs(o - expected))) for o in outputs)

        with ThreadPoolExecutor(max_workers=6) as pool:
            diffs = list(pool.map(run, replicas))
        assert max(diffs) == 0.0


# ------------------------------------------------------------ float32 native
@pytest.mark.skipif(not _NATIVE, reason="native C++ extension not built")
class TestNativeFloat32:
    def test_capabilities_report_both_dtypes(self):
        caps = NativeCPUBackend().capabilities()
        assert "float32" in caps["dtypes"]
        assert "float64" in caps["dtypes"]

    @pytest.mark.parametrize("shape", [(1, 1, 1), (4, 3, 2), (17, 8, 5), (64, 32, 16)])
    def test_dense_forward_backward(self, shape):
        rng = np.random.default_rng(21)
        ref, nat = _native_and_numpy()
        m, k, n = shape
        x = rng.normal(size=(m, k)).astype(np.float32)
        w = rng.normal(size=(k, n)).astype(np.float32)
        b = rng.normal(size=(n,)).astype(np.float32)
        g = rng.normal(size=(m, n)).astype(np.float32)
        out = nat.dense_forward(x, w, b)
        assert out.dtype == np.float32
        _close(ref.dense_forward(x, w, b), out, rtol=1e-4, atol=1e-5)
        for overwrite in (False, True):
            wg_ref = rng.normal(size=(k, n)).astype(np.float32)
            wg_nat = wg_ref.copy()
            bg_ref = rng.normal(size=(n,)).astype(np.float32)
            bg_nat = bg_ref.copy()
            dx_ref = ref.dense_backward(g, x, w, wg_ref, bg_ref, overwrite)
            dx_nat = nat.dense_backward(g, x, w, wg_nat, bg_nat, overwrite)
            assert dx_nat.dtype == np.float32
            _close(dx_ref, dx_nat, rtol=1e-4, atol=1e-5)
            _close(wg_ref, wg_nat, rtol=1e-4, atol=1e-5)
            _close(bg_ref, bg_nat, rtol=1e-4, atol=1e-5)

    def test_activation_and_loss_parity(self):
        rng = np.random.default_rng(22)
        ref, nat = _native_and_numpy()
        x = rng.normal(size=(17, 31)).astype(np.float32)
        g = rng.normal(size=x.shape).astype(np.float32)

        def vals_close(a, b, rtol=1e-4, atol=1e-5):
            if isinstance(a, (tuple, list)):
                assert len(a) == len(b)
                for x_, y_ in zip(a, b):
                    vals_close(x_, y_, rtol, atol)
            elif isinstance(a, np.ndarray):
                assert np.allclose(
                    np.asarray(a, np.float64), np.asarray(b, np.float64),
                    rtol=rtol, atol=atol, equal_nan=True,
                )
            else:
                assert np.allclose(a, b, rtol=rtol, atol=atol)

        for name, extra in (("relu", ()), ("leaky_relu", (0.1,)), ("sigmoid", ()), ("tanh", ()), ("gelu", ())):
            a = getattr(ref, name + "_forward")(x, *extra)
            b = getattr(nat, name + "_forward")(x, *extra)
            vals_close(a, b)
            out = b[0] if isinstance(b, tuple) else b
            assert out.dtype == np.float32
            if name == "relu":
                vals_close(ref.relu_backward(g, a[1]), nat.relu_backward(g, b[1]))
            elif name == "leaky_relu":
                vals_close(ref.leaky_relu_backward(g, a[1]), nat.leaky_relu_backward(g, b[1]))
            elif name == "gelu":
                vals_close(ref.gelu_backward(g, x, a[1]), nat.gelu_backward(g, x, b[1]))
            else:
                vals_close(
                    getattr(ref, name + "_backward")(g, a),
                    getattr(nat, name + "_backward")(g, b),
                )
        pred = rng.normal(size=(6, 3)).astype(np.float32)
        target = rng.normal(size=(6, 3)).astype(np.float32)
        vals_close(nat.mse_loss(pred, target), ref.mse_loss(pred, target))
        vals_close(nat.mae_loss(pred, target), ref.mae_loss(pred, target))
        vals_close(nat.huber_loss(pred, target, 0.5), ref.huber_loss(pred, target, 0.5))

    def test_dtype_mismatch_is_rejected(self):
        nat = NativeCPUBackend()
        x = np.zeros((2, 3), dtype=np.float32)
        w = np.zeros((3, 4), dtype=np.float64)
        with pytest.raises(UnsupportedOperationError):
            nat.dense_forward(x, w)

    def test_model_float32_training_matches_numpy(self):
        def build(device):
            model = Sequential(
                [Dense(6, 12, seed=0), ReLU(), Dense(12, 3, seed=1)],
                loss="mse",
                optimizer=Adam(lr=0.01),
                device=device,
            )
            model.astype(np.float32)
            return model

        x = np.random.default_rng(23).normal(size=(32, 6)).astype(np.float32)
        y = np.random.default_rng(24).normal(size=(32, 3)).astype(np.float32)
        ref = build("numpy")
        nat = build("cpu")
        for (n1, p1), (n2, p2) in zip(ref.named_parameters(), nat.named_parameters()):
            p2.data[...] = p1.data
        for _ in range(10):
            ref.train_step(x, y)
            nat.train_step(x, y)
        for (n1, p1), (n2, p2) in zip(ref.named_parameters(), nat.named_parameters()):
            _close(p1.data, p2.data, rtol=1e-3, atol=1e-4)

    def test_module_astype_roundtrip(self):
        model = Sequential([Dense(4, 3, seed=0), ReLU()], loss="mse", optimizer="sgd")
        model.astype(np.float32)
        assert all(p.data.dtype == np.float32 for p in model.parameters())
        model.astype(np.float64)
        assert all(p.data.dtype == np.float64 for p in model.parameters())
        with pytest.raises(TypeError):
            model.astype(np.int32)

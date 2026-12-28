"""Tests for profiling, timing benchmarks and memory accounting."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from numpyforge import Autoencoder, BatchNorm, Dense, MLP, ReLU, Sequential
from numpyforge.profiling import (
    LayerProfile,
    MemoryTracker,
    Profiler,
    TimingResult,
    benchmark_forward,
    benchmark_forward_backward,
    benchmark_inference,
    benchmark_model,
    benchmark_training_step,
    buffer_memory,
    estimate_training_memory,
    format_layer_profiles,
    gradient_memory,
    optimizer_state_memory,
    parameter_memory,
    restore_model_state,
    snapshot_model_state,
    time_function,
    time_function as _time_function,
)


def _regression_model(seed=0):
    return MLP(
        4,
        2,
        hidden_dims=(6,),
        activation="tanh",
        loss="mse",
        optimizer="adam",
        lr=0.01,
        l2=0.001,
        seed=seed,
    )


def _data(n=10, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = X @ rng.normal(size=(4, 2))
    return X, y


def _sequential_model(compile_it=True):
    model = Sequential(
        [
            Dense(4, 6, seed=0),
            BatchNorm(6),
            ReLU(),
            Dense(6, 3, seed=1),
        ]
    )
    if compile_it:
        model.compile(optimizer="adam", loss="mse")
    return model


# ---------------------------------------------------------------- time_function
class TestTimeFunction:
    def test_counts_calls_and_fields(self):
        calls = []
        result = time_function(lambda: calls.append(1), repeats=4, warmup=2, name="noop", samples=8)
        assert len(calls) == 6  # warmup + repeats
        assert isinstance(result, TimingResult)
        assert result.name == "noop" and result.repeats == 4 and result.samples == 8
        assert result.mean_ms >= 0.0 and result.min_ms <= result.median_ms <= result.max_ms
        assert result.std_ms >= 0.0 and result.total_s > 0.0
        assert result.per_sample_ms == pytest.approx(result.mean_ms / 8)
        assert result.samples_per_second == pytest.approx(1000.0 * 8 / result.mean_ms, rel=1e-6)
        d = result.to_dict()
        for key in ("name", "repeats", "mean_ms", "median_ms", "min_ms", "max_ms",
                    "std_ms", "total_s", "samples", "per_sample_ms", "samples_per_second"):
            assert key in d
        assert d["samples"] == 8

    def test_no_samples_and_zero_warmup(self):
        calls = []
        result = time_function(lambda: calls.append(1), repeats=1, warmup=0)
        assert len(calls) == 1
        assert result.samples is None and result.per_sample_ms is None
        assert result.samples_per_second is None
        assert result.min_ms == result.max_ms == result.mean_ms
        result2 = time_function(lambda: None, repeats=2, warmup=0, samples=5, name="x")
        assert result2.name == "x" and result2.per_sample_ms is not None

    def test_validation(self):
        with pytest.raises(ValueError):
            time_function(lambda: None, repeats=0)
        with pytest.raises(TypeError):
            time_function(lambda: None, repeats=1.5)
        with pytest.raises(TypeError):
            time_function(lambda: None, repeats=True)
        with pytest.raises(ValueError):
            time_function(lambda: None, warmup=-1)
        with pytest.raises(ValueError):
            time_function(lambda: None, warmup=True)
        with pytest.raises(ValueError):
            time_function(lambda: None, samples=0)
        with pytest.raises(ValueError):
            time_function(lambda: None, samples=-3)
        with pytest.raises(ValueError):
            time_function(lambda: None, samples=True)


# -------------------------------------------------------------------- benchmarks
class TestBenchmarkFunctions:
    def test_forward_and_inference(self):
        model = _regression_model()
        X, _ = _data(12)
        fwd = benchmark_forward(model, X, repeats=2, warmup=0)
        assert fwd.name == "forward" and fwd.samples == 12 and fwd.repeats == 2
        assert fwd.samples_per_second > 0.0
        inf = benchmark_inference(model, X, batch_size=5, repeats=2, warmup=0)
        assert inf.name == "inference" and inf.samples == 12
        # eval-mode prediction leaves training mode untouched (starts in eval)
        assert not model.training

    def test_forward_backward_restores_state_and_leaves_grads(self):
        model = _regression_model()
        X, y = _data(8)
        before = snapshot_model_state(model)
        opt_after_step = optimizer_state_memory(model.optimizer)["total_bytes"]
        result = benchmark_forward_backward(model, X, y, repeats=2, warmup=1)
        assert result.name == "forward_backward" and result.samples == 8
        after = snapshot_model_state(model)
        assert set(before["model"]) == set(after["model"])
        for key in before["model"]:
            assert np.array_equal(before["model"][key], after["model"][key]), key
        assert optimizer_state_memory(model.optimizer)["total_bytes"] == opt_after_step
        # Forward-backward populates gradients (documented behaviour).
        assert any(np.any(p.grad != 0.0) for p in model.parameters())
        # Requires y for supervised models.
        with pytest.raises(ValueError, match="y is required"):
            benchmark_forward_backward(model, X, repeats=1)

    def test_training_step_restores_weights_and_optimizer(self):
        model = _regression_model()
        X, y = _data(8)
        # Populate Adam state first so its restoration is meaningful.
        model.train_step(X[:4], y[:4])
        before = snapshot_model_state(model)
        state_before = model.optimizer.state_dict()
        opt_mem_before = optimizer_state_memory(model.optimizer)["total_bytes"] > 0
        result = benchmark_training_step(model, X, y, repeats=2, warmup=1)
        assert result.name == "training_step" and result.samples == 8
        for key, value in before["model"].items():
            assert np.array_equal(value, model.state_dict()[key]), key
        state_after = model.optimizer.state_dict()
        assert state_before["state"]  # Adam has allocated per-parameter moments
        for name in state_before["state"]:
            for field, value in state_before["state"][name].items():
                if isinstance(value, np.ndarray):
                    assert np.array_equal(state_after["state"][name][field], value), (name, field)
                else:
                    assert state_after["state"][name][field] == value, (name, field)
        assert opt_mem_before
        # self-supervised models can omit y
        ae = Autoencoder(4, encoder_dims=(5,), latent_dim=2, loss="mse", optimizer="sgd", lr=0.01, seed=0)
        res = benchmark_forward_backward(ae, X, repeats=1, warmup=0)
        assert res.name == "forward_backward"
        res2 = benchmark_training_step(ae, X, repeats=1, warmup=0)
        assert res2.name == "training_step"
        # Supervised model without y fails
        with pytest.raises(ValueError, match="y is required"):
            benchmark_training_step(model, X, repeats=1)

    def test_benchmark_model_dict(self):
        model = _regression_model()
        X, y = _data(9)
        out = benchmark_model(model, X, y, repeats=1, warmup=0, batch_size=4)
        assert out["model"] == "MLP"
        assert out["params"] == 4 * 6 + 6 + 6 * 2 + 2
        assert out["trainable_params"] == out["params"]
        assert out["memory_bytes"] == parameter_memory(model)["total_bytes"]
        assert out["forward"]["name"] == "forward" and out["forward"]["samples"] == 9
        assert out["inference"]["name"] == "inference"
        assert out["forward_backward"]["name"] == "forward_backward"
        assert out["training_step"]["name"] == "training_step"
        assert out["forward_backward"]["samples"] == 9

        # Without targets (and not self-supervised) no training benchmarks run.
        out2 = benchmark_model(model, X, repeats=1, warmup=0)
        assert "forward_backward" not in out2 and "training_step" not in out2
        # An uncompiled model skips training benchmarks even when y is given.
        plain = Sequential([Dense(4, 2)])
        out3 = benchmark_model(plain, X, y, repeats=1, warmup=0)
        assert "forward_backward" not in out3 and "training_step" not in out3


# ------------------------------------------------------------------------ memory
class TestMemory:
    def test_parameter_buffer_and_gradient_memory(self):
        model = _sequential_model()
        params = parameter_memory(model)
        # Dense(4,6): 24+6, BatchNorm(6): gamma/beta 6+6, Dense(6,3): 18+3
        expected_elems = 30 + 12 + 21
        assert params["total_bytes"] == expected_elems * 8
        assert params["total_mb"] == pytest.approx(params["total_bytes"] / 1024**2)
        assert sum(params["by_parameter"].values()) == params["total_bytes"]
        assert params["by_parameter"]["layers.0.W"] == 24 * 8
        assert params["by_parameter"]["layers.1.gamma"] == 6 * 8
        # itemsize override and trainable_only
        assert parameter_memory(model, trainable_only=True)["total_bytes"] == expected_elems * 8
        assert parameter_memory(model, itemsize=4)["total_bytes"] == expected_elems * 4
        model.layers[0].W.requires_grad = False
        trainable = parameter_memory(model, trainable_only=True)
        assert trainable["total_bytes"] == (expected_elems - 24) * 8
        assert "layers.0.W" not in trainable["by_parameter"]

        bufs = buffer_memory(model)
        assert bufs["total_bytes"] > 0
        assert bufs["total_bytes"] == sum(bufs["by_buffer"].values())
        assert bufs["by_buffer"]["layers.1.running_mean"] == 48
        assert bufs["by_buffer"]["layers.1.running_var"] == 48
        assert buffer_memory(Dense(2, 2))["total_bytes"] == 0

        grads = gradient_memory(model)
        assert grads == expected_elems * 8
        assert gradient_memory(model, itemsize=4) == expected_elems * 4

    def test_parameter_memory_rejects_non_model(self):
        with pytest.raises(TypeError):
            parameter_memory(object())

    def test_optimizer_state_memory(self):
        model = _regression_model()
        before = optimizer_state_memory(model.optimizer)
        assert before["total_bytes"] == 0 and before["by_parameter"] == {}
        X, y = _data(6)
        model.train_step(X, y)
        after = optimizer_state_memory(model.optimizer)
        assert after["total_bytes"] > 0
        # Adam keeps m and v arrays for every parameter (2 x float64).
        n_params = sum(p.size for p in model.parameters())
        assert after["total_bytes"] == 2 * n_params * 8
        assert sum(after["by_parameter"].values()) == after["total_bytes"]

    def test_estimate_training_memory(self):
        model = _regression_model()
        X, y = _data(6)
        est = estimate_training_memory(model, optimizer_slots=2)
        assert est["parameter_bytes"] == parameter_memory(model)["total_bytes"]
        assert est["gradient_bytes"] == gradient_memory(model)
        assert est["buffer_bytes"] == buffer_memory(model)["total_bytes"]
        # Before any step Adam state is empty -> estimated from optimizer_slots.
        assert est["optimizer_state_bytes"] == est["trainable_parameter_bytes"] * 2
        assert est["optimizer_bytes_source"].startswith("estimated(2 slots")
        assert est["total_bytes"] == (
            est["parameter_bytes"] + est["buffer_bytes"] + est["gradient_bytes"] + est["optimizer_state_bytes"]
        )
        assert est["total_mb"] == pytest.approx(est["total_bytes"] / 1024**2)
        assert "activation" in est["notes"].lower()
        est0 = estimate_training_memory(model, optimizer_slots=0)
        assert est0["optimizer_state_bytes"] == 0
        assert estimate_training_memory(model, optimizer_slots=3)["optimizer_state_bytes"] == est["trainable_parameter_bytes"] * 3
        # After a real optimizer step the actual state size is used.
        model.train_step(X, y)
        est_actual = estimate_training_memory(model, optimizer_slots=0)
        assert est_actual["optimizer_bytes_source"] == "actual"
        assert est_actual["optimizer_state_bytes"] == optimizer_state_memory(model.optimizer)["total_bytes"]
        assert est_actual["optimizer_state_bytes"] > 0
        # Validation
        with pytest.raises(ValueError):
            estimate_training_memory(model, optimizer_slots=-1)
        with pytest.raises(TypeError):
            estimate_training_memory(model, optimizer_slots=True)
        with pytest.raises(TypeError):
            estimate_training_memory(model, optimizer_slots=1.5)

    def test_memory_tracker(self):
        was_tracing = tracemalloc.is_tracing()
        with MemoryTracker() as tracker:
            data = np.ones(200_000, dtype=np.float64)  # 1.6 MB
            del data
        assert tracker.before_bytes >= 0
        assert tracker.peak_bytes >= tracker.before_bytes
        assert tracker.current_bytes >= 0
        assert tracker.delta_bytes == tracker.current_bytes - tracker.before_bytes
        assert tracker.delta_peak_bytes >= 0
        d = tracker.to_dict()
        for key in ("before_bytes", "current_bytes", "peak_bytes", "delta_bytes",
                    "delta_peak_bytes", "delta_mb", "delta_peak_mb"):
            assert key in d
        assert tracemalloc.is_tracing() == was_tracing  # restored

        # Disabled tracker is a no-op.
        with MemoryTracker() as disabled:
            disabled.enabled = False
            _ = np.ones(1000)
        # entered before disabling, so it is still active; use a fresh disabled one
        disabled2 = MemoryTracker()
        disabled2.enabled = False
        with disabled2 as same:
            assert same is disabled2
            assert not disabled2._active
        assert disabled2.peak_bytes == 0

        # Nested trackers: inner does not stop tracing owned by outer.
        with MemoryTracker() as outer:
            with MemoryTracker() as inner:
                x = np.ones(50_000, dtype=np.float64)
            assert tracemalloc.is_tracing()  # outer still owns tracing
            assert inner.peak_bytes >= 0
        assert not tracemalloc.is_tracing()
        assert outer.peak_bytes > 0


# ---------------------------------------------------------------------- profiler
class TestProfiler:
    def test_constructor_validation(self):
        with pytest.raises(TypeError):
            Profiler(None)
        model = _regression_model()
        assert Profiler(model).model is model

    def test_profile_layers_sequential(self):
        model = _sequential_model(compile_it=False)
        rng = np.random.default_rng(0)
        X = rng.normal(size=(5, 4))
        # Put BatchNorm in training mode with some accumulated stats.
        model.train()
        model(X, training=True)
        buffers_before = {name: buf.copy() for name, buf in model.named_buffers()}
        prof = Profiler(model)
        profiles = prof.profile_layers(X, training=True, repeats=2, warmup=1)
        assert len(profiles) == 4
        assert all(isinstance(p, LayerProfile) for p in profiles)
        assert [p.name for p in profiles] == ["0", "1", "2", "3"]
        assert [p.layer_type for p in profiles] == ["Dense", "BatchNorm", "ReLU", "Dense"]
        assert [p.output_shape for p in profiles] == [(5, 6), (5, 6), (5, 6), (5, 3)]
        assert [p.params for p in profiles] == [4 * 6 + 6, 6 + 6, 0, 6 * 3 + 3]
        assert [p.timing.name for p in profiles] == ["layer:0", "layer:1", "layer:2", "layer:3"]
        assert all(p.timing.mean_ms >= 0.0 and p.timing.samples == 5 for p in profiles)
        d = profiles[0].to_dict()
        assert d["name"] == "0" and d["layer_type"] == "Dense"
        assert d["output_shape"] == [5, 6] and d["params"] == 30
        assert {"mean_ms", "min_ms", "max_ms", "std_ms"} <= set(d)
        # Buffers are restored after profiling (even though profiling ran in train mode).
        for name, buf in model.named_buffers():
            assert np.array_equal(buf, buffers_before[name]), name

        table = format_layer_profiles(profiles)
        lines = table.splitlines()
        assert len(lines) == 2 + 4
        assert "Layer" in lines[0] and "Mean ms" in lines[0]
        assert "Dense" in lines[2] and "BatchNorm" in lines[3]

    def test_profile_layers_validation_and_non_sequential(self):
        X = np.ones((3, 4))
        with pytest.raises(ValueError, match="sequential"):
            Profiler(Dense(4, 2)).profile_layers(X)
        seq = _sequential_model()
        with pytest.raises(ValueError):
            Profiler(seq).profile_layers(X, repeats=0)
        with pytest.raises(ValueError):
            Profiler(seq).profile_layers(X, warmup=-1)
        with pytest.raises(ValueError):
            Profiler(seq).profile_layers(X, warmup=True)
        # Integer inputs are converted for probing.
        int_model = Sequential([Dense(4, 2)])
        profiles = Profiler(int_model).profile_layers(np.ones((3, 4), dtype=int), repeats=1, warmup=0)
        assert profiles[0].output_shape == (3, 2)

    def test_profile_forward_inference_backward_training(self):
        model = _regression_model()
        X, y = _data(8)
        prof = Profiler(model)
        fwd = prof.profile_forward(X, repeats=2, warmup=0)
        assert fwd.name == "forward" and fwd.samples == 8
        inf = prof.profile_inference(X, batch_size=3, repeats=2, warmup=0)
        assert inf.name == "inference" and inf.samples == 8
        before = snapshot_model_state(model)["model"]
        bwd = prof.profile_backward(X, y, repeats=2, warmup=0)
        assert bwd.name == "forward_backward" and bwd.samples == 8
        for k, v in before.items():
            assert np.array_equal(v, model.state_dict()[k])
        step = prof.profile_training_step(X, y, repeats=2, warmup=0)
        assert step.name == "training_step" and step.samples == 8
        for k, v in before.items():
            assert np.array_equal(v, model.state_dict()[k])

    def test_report_sequential_and_non_sequential(self):
        model = _sequential_model()
        rng = np.random.default_rng(1)
        X = rng.normal(size=(6, 4))
        y = rng.normal(size=(6, 3))
        before = snapshot_model_state(model)["model"]
        report = Profiler(model).report(
            X, y, repeats=1, warmup=0, batch_size=3, include_layers=True
        )
        assert report["model"] == "Sequential"
        assert report["params"] == 63 and report["trainable_params"] == 63
        assert report["parameter_memory"]["total_bytes"] == 63 * 8
        assert report["estimated_training_memory"]["total_bytes"] > 0
        assert report["forward"]["name"] == "forward" and report["forward"]["samples"] == 6
        assert report["inference"]["name"] == "inference"
        assert report["forward_backward"]["name"] == "forward_backward"
        assert report["training_step"]["name"] == "training_step"
        assert isinstance(report["layers"], list) and len(report["layers"]) == 4
        assert report["layers"][0]["layer_type"] == "Dense"
        for k, v in before.items():
            assert np.array_equal(v, model.state_dict()[k]), k

        # No targets -> no training keys; include_training=False also omits them.
        rep_no_y = Profiler(model).report(X, repeats=1, warmup=0, include_layers=True)
        assert "forward_backward" not in rep_no_y and "training_step" not in rep_no_y
        assert "layers" in rep_no_y
        rep_off = Profiler(model).report(X, y, repeats=1, warmup=0, include_training=False)
        assert "forward_backward" not in rep_off and "training_step" not in rep_off
        assert "layers" not in rep_off

        # Non-sequential models report an error for per-layer profiling instead of crashing.
        # Autoencoder keeps its encoder/decoder stacks as separate attributes
        # (no top-level ``layers`` ModuleList), so per-layer profiling reports
        # an error instead of crashing.
        ae = Autoencoder(4, encoder_dims=(5,), latent_dim=2, seed=0)
        rep_ae = Profiler(ae).report(
            X, include_layers=True, include_training=False, repeats=1, warmup=0
        )
        assert rep_ae["model"] == "Autoencoder"
        assert isinstance(rep_ae["layers"], dict) and "error" in rep_ae["layers"]
        assert "sequential" in rep_ae["layers"]["error"]
        assert rep_ae["params"] == ae.count_params(trainable_only=False) > 0

"""Tests for core abstractions: Parameter, Module, Layer, Model and serialization."""

from __future__ import annotations

import copy
import os

import numpy as np
import pytest

import numpyforge as nf
from numpyforge import (
    Adam,
    CrossEntropy,
    Dense,
    Dropout,
    Layer,
    Model,
    Module,
    ModuleList,
    MSE,
    NeuralNetwork,
    Parameter,
    ReLU,
    Sequential,
)
from numpyforge.core import (
    format_grad_check,
    grad_check_layer,
    grad_check_model,
    numerical_gradient,
)
from numpyforge.layers import LayerNorm

from conftest import max_array_diff


# --------------------------------------------------------------------- Parameter
class TestParameter:
    def test_initialises_grad_and_metadata(self):
        p = Parameter(np.ones((2, 3)), name="W", requires_grad=False, decay=False)
        assert p.shape == (2, 3)
        assert p.size == 6
        assert p.ndim == 2
        assert p.dtype == np.float64
        assert np.all(p.grad == 0.0)
        assert p.requires_grad is False
        assert p.decay is False
        assert p.name == "W"
        assert p.mask is None

    def test_non_float_and_scalar_data_are_coerced(self):
        p = Parameter(np.array([1, 2, 3]))
        assert p.dtype == np.float64
        s = Parameter(5.0)
        assert s.shape == (1,)
        assert s.data[0] == 5.0

    def test_zero_grad_and_copy(self):
        p = Parameter(np.array([1.0, 2.0]))
        p.grad += np.array([3.0, 4.0])
        p.mask = np.array([True, False])
        clone = p.copy()
        assert clone is not p
        assert np.array_equal(clone.data, p.data)
        assert np.array_equal(clone.grad, p.grad)
        assert np.array_equal(clone.mask, p.mask)
        clone.grad[0] = 99.0
        assert p.grad[0] == 3.0
        p.zero_grad()
        assert np.all(p.grad == 0.0)

    def test_apply_mask_zeros_masked_entries(self):
        p = Parameter(np.array([[1.0, 2.0], [3.0, 4.0]]))
        p.mask = np.array([[True, False], [False, True]])
        p.apply_mask()
        assert np.array_equal(p.data, np.array([[1.0, 0.0], [0.0, 4.0]]))


# ----------------------------------------------------------------------- Module
class ToyBlock(Module):
    def __init__(self):
        super().__init__()
        self.linear = Dense(3, 2, seed=0)
        self.extra = Parameter(np.zeros(2), name="extra")
        self.register_buffer("counter", np.array([1.0, 2.0]))

    def forward(self, x, training=None):
        return self.linear(x)


class ToyModel(Model):
    def __init__(self, loss=None, optimizer=None):
        super().__init__(loss=loss, optimizer=optimizer)
        self.block = ToyBlock()
        self.head = Dense(2, 1, seed=1)

    def forward(self, x, training=None):
        return self.head(self.block(x, training=training), training=training)

    def backward(self, grad):
        g = self.head.backward(grad)
        return self.block.linear.backward(g)


class TestModule:
    def test_auto_registration_and_naming(self):
        m = ToyModel()
        names = [n for n, _ in m.named_parameters()]
        assert names == ["block.extra", "block.linear.W", "block.linear.b", "head.W", "head.b"]
        assert len(list(m.parameters())) == 5
        assert [n for n, _ in m.named_buffers()] == ["block.counter"]
        module_names = [n for n, _ in m.named_modules()]
        assert module_names == ["", "block", "block.linear", "head"]
        assert len(list(m.modules())) == 4
        assert list(m.children()) == [m.block, m.head]

    def test_parameter_assignment_is_removed_by_setting_module(self):
        m = ToyBlock()
        assert "linear" in m._modules
        m.linear = Dense(3, 4, seed=5)
        assert m.linear.n_out == 4
        assert m._modules["linear"] is m.linear

    def test_assigning_non_module_unregisters_child(self):
        m = ToyBlock()
        old = m.linear
        m.linear = [1, 2, 3]
        assert "linear" not in m._modules
        assert "block.linear.W" not in [n for n, _ in m.named_parameters()]
        assert old.W is not None
        with pytest.raises(TypeError):
            ModuleList([Dense(2, 2, seed=0), "not-a-module"])

    def test_count_params(self):
        m = ToyModel()
        # block.linear: 3*2+2 = 8, extra: 2, head: 2*1+1 = 3
        assert m.count_params() == 13
        m.block.extra.requires_grad = False
        assert m.count_params(trainable_only=True) == 11
        assert m.count_params(trainable_only=False) == 13

    def test_state_dict_and_load_strict(self):
        m = ToyModel()
        state = m.state_dict()
        assert set(state) == {
            "block.linear.W",
            "block.linear.b",
            "block.extra",
            "head.W",
            "head.b",
            "block.counter",
        }
        other = ToyModel()
        other.load_state_dict(state)
        assert max_array_diff(m.state_dict(), other.state_dict()) == 0.0

        bad = dict(state)
        bad.pop("head.b")
        with pytest.raises(ValueError, match="missing"):
            other.load_state_dict(bad, strict=True)
        other.load_state_dict(bad, strict=False)  # partial loading allowed

        unexpected = dict(state)
        unexpected["nope"] = np.ones(1)
        with pytest.raises(ValueError, match="unexpected"):
            other.load_state_dict(unexpected, strict=True)

        wrong_shape = dict(state)
        wrong_shape["head.W"] = np.ones((9, 9))
        with pytest.raises(ValueError, match="shape"):
            other.load_state_dict(wrong_shape, strict=True)

        with pytest.raises(TypeError):
            other.load_state_dict([("head.W", np.ones((2, 1)))])

    def test_load_state_dict_mutates_in_place(self):
        m = ToyModel()
        other = ToyModel()
        old_W = other.head.W.data
        snapshot = {k: v.copy() for k, v in m.state_dict().items()}
        other.load_state_dict(snapshot)
        assert other.head.W.data is old_W  # shared ndarray updated, not replaced
        assert max_array_diff(other.state_dict(), snapshot) == 0.0

    def test_train_eval_recursive_and_resolve(self):
        m = ToyModel()
        # Modules start in evaluation mode (matching the legacy forward default).
        assert m.training is False
        assert all(not mod.training for mod in m.modules())
        m.train()
        assert m.training is True
        assert all(mod.training for mod in m.modules())
        assert m._resolve_training(None) is True
        assert m._resolve_training(False) is False
        assert m.head._resolve_training(None) is True
        m.eval()
        assert m.training is False
        assert all(not mod.training for mod in m.modules())
        assert m.head._resolve_training(None) is False

    def test_seed_gives_deterministic_rng_and_streams(self):
        a = Dropout(0.5, seed=11)
        b = Dropout(0.5, seed=11)
        x = np.ones((200, 4))
        assert np.array_equal(a(x, training=True), b(x, training=True))
        # Different modules get independent streams even with the same parent seed.
        m = ModuleList([Dropout(0.5), Dropout(0.5)])
        m.seed(7)
        first = m.children() if hasattr(m, "children") else []
        a1 = m[0](x, training=True)
        b1 = m[1](x, training=True)
        assert not np.array_equal(a1, b1)

    def test_zero_grad(self):
        m = ToyModel()
        for p in m.parameters():
            p.grad += 1.0
        m.zero_grad()
        assert all(np.all(p.grad == 0.0) for p in m.parameters())

    def test_default_auxiliary_loss_is_zero(self):
        assert ToyModel().auxiliary_loss() == 0.0

    def test_repr_contains_class_name(self):
        assert "Dense" in repr(Dense(2, 3, seed=0))


class TestLayerAndModuleList:
    def test_legacy_params_and_grads_views(self):
        layer = Dense(3, 2, seed=0)
        assert set(layer.params.keys()) == {"W", "b"}
        assert layer.params["W"] is layer.W.data
        old = layer.W.data.copy()
        layer.params["W"] = np.zeros((3, 2))
        assert np.all(layer.W.data == 0.0)
        assert old.any()
        layer.grads["W"] = np.ones((3, 2))
        assert np.all(layer.W.grad == 1.0)
        assert len(layer.params) == 2
        assert set(iter(layer.params)) == {"W", "b"}
        del layer.params["b"]
        assert "b" not in layer.params
        with pytest.raises(KeyError):
            _ = layer.params["missing"]
        with pytest.raises(ValueError, match="shape"):
            layer.params["W"] = "bad"
        with pytest.raises(ValueError, match="shape"):
            layer.grads["W"] = np.ones((9, 9))
        with pytest.raises(ValueError, match="shape"):
            layer.params["W"] = np.ones((1, 1))

    def test_legacy_layer_without_params_can_be_assigned_params_dict(self):
        class Custom(Layer):
            def forward(self, x, training=None):
                return x

            def backward(self, grad):
                return grad

        c = Custom()
        c.params = {"v": np.ones(3)}
        c.grads = {"v": np.zeros(3)}
        assert np.array_equal(c.params["v"], np.ones(3))
        assert np.array_equal(c.grads["v"], np.zeros(3))

    def test_module_list(self):
        layers = ModuleList([Dense(2, 3, seed=0), ReLU()])
        assert len(layers) == 2
        layers.append(Dense(3, 1, seed=1))
        layers.extend([Dense(1, 2, seed=2)])
        assert len(layers) == 4
        x = np.ones((5, 2))
        for layer in layers:
            x = layer(x)
        assert x.shape == (5, 2)
        assert "ModuleList" in repr(layers)
        with pytest.raises(TypeError):
            layers.append(123)


# -------------------------------------------------------------------- Model
class TestModel:
    def test_compile_requires_loss_and_optimizer(self):
        model = Sequential([Dense(2, 2, seed=0)])
        with pytest.raises(RuntimeError):
            model.compute_loss(np.ones((1, 2)), np.ones((1, 2)))
        with pytest.raises(ValueError, match="loss"):
            model.compile(optimizer=Adam())
        with pytest.raises(ValueError, match="optimizer"):
            model.compile(loss=MSE())
        with pytest.raises(ValueError, match="non-negative"):
            model.compile(optimizer=Adam(), loss=MSE(), l2=-1.0)
        model.compile(optimizer=Adam(), loss="mse")
        assert model.optimizer is not None and isinstance(model.loss_fn, MSE)
        assert "MSE" in repr(model.loss_fn)

    def test_forward_backward_and_loss_and_gradients(self, regression_data):
        X, y = regression_data
        model = Sequential([Dense(5, 8, seed=0), ReLU(), Dense(8, 2, init="xavier", seed=1)])
        model.compile(optimizer=Adam(), loss=MSE(), l2=0.01)
        stats = model.loss_and_gradients(X[:10], y[:10])
        assert set(stats) >= {"loss", "data_loss", "aux_loss", "reg_loss", "output"}
        assert stats["loss"] == pytest.approx(stats["data_loss"] + stats["reg_loss"])
        # Regularisation gradients only touch decay=True weights.
        assert np.any(model.layers[0].W.grad != 0.0)
        assert np.all(model.layers[0].b.grad != 0.0)  # bias still gets data gradient
        assert stats["reg_loss"] > 0.0

    def test_regularization_not_applied_to_bias(self):
        model = Sequential([Dense(2, 1, seed=0)])
        model.compile(optimizer=Adam(), loss=MSE(), l2=1.0, l1=0.5)
        model.zero_grad()
        reg = model.regularization_loss(add_grads=True)
        expected = 0.5 * float(np.sum(np.abs(model.layers[0].W.data))) + 0.5 * 1.0 * float(
            np.sum(model.layers[0].W.data ** 2)
        )
        assert reg == pytest.approx(expected)
        assert np.all(model.layers[0].b.grad == 0.0)

    def test_train_step_updates_weights(self, regression_data):
        X, y = regression_data
        model = Sequential([Dense(5, 2, seed=0)])
        model.compile(optimizer=nf.SGD(lr=0.1), loss=MSE())
        before = {k: v.copy() for k, v in model.state_dict().items()}
        loss = model.train_step(X[:8], y[:8])
        assert isinstance(loss, float) and loss > 0
        assert not np.array_equal(before["layers.0.W"], model.state_dict()["layers.0.W"])

    def test_predict_eval_mode_and_restores_training_flag(self, regression_data):
        X, _ = regression_data
        model = Sequential([Dense(5, 8, seed=0), Dropout(0.5), Dense(8, 2, seed=1)])
        model.compile(optimizer=Adam(), loss=MSE())
        model.train()
        p1 = model.predict(X[:4])
        p2 = model.predict(X[:4])
        assert np.array_equal(p1, p2)  # dropout disabled in eval mode
        assert model.training is True  # restored to previous state
        assert all(m.training for m in model.modules())
        model.eval()
        model.predict(X[:4])
        assert model.training is False
        batched = model.predict(X, batch_size=3)
        assert batched.shape == (40, 2)
        assert np.allclose(batched, model.forward(X, training=False))

    def test_predict_validation(self, regression_data):
        X, _ = regression_data
        model = Sequential([Dense(5, 1, seed=0)])
        model.compile(optimizer=Adam(), loss=MSE())
        with pytest.raises(ValueError):
            model.predict(np.array(3.0))
        with pytest.raises(TypeError):
            model.predict(np.array([["a", "b", "c", "d", "e"]]))
        with pytest.raises(ValueError):
            model.predict(X[:3], batch_size=0)
        assert model.predict([1, 2, 3, 4, 5]).shape == (1,)

    def test_evaluate_returns_loss_or_metrics(self, classification_data):
        X, y = classification_data
        model = Sequential([Dense(2, 8, seed=0), ReLU(), Dense(8, 3, init="xavier", seed=1)])
        model.compile(optimizer=Adam(), loss=CrossEntropy())
        loss = model.evaluate(X, y)
        assert isinstance(loss, float) and loss > 0
        metrics = model.evaluate(X, y, return_metrics=True, batch_size=16)
        assert "loss" in metrics and "accuracy" in metrics
        assert 0.0 <= metrics["accuracy"] <= 1.0
        assert metrics["loss"] == pytest.approx(loss)

    def test_summary_returns_and_prints(self, regression_data):
        X, _ = regression_data
        model = Sequential([Dense(5, 4, seed=0), ReLU(), Dense(4, 2, seed=1)])
        lines = []
        text = model.summary(input_shape=(5,), print_fn=lines.append)
        assert isinstance(text, str)
        assert "Dense" in text
        assert len(lines) >= 1
        assert "Total params" in text
        assert "Dense" in "".join(lines)

    def test_fit_returns_history_list_compatible(self, regression_data):
        X, y = regression_data
        model = Sequential([Dense(5, 4, seed=0), ReLU(), Dense(4, 2, seed=1)])
        model.compile(optimizer=Adam(lr=0.05), loss=MSE())
        hist = model.fit(X, y, epochs=5, batch_size=8, verbose=0, seed=0)
        assert isinstance(hist, list)
        assert len(hist) == 5
        assert hist[-1] < hist[0]
        assert len(hist.history["loss"]) == 5
        assert hist.epoch[-1] == 5

    def test_fit_before_compile_raises(self, regression_data):
        X, y = regression_data
        model = Sequential([Dense(5, 2, seed=0)])
        with pytest.raises(RuntimeError):
            model.fit(X, y, epochs=1, verbose=0)

    def test_sequential_add_and_get_config(self):
        model = Sequential([Dense(2, 3, seed=0)])
        model.add(ReLU()).add(Dense(3, 1, seed=1))
        assert len(model.layers) == 3
        cfg = model.get_config()
        assert [c["type"] for c in cfg["layers"]] == ["Dense", "ReLU", "Dense"]
        clone = Sequential.from_config(cfg)
        assert [type(l).__name__ for l in clone.layers] == ["Dense", "ReLU", "Dense"]

    def test_neural_network_alias_and_compile_via_init(self):
        net = NeuralNetwork([Dense(4, 3, seed=0)], loss=CrossEntropy(), optimizer="adam")
        assert isinstance(net, Sequential)
        assert isinstance(net.optimizer, Adam)
        X = np.random.default_rng(0).normal(size=(6, 4))
        y = np.zeros(6, dtype=int)
        assert net.predict(X).shape == (6, 3)
        assert isinstance(net.evaluate(X, y), float)


# -------------------------------------------------------------- Serialization
class TestSerialization:
    def test_round_trip_compiled_model(self, tmp_path, regression_data):
        X, y = regression_data
        model = Sequential([Dense(5, 16, seed=0), ReLU(), Dense(16, 2, init="xavier", seed=1)])
        model.compile(optimizer=Adam(lr=1e-2), loss=MSE(), l2=0.01)
        model.fit(X, y, epochs=2, batch_size=8, verbose=0, seed=0)
        path = str(tmp_path / "model")  # .npz appended automatically
        saved = model.save(path, include_optimizer=True)
        assert saved.endswith(".npz") and os.path.exists(saved)

        loaded = nf.load_model(saved)
        assert type(loaded) is Sequential
        assert max_array_diff(model.state_dict(), loaded.state_dict()) == 0.0
        assert np.allclose(model.predict(X), loaded.predict(X))
        assert isinstance(loaded.optimizer, Adam)
        assert loaded.optimizer.state and model.optimizer.state
        assert set(loaded.optimizer.state) == set(model.optimizer.state)

    def test_load_weights_into_existing_model(self, tmp_path, regression_data):
        X, _ = regression_data
        model = Sequential([Dense(5, 4, seed=0), ReLU(), Dense(4, 2, seed=1)])
        model.compile(optimizer=nf.SGD(lr=0.1), loss=MSE())
        path = model.save(tmp_path / "w.npz")
        clone = Sequential([Dense(5, 4, seed=99), ReLU(), Dense(4, 2, seed=98)])
        nf.load_model_weights(clone, path, load_optimizer=False)
        assert max_array_diff(model.state_dict(), clone.state_dict()) == 0.0

    def test_load_validation_errors(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            nf.load_model(tmp_path / "missing.npz")
        # A plain npz without metadata is rejected with a clear error.
        bad = tmp_path / "not_a_model.npz"
        np.savez(bad, foo=np.ones(2))
        with pytest.raises(ValueError):
            nf.load_model(bad)
        # Wrong suffix / non-npz content is rejected.
        text = tmp_path / "broken.npz"
        text.write_text("not an archive")
        with pytest.raises(ValueError):
            nf.load_model(text)

    def test_save_rejects_unsupported_extension(self, tmp_path):
        model = Sequential([Dense(2, 2, seed=0)])
        with pytest.raises(ValueError):
            model.save(tmp_path / "model.pkl")

    def test_model_save_load_methods(self, tmp_path):
        model = Sequential([Dense(3, 2, seed=0)])
        model.compile(optimizer=Adam(lr=0.01), loss=MSE())
        path = model.save(tmp_path / "m.npz")
        other = Sequential([Dense(3, 2, seed=5)])
        other.load(path)
        assert max_array_diff(model.state_dict(), other.state_dict()) == 0.0
        exported = model.export(tmp_path / "exported")
        assert os.path.exists(exported)

    def test_legacy_iris_checkpoint_loads(self, classification_data):
        X, _ = classification_data
        leg = NeuralNetwork(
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
            optimizer=Adam(lr=0.005, weight_decay=1e-4),
        )
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        leg.load(os.path.join(root, "iris_model.npz"))
        # Legacy keys are mapped onto the new module structure.
        assert np.array_equal(leg.layers[0].W.data, np.load(os.path.join(root, "iris_model.npz"))["0_W"])
        assert np.array_equal(leg.layers[5].b.data, np.load(os.path.join(root, "iris_model.npz"))["5_b"])
        out = leg.predict(np.random.default_rng(4).normal(size=(5, 4)))
        assert out.shape == (5, 3)
        assert np.all(np.isfinite(out))

    def test_legacy_batchnorm_buffer_mapping(self, tmp_path):
        """Legacy checkpoints stored BatchNorm running stats as <idx>_mean/_var."""
        rng = np.random.default_rng(0)
        mean = rng.normal(size=3)
        var = rng.uniform(0.5, 2.0, size=3)
        np.savez(
            tmp_path / "legacy_bn.npz",
            **{
                "0_W": np.ones((2, 3)),
                "0_b": np.zeros(3),
                "1_mean": mean,
                "1_var": var,
                "1_gamma": np.ones(3),
                "1_beta": np.zeros(3),
                "2_W": rng.normal(size=(3, 2)),
                "2_b": rng.normal(size=2),
            },
        )
        net = NeuralNetwork([Dense(2, 3, seed=0), nf.BatchNorm(3), Dense(3, 2, seed=1)])
        net.load(str(tmp_path / "legacy_bn.npz"))
        assert np.array_equal(net.layers[1].running_mean, mean)
        assert np.array_equal(net.layers[1].running_var, var)

    def test_save_load_preserves_architecture_config(self, tmp_path):
        from numpyforge.architectures import MLP

        model = MLP(4, 3, hidden_dims=(8, 6), activation="tanh", dropout=0.1, norm="layernorm", seed=0)
        path = model.save(tmp_path / "arch.npz")
        loaded = nf.load_model(path)
        assert type(loaded) is MLP
        assert loaded.hidden_dims == (8, 6)
        assert loaded.activation == "tanh"
        assert loaded.norm == "layernorm"


# ------------------------------------------------------------------ gradients
class TestGradientChecking:
    def test_numerical_gradient_quadratic(self):
        x = np.array([1.0, -2.0, 3.0])
        g = numerical_gradient(lambda v: float(np.sum(v * v * np.array([3.0, 1.0, 2.0]))), x.copy())
        assert np.allclose(g, 2 * x * np.array([3.0, 1.0, 2.0]))

    def test_numerical_gradient_validation(self):
        with pytest.raises(TypeError):
            numerical_gradient(lambda v: 0.0, np.array([1, 2]))
        with pytest.raises(ValueError):
            numerical_gradient(lambda v: 0.0, np.array([1.0]), eps=0.0)

    @pytest.mark.parametrize(
        "layer,x",
        [
            (Dense(3, 4, seed=0), np.random.default_rng(0).normal(size=(5, 3))),
            (ReLU(), np.random.default_rng(1).normal(size=(4, 3)) + 0.1),
            (nf.Sigmoid(), np.random.default_rng(2).normal(size=(4, 3))),
            (nf.Tanh(), np.random.default_rng(3).normal(size=(4, 3))),
            (nf.Softmax(), np.random.default_rng(4).normal(size=(4, 3))),
            (nf.GELU(), np.random.default_rng(5).normal(size=(4, 3))),
            (nf.LeakyReLU(0.1), np.random.default_rng(6).normal(size=(4, 3))),
            (Dropout(0.4, seed=1), np.random.default_rng(7).normal(size=(12, 3))),
            (nf.BatchNorm(3), np.random.default_rng(8).normal(size=(6, 3))),
            (LayerNorm(3), np.random.default_rng(9).normal(size=(4, 3))),
            (nf.Embedding(7, 4, seed=2), np.array([0, 3, 6, 1, 3])),
            (nf.Flatten(), np.random.default_rng(10).normal(size=(2, 3, 2))),
            (
                nf.Conv2D(2, 3, kernel_size=3, stride=1, padding=1, seed=3),
                np.random.default_rng(11).normal(size=(2, 5, 5, 2)),
            ),
            (
                nf.Conv2D(4, 4, kernel_size=2, stride=2, padding=0, dilation=2, groups=2, seed=4),
                np.random.default_rng(12).normal(size=(2, 7, 7, 4)),
            ),
            (nf.MaxPool2D(pool_size=2), np.random.default_rng(13).normal(size=(2, 4, 4, 2))),
            (nf.AvgPool2D(pool_size=2, stride=1, padding=1), np.random.default_rng(14).normal(size=(2, 4, 4, 2))),
            (
                nf.MultiHeadAttention(8, 2, dropout=0.0, seed=5),
                np.random.default_rng(15).normal(size=(2, 4, 8)),
            ),
            (
                nf.TransformerBlock(8, 2, mlp_dim=16, dropout=0.1, causal=True, seed=6),
                np.random.default_rng(16).normal(size=(2, 4, 8)),
            ),
            (
                nf.ResidualMLPBlock(4, hidden_dim=6, dropout=0.2, seed=7),
                np.random.default_rng(17).normal(size=(5, 4)),
            ),
        ],
    )
    def test_layer_input_and_parameter_gradients(self, layer, x):
        report = grad_check_layer(layer, x, eps=1e-6, rtol=1e-4, atol=1e-6)
        assert report["passed"], format_grad_check(report)

    def test_model_gradient_check_and_report(self, regression_data):
        X, y = regression_data
        model = Sequential([Dense(5, 4, seed=0), nf.Tanh(), Dense(4, 2, seed=1)])
        model.compile(optimizer=Adam(), loss=MSE(), l2=0.01)
        report = grad_check_model(model, X[:6], y[:6], eps=1e-6, rtol=1e-4, atol=1e-6)
        assert report["passed"], format_grad_check(report)
        assert report["num_checked"] == 5 * 4 + 4 + 4 * 2 + 2
        assert report["max_abs_error"] < 1e-6
        text = format_grad_check(report)
        assert "PASSED" in text and "checked" in text

    def test_grad_check_requires_compiled_model(self, regression_data):
        X, y = regression_data
        model = Sequential([Dense(5, 1, seed=0)])
        with pytest.raises(RuntimeError):
            grad_check_model(model, X[:2], y[:2])

    def test_grad_check_max_params(self, regression_data):
        X, y = regression_data
        model = Sequential([Dense(5, 10, seed=0)])
        model.compile(optimizer=Adam(), loss=MSE())
        with pytest.raises(ValueError, match="exceeding"):
            grad_check_model(model, X[:2], y[:2], max_params=10)


# ------------------------------------------------------------------- gradient check and seed hygiene
def test_module_seed_gives_reproducible_streams():
    a = Sequential([Dense(3, 4, seed=0), Dropout(0.3), Dense(4, 2, seed=1)])
    b = copy.deepcopy(a)
    x = np.random.default_rng(0).normal(size=(10, 3))
    a.seed(0)
    b.seed(0)
    out_a1 = a.forward(x, training=True)
    out_a2 = a.forward(x, training=True)
    out_b1 = b.forward(x, training=True)
    out_b2 = b.forward(x, training=True)
    assert np.array_equal(out_a1, out_b1)
    assert np.array_equal(out_a2, out_b2)
    assert not np.array_equal(out_a1, out_a2)


def test_unseeded_modules_use_global_rng_and_set_seed():
    a = Sequential([Dense(3, 4, seed=0), Dropout(0.3), Dense(4, 2, seed=1)])
    b = Sequential([Dense(3, 4, seed=0), Dropout(0.3), Dense(4, 2, seed=1)])
    x = np.random.default_rng(0).normal(size=(10, 3))
    nf.set_seed(123)
    out_a = a.forward(x, training=True)
    nf.set_seed(123)
    out_b = b.forward(x, training=True)
    assert np.array_equal(out_a, out_b)
    nf.set_seed(999)
    out_c = a.forward(x, training=True)
    assert not np.array_equal(out_a, out_c)


def test_public_api_imports():
    # Imports required by the project brief.
    from numpyforge import NeuralNetwork as NN, __version__
    from numpyforge.layers import Dense as D, ReLU as R
    from numpyforge.optimizers import Adam as A
    from numpyforge.losses import CrossEntropy as CE
    from numpyforge.architectures import MLP as M, SparseMoE as SM

    assert all(obj is not None for obj in (NN, D, R, A, CE, M, SM, __version__))
    for name in nf.__all__:
        assert hasattr(nf, name), f"{name} missing from numpyforge"

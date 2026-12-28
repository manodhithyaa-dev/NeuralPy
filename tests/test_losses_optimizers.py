"""Tests for losses, regularizers and optimizers."""

from __future__ import annotations

import numpy as np
import pytest

import numpyforge as nf
from numpyforge import (
    Adam,
    AdamW,
    BinaryCrossEntropy,
    CrossEntropy,
    Huber,
    L1Regularizer,
    L2Regularizer,
    MAE,
    MSE,
    Parameter,
    RMSProp,
    SGD,
    WeightDecay,
)
from numpyforge.core.gradients import numerical_gradient
from numpyforge.losses import (
    get_loss,
    l1_penalty,
    l2_penalty,
    list_losses,
    register_loss,
    resolve_loss,
)
from numpyforge.optimizers import (
    clip_grad_norm_,
    clip_grad_value_,
    compute_grad_norm,
    get_optimizer,
    list_optimizers,
    register_optimizer,
    resolve_optimizer,
)


def _check_loss_grad(loss, pred, y, tol=1e-6):
    value, grad = loss(pred, y)
    numeric = numerical_gradient(lambda p: float(loss(p, y)[0]), pred.copy(), eps=1e-6)
    assert np.allclose(grad, numeric, atol=tol, rtol=1e-4), (grad, numeric)
    return value


# ----------------------------------------------------------------------- losses
class TestRegressionLosses:
    def test_mse_value_and_gradient(self):
        rng = np.random.default_rng(0)
        pred = rng.normal(size=(5, 3))
        y = rng.normal(size=(5, 3))
        loss, grad = MSE()(pred, y)
        assert loss == pytest.approx(float(np.mean((pred - y) ** 2)))
        assert grad.shape == pred.shape
        assert np.allclose(grad, 2 * (pred - y) / pred.size)
        _check_loss_grad(MSE(), pred, y)

    def test_singleton_target_alignment(self):
        pred = np.array([[1.0], [3.0]])
        y = np.array([0.0, 0.0])
        loss, grad = MSE()(pred, y)
        assert loss == pytest.approx(5.0)
        assert grad.shape == (2, 1)
        loss, grad = MAE()(pred, y)
        assert loss == pytest.approx(2.0)
        assert grad.shape == (2, 1)

    def test_mae_value_and_gradient(self):
        pred = np.array([1.0, -2.0, 3.0])
        y = np.array([0.0, 0.0, 1.0])
        value, grad = MAE()(pred, y)
        assert value == pytest.approx(5.0 / 3.0)
        assert np.allclose(grad, np.array([1.0, -1.0, 1.0]) / 3.0)
        rng = np.random.default_rng(1)
        _check_loss_grad(MAE(), rng.normal(size=(4, 2)), rng.normal(size=(4, 2)))

    def test_huber_branches_and_gradient(self):
        loss = Huber(delta=1.0)
        small = np.array([0.5, -0.5])
        large = np.array([2.0, -3.0])
        v_small, g_small = loss(small, np.zeros(2))
        assert v_small == pytest.approx(0.5 * (0.25 + 0.25) / 2)
        assert np.allclose(g_small, small / 2)
        v_large, g_large = loss(large, np.zeros(2))
        expected = ((2.0 - 0.5) + (3.0 - 0.5)) / 2
        assert v_large == pytest.approx(expected)
        assert np.allclose(g_large, np.sign(large) / 2)
        rng = np.random.default_rng(2)
        _check_loss_grad(Huber(1.5), rng.normal(size=(4, 3)) * 2, rng.normal(size=(4, 3)) * 2)
        with pytest.raises(ValueError):
            Huber(0.0)
        with pytest.raises(ValueError):
            Huber(float("nan"))
        assert Huber(2.0).get_config() == {"delta": 2.0}

    def test_validation(self):
        with pytest.raises(ValueError):
            MSE()(np.ones((2, 2)), np.ones((3, 2)))
        with pytest.raises(ValueError):
            MSE()(np.ones((0, 2)), np.ones((0, 2)))
        with pytest.raises(TypeError):
            MSE()(np.array([["a", "b"]], dtype=object), np.ones((1, 2)))


class TestCrossEntropy:
    def test_softmax_cross_entropy_against_manual(self):
        rng = np.random.default_rng(0)
        logits = rng.normal(size=(4, 3))
        labels = np.array([0, 2, 1, 2])
        loss_fn = CrossEntropy()
        value, grad = loss_fn(logits, labels)
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        probs = np.exp(log_probs)
        expected = -np.mean(log_probs[np.arange(4), labels])
        assert value == pytest.approx(expected)
        onehot = np.eye(3)[labels]
        assert np.allclose(grad, (probs - onehot) / 4)
        _check_loss_grad(loss_fn, logits, labels)

    def test_numerical_stability_with_large_logits(self):
        logits = np.array([[1000.0, 1000.0, 1000.0], [-1000.0, 0.0, 1000.0]])
        value, grad = CrossEntropy()(logits, np.array([1, 0]))
        assert np.isfinite(value)
        assert np.all(np.isfinite(grad))
        assert value == pytest.approx(1000.0 + np.log(3) / 2)

    def test_perfect_prediction_and_float_integer_labels(self):
        logits = np.array([[10.0, -10.0], [-10.0, 10.0]])
        value, _ = CrossEntropy()(logits, np.array([0.0, 1.0]))
        assert value < 1e-6
        with pytest.raises(TypeError):
            CrossEntropy()(logits, np.array([0.5, 1.0]))
        with pytest.raises(ValueError):
            CrossEntropy()(np.zeros((2, 0)), np.array([0, 0]))

    def test_label_smoothing(self):
        logits = np.zeros((1, 4))
        value, grad = CrossEntropy(label_smoothing=0.2)(logits, np.array([0]))
        # Uniform logits: CE equals log(4) regardless of smoothing; the
        # gradient is probs - smoothed_target.
        assert value == pytest.approx(np.log(4))
        assert np.allclose(grad, np.array([[0.25, 0.25, 0.25, 0.25]]) - np.array([[0.85, 0.05, 0.05, 0.05]]))
        logits2 = np.array([[5.0, 0.0, 0.0, 0.0]])
        value2, grad2 = CrossEntropy(label_smoothing=0.2)(logits2, np.array([0]))
        probs = np.exp(logits2 - logits2.max()) / np.exp(logits2 - logits2.max()).sum()
        target = np.array([[0.85, 0.05, 0.05, 0.05]])
        assert np.allclose(grad2, probs - target, atol=1e-3)
        assert value2 > 0
        with pytest.raises(ValueError):
            CrossEntropy(label_smoothing=1.0)
        with pytest.raises(ValueError):
            CrossEntropy(label_smoothing=-0.1)

    def test_soft_targets(self):
        logits = np.array([[1.0, 2.0, 3.0], [0.5, -0.5, 0.0]])
        targets = np.array([[0.7, 0.2, 0.1], [0.0, 1.0, 0.0]])
        value, grad = CrossEntropy()(logits, targets)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        log_p = logits - logits.max(axis=1, keepdims=True) - np.log(
            np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True)
        )
        assert value == pytest.approx(float(-np.mean(np.sum(targets * log_p, axis=1))))
        assert np.allclose(grad, (probs - targets) / 2)
        with pytest.raises(ValueError):
            CrossEntropy()(logits, np.array([[0.5, 0.5, 0.5], [0.2, 0.3, 0.5]]))
        with pytest.raises(ValueError):
            CrossEntropy()(logits, np.array([[0.5, 0.5, 0.1], [0.2, 0.3, 0.5]]))
        with pytest.raises(ValueError):
            CrossEntropy()(logits, np.array([[-0.1, 0.6, 0.5], [0.2, 0.3, 0.5]]))

    def test_class_weights_and_ignore_index(self):
        logits = np.array([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
        labels = np.array([0, 1, 0])
        weighted = CrossEntropy(class_weights=[1.0, 3.0])
        value, grad = weighted(logits, labels)
        ce = -np.log(np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True))
        per = ce[np.arange(3), labels]
        weights = np.array([1.0, 3.0, 1.0])
        assert value == pytest.approx(float(np.sum(per * weights) / weights.sum()))
        p_class0 = 1.0 / (1.0 + np.exp(2.0))
        assert np.allclose(grad[1], 0.6 * p_class0 * np.array([1.0, -1.0]))
        with pytest.raises(ValueError):
            CrossEntropy(class_weights=[1.0])(logits, labels)  # wrong length at call time
        with pytest.raises(ValueError):
            CrossEntropy(class_weights=[-1.0, 1.0])

        ignored = CrossEntropy(ignore_index=-100)
        logits2 = np.array([[3.0, 0.0], [0.0, 3.0], [-1.0, 1.5]])
        labels2 = np.array([0, -100, 1])
        value_i, grad_i = ignored(logits2, labels2)
        assert np.isfinite(value_i)
        assert np.all(grad_i[1] == 0.0)
        _check_loss_grad(ignored, logits2, labels2)
        assert ignored.get_config()["ignore_index"] == -100
        with pytest.raises(ValueError):
            ignored(np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([-100, -100]))
        with pytest.raises(TypeError):
            CrossEntropy(ignore_index="x")

    def test_label_range_and_shape_validation(self):
        with pytest.raises(ValueError):
            CrossEntropy()(np.ones((2, 3)), np.array([0, 3]))
        with pytest.raises(ValueError):
            CrossEntropy()(np.ones((2, 3)), np.array([0, -1]))
        with pytest.raises(ValueError):
            CrossEntropy()(np.ones((3,)), np.array([0]))
        with pytest.raises(ValueError):
            CrossEntropy()(np.ones((2, 0)), np.array([0, 0]))
        with pytest.raises(ValueError):
            CrossEntropy()(np.ones((2, 3)), np.ones((2, 4)))


class TestBinaryCrossEntropy:
    def test_value_gradient_stability_and_shapes(self):
        logits = np.array([[0.0], [1000.0], [-1000.0]])
        targets = np.array([0.5, 1.0, 0.0])
        value, grad = BinaryCrossEntropy()(logits, targets)
        assert np.isfinite(value)
        assert np.all(np.isfinite(grad))
        assert value == pytest.approx(np.log(2.0) / 3.0, rel=1e-6)
        rng = np.random.default_rng(0)
        z = rng.normal(size=(4, 1))
        t = rng.uniform(size=(4, 1))
        assert _check_loss_grad(BinaryCrossEntropy(), z, t) > 0
        value, grad = BinaryCrossEntropy()(z, t.reshape(-1))
        assert grad.shape == z.shape
        assert np.allclose(grad, (1 / (1 + np.exp(-z)) - t) / z.size)
        with pytest.raises(ValueError):
            BinaryCrossEntropy()(np.zeros((2, 2)), np.ones((2, 3)))
        with pytest.raises(ValueError):
            BinaryCrossEntropy()(np.zeros((2, 1)), np.array([[1.5], [0.2]]))
        with pytest.raises(ValueError):
            BinaryCrossEntropy()(np.zeros((0, 1)), np.zeros((0, 1)))


class TestRegularizers:
    def test_l1_l2_values_and_gradients(self):
        p1 = Parameter(np.array([1.0, -2.0]))
        p2 = Parameter(np.array([0.5]), decay=False)
        params = [p1, p2]
        l1 = L1Regularizer(0.1)
        assert l1.loss(params) == pytest.approx(0.1 * 3.0)
        l1.add_grads(params)
        assert np.allclose(p1.grad, [0.1, -0.1])
        assert np.all(p2.grad == 0.0)
        assert l1.loss(params) == pytest.approx(0.3)

        l2 = L2Regularizer(0.5)
        assert l2.loss([p1]) == pytest.approx(0.5 * 0.5 * 5.0)
        l2.add_grads([p1, p2])
        assert np.allclose(p1.grad, [0.1 + 0.5, -0.1 - 1.0])
        assert np.all(p2.grad == 0.0)
        assert WeightDecay is L2Regularizer
        full = L2Regularizer(1.0, decay_only=False)
        assert full.loss(params) == pytest.approx(0.5 * 5.25)

    def test_pure_penalties_and_validation(self):
        p = Parameter(np.array([1.0, -2.0]))
        assert l2_penalty(p, 2.0) == pytest.approx(5.0)
        assert l1_penalty(p, 2.0) == pytest.approx(6.0)
        before = p.grad.copy()
        l2_penalty([p])
        assert np.array_equal(p.grad, before)
        with pytest.raises(ValueError):
            L1Regularizer(-1.0)
        with pytest.raises(ValueError):
            L2Regularizer(-0.1)
        with pytest.raises(TypeError):
            L1Regularizer().loss([123])
        assert L1Regularizer(0.3).strength == 0.3


class TestLossRegistry:
    def test_registry_lookup_and_aliases(self):
        assert isinstance(get_loss("mse"), MSE)
        assert isinstance(get_loss("MSE"), MSE)
        assert isinstance(get_loss("mean_squared_error"), MSE)
        assert isinstance(get_loss("cross-entropy"), CrossEntropy)
        assert isinstance(get_loss("bce"), BinaryCrossEntropy)
        assert isinstance(get_loss("huber", delta=2.0), Huber)
        assert isinstance(resolve_loss("mae"), MAE)
        custom = MSE()
        assert resolve_loss(custom) is custom
        fn = lambda p, t: MSE()(p, t)
        assert resolve_loss(fn) is fn
        assert {"mse", "cross_entropy", "binary_cross_entropy"} <= set(list_losses())
        with pytest.raises(ValueError):
            get_loss("nope")
        with pytest.raises(TypeError):
            get_loss(3)
        with pytest.raises(TypeError):
            resolve_loss(3.5)

    def test_register_custom_loss(self):
        class HalfMSE(MSE):
            pass

        register_loss("half_mse", HalfMSE)
        assert isinstance(get_loss("half_mse"), HalfMSE)


# -------------------------------------------------------------------- optimizers
class TestOptimizers:
    def test_sgd_plain_step_and_no_grad_skip(self):
        p = Parameter(np.array([1.0, 2.0]))
        p.grad[:] = [0.5, -1.0]
        frozen = Parameter(np.array([5.0]), requires_grad=False)
        frozen.grad[:] = [1.0]
        opt = SGD(lr=0.1)
        opt.step([p, frozen])
        assert np.allclose(p.data, [0.95, 2.1])
        assert frozen.data[0] == 5.0
        with pytest.raises(ValueError):
            SGD(lr=-1.0)
        with pytest.raises(ValueError):
            SGD(lr=0.1, momentum=-1.0)
        with pytest.raises(ValueError):
            SGD(lr=0.1, momentum=0.0, nesterov=True)
        with pytest.raises(ValueError):
            SGD(lr=0.1, momentum=0.5, nesterov=True, dampening=0.1)

    def test_sgd_momentum_and_nesterov(self):
        p = Parameter(np.array([0.0]))
        opt = SGD(lr=0.1, momentum=0.9)
        for g in (1.0, 1.0):
            p.grad[:] = g
            opt.step(p)
        # step1: buf = 1 → p = -0.1; step2: buf = 0.9*1 + 1 = 1.9 → p = -0.29
        assert p.data[0] == pytest.approx(-0.29)

        q = Parameter(np.array([0.0]))
        nesterov = SGD(lr=0.1, momentum=0.9, nesterov=True)
        q.grad[:] = 1.0
        nesterov.step(q)
        # buf = 1, update = g + m*buf = 1.9
        assert q.data[0] == pytest.approx(-0.19)

        r = Parameter(np.array([0.0]))
        damp = SGD(lr=0.1, momentum=0.5, dampening=0.5)
        for _ in range(2):
            r.grad[:] = 2.0
            damp.step(r)
        # step1: buf = 2, p=-0.2; step2: buf = 0.5*2 + 0.5*2 = 2, p=-0.4
        assert r.data[0] == pytest.approx(-0.4)

    def test_sgd_weight_decay_only_on_decay_parameters(self):
        w = Parameter(np.array([1.0]), decay=True)
        b = Parameter(np.array([1.0]), decay=False)
        w.grad[:] = 0.0
        b.grad[:] = 0.0
        opt = SGD(lr=0.1, weight_decay=0.5)
        opt.step([w, b])
        # grad_eff = 0 + 0.5 * 1.0 = 0.5 → w = 1 - 0.05 = 0.95; b unchanged
        assert w.data[0] == pytest.approx(0.95)
        assert b.data[0] == pytest.approx(1.0)
        w2 = Parameter(np.array([1.0]), decay=False)
        w2.grad[:] = 0.5
        opt.step([w2])
        assert w2.data[0] == pytest.approx(0.95)

    def test_adam_first_and_second_step(self):
        p = Parameter(np.array([1.0, -2.0]), name="p")
        p.grad[:] = [0.1, -0.2]
        opt = Adam(lr=0.01)
        opt.step(p)
        # First step: m_hat = g, v_hat = g^2, update ≈ sign(g)
        assert np.allclose(p.data, [0.99, -1.99], atol=1e-6)
        assert opt.state["p"]["step"] == 1
        assert opt.state["p"]["exp_avg"].shape == (2,)
        # Zero gradient still decays moments but should not move exactly like sign.
        p.grad[:] = 0.0
        opt.step(p)
        assert opt.state["p"]["step"] == 2
        assert np.all(np.isfinite(p.data))

    def test_adam_matches_manual_math(self):
        p = Parameter(np.array([1.0]), name="p")
        opt = Adam(lr=0.1, betas=(0.9, 0.999), eps=1e-8, amsgrad=True)
        p.grad[:] = 2.0
        opt.step(p)
        expected = 1.0 - 0.1 * (2.0 / (2.0 + 1e-8))
        assert p.data[0] == pytest.approx(expected)
        assert "max_exp_avg_sq" in opt.state["p"]
        with pytest.raises(ValueError):
            Adam(betas=(1.0, 0.999))
        with pytest.raises(ValueError):
            Adam(eps=0.0)
        with pytest.raises(ValueError):
            Adam(betas=(0.9,))

    def test_adamw_decoupled_weight_decay(self):
        w = Parameter(np.array([1.0]))
        b = Parameter(np.array([1.0]), decay=False)
        w.grad[:] = 0.0
        b.grad[:] = 0.0
        opt = AdamW(lr=0.1, weight_decay=0.5)
        opt.step([w, b])
        # Decoupled weight decay: w *= 1 - lr*wd = 0.95; grad is zero so no Adam update.
        assert w.data[0] == pytest.approx(0.95)
        assert b.data[0] == pytest.approx(1.0)
        assert opt.get_config()["weight_decay"] == 0.5
        # Adam (coupled) with zero grad gives the same 0.95 for this case but
        # the state differs: coupled adds wd*w into the gradient used by Adam.
        w2 = Parameter(np.array([1.0]))
        w2.grad[:] = 0.0
        Adam(lr=0.1, weight_decay=0.5).step([w2])
        assert w2.data[0] == pytest.approx(0.9)

    def test_rmsprop_steps(self):
        p = Parameter(np.array([1.0]))
        p.grad[:] = 1.0
        opt = RMSProp(lr=0.1, alpha=0.9)
        opt.step(p)
        expected = 1.0 - 0.1 * (1.0 / (np.sqrt(0.1) + 1e-8))
        assert p.data[0] == pytest.approx(expected)
        p.grad[:] = 1.0
        opt.step(p)
        sq = 0.9 * 0.1 + 0.1 * 1.0
        expected2 = expected - 0.1 * (1.0 / (np.sqrt(sq) + 1e-8))
        assert p.data[0] == pytest.approx(expected2)

        c = Parameter(np.array([1.0]), name="c")
        c.grad[:] = 1.0
        centered = RMSProp(lr=0.1, centered=True, momentum=0.5)
        centered.step(c)
        assert np.isfinite(c.data[0]) and "grad_avg" in centered.state["c"]
        assert "momentum_buffer" in centered.state["c"]
        with pytest.raises(ValueError):
            RMSProp(alpha=1.0)
        with pytest.raises(ValueError):
            RMSProp(eps=0.0)
        with pytest.raises(ValueError):
            RMSProp(momentum=-0.1)

    def test_parameter_name_stability_within_module(self):
        from numpyforge import Dense, Sequential

        model = Sequential([Dense(2, 2, seed=0), Dense(2, 1, seed=1)])
        opt = Adam(lr=0.01)
        for p in model.parameters():
            p.grad[:] = 1.0
        opt.step(model)
        assert set(opt.state) == {"layers.0.W", "layers.0.b", "layers.1.W", "layers.1.b"}
        # Another optimiser for the same module uses the same names.
        opt2 = SGD(lr=0.1)
        opt2.step(model)
        assert set(opt2.state) == set(opt.state)

    def test_state_dict_roundtrip_continues_trajectory(self):
        p = Parameter(np.array([1.5, -0.5]), name="p")
        opt = Adam(lr=0.05)
        p.grad[:] = [0.3, -0.7]
        opt.step(p)
        saved = opt.state_dict()
        snapshot = p.data.copy()
        p.grad[:] = [0.1, 0.2]
        opt.step(p)
        after = p.data.copy()

        q = Parameter(np.array(snapshot.copy()), name="p")
        restored = Adam(lr=0.99)
        restored.load_state_dict(saved)
        assert restored.lr == 0.05
        q.grad[:] = [0.1, 0.2]
        restored.step(q)
        assert np.array_equal(q.data, after)
        # Saved state is a copy, not an alias.
        assert saved["state"]["p"]["exp_avg"] is not opt.state_dict()["state"]["p"]["exp_avg"]

        with pytest.raises(ValueError):
            restored.load_state_dict({"lr": 0.1})
        with pytest.raises(TypeError):
            opt.step(123)

    def test_zero_grad(self):
        from numpyforge import Dense, Sequential

        model = Sequential([Dense(2, 2, seed=0)])
        for p in model.parameters():
            p.grad[:] = 1.0
        Adam().zero_grad(model)
        assert all(np.all(p.grad == 0.0) for p in model.parameters())

    def test_optimizer_registry(self):
        assert isinstance(get_optimizer("sgd"), SGD)
        assert isinstance(get_optimizer("Adam"), Adam)
        assert isinstance(get_optimizer("AdamW"), AdamW)
        assert isinstance(get_optimizer("rmsprop"), RMSProp)
        assert isinstance(get_optimizer("rms_prop"), RMSProp)
        opt = SGD(lr=0.2)
        assert resolve_optimizer(opt) is opt
        assert {"sgd", "adam", "adamw", "rmsprop"} <= set(list_optimizers())
        with pytest.raises(ValueError):
            get_optimizer("nope")
        with pytest.raises(TypeError):
            get_optimizer(1)
        with pytest.raises(TypeError):
            resolve_optimizer(1.0)

        class Custom(SGD):
            pass

        register_optimizer("custom", Custom)
        assert isinstance(get_optimizer("custom"), Custom)


class TestGradientClipping:
    def test_clip_grad_norm_scales_all(self):
        p1 = Parameter(np.array([3.0, 4.0]))
        p2 = Parameter(np.array([0.0]))
        p1.grad[:] = [3.0, 4.0]
        p2.grad[:] = [0.0]
        total = clip_grad_norm_([p1, p2], 1.0)
        assert total == pytest.approx(5.0)
        assert np.linalg.norm(p1.grad) == pytest.approx(1.0, abs=1e-6)
        # Below threshold: unchanged.
        p1.grad[:] = [0.3, 0.4]
        assert clip_grad_norm_([p1], 1.0) == pytest.approx(0.5)
        assert np.allclose(p1.grad, [0.3, 0.4])

    def test_clip_grad_value_and_norms(self):
        p = Parameter(np.array([-2.0, 0.5, 3.0]))
        p.grad[:] = [-2.0, 0.5, 3.0]
        assert compute_grad_norm([p], 2.0) == pytest.approx(np.sqrt(4 + 0.25 + 9))
        assert compute_grad_norm([p], 1.0) == pytest.approx(5.5)
        assert compute_grad_norm([p], np.inf) == pytest.approx(3.0)
        clip_grad_value_([p], 1.0)
        assert np.allclose(p.grad, [-1.0, 0.5, 1.0])
        with pytest.raises(ValueError):
            clip_grad_norm_([p], 0.0)
        with pytest.raises(ValueError):
            clip_grad_norm_([p], float("inf"))
        with pytest.raises(ValueError):
            clip_grad_value_([p], -1.0)
        assert compute_grad_norm([], 2.0) == 0.0

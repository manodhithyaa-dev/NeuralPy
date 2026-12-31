"""Regression tests for benchmark-driven fast paths.

These tests compare the optimized implementations against straightforward
reference formulations, explicitly exercising the chunked/cache-blocked paths
that only activate above their size thresholds.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import neuralpy as nf
from neuralpy import Dense, GELU, Tanh
from neuralpy.core.operations import log_softmax, sigmoid
from neuralpy.moe import group_assignments
from neuralpy.training import BinaryAccuracy, compute_metrics


def _manual_evaluation(model, X, y, batch_size, metrics):
    """Reference full-prediction evaluation matching evaluate_predictions math."""
    n = len(X)
    bs = batch_size or n
    modes = [(m, m.training) for m in model.modules()]
    model.eval()
    try:
        outputs = []
        data_total = 0.0
        aux_total = 0.0
        for start in range(0, n, bs):
            xb = X[start : start + bs]
            yb = y[start : start + bs]
            pred = model.forward(xb, training=False)
            loss_value, _ = model.compute_loss(pred, yb)
            data_total += float(loss_value) * len(xb)
            aux_total += float(model.total_auxiliary_loss()) * len(xb)
            outputs.append(np.asarray(pred))
    finally:
        for m, mode in modes:
            object.__setattr__(m, "_training", mode)
    y_pred = np.concatenate(outputs, axis=0) if len(outputs) > 1 else outputs[0]
    data_loss = data_total / n
    aux_loss = aux_total / n
    reg = float(model.regularization_loss(add_grads=False))
    result = {"loss": float(data_loss + aux_loss + reg), "data_loss": float(data_loss), "aux_loss": float(aux_loss)}
    result.update(compute_metrics(y, y_pred, model.loss_fn, metrics))
    return result


class TestStreamingEvaluation:
    def test_cross_entropy_metrics_match_full_prediction_reference(self):
        rng = np.random.default_rng(4)
        X = rng.normal(size=(53, 7))
        y = rng.integers(0, 5, size=53)
        model = nf.MLP(
            7,
            5,
            hidden_dims=(11, 6),
            activation="relu",
            loss="cross_entropy",
            optimizer="adam",
            l2=0.01,
            metrics=None,
            seed=2,
        )
        model.train()
        saved_grads = [p.grad.copy() for p in model.parameters()]
        for metrics in (None, ["accuracy"], ["accuracy", "acc", "accuracy"]):
            for batch_size in (1, 8, 64, None):
                got = model.evaluate(X, y, batch_size=batch_size, return_metrics=True, metrics=metrics)
                expected = _manual_evaluation(model, X, y, batch_size, metrics)
                assert set(got) == set(expected)
                for key in expected:
                    assert got[key] == pytest.approx(expected[key], rel=1e-12, abs=1e-12), (metrics, batch_size, key)
                assert got["loss"] == pytest.approx(got["data_loss"] + got["aux_loss"] + float(model.regularization_loss()))
        assert all(p.training for p in model.modules())
        for p, before in zip(model.parameters(), saved_grads):
            np.testing.assert_array_equal(p.grad, before)

    def test_binary_accuracy_threshold_and_duplicates_match_full_reference(self):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(37, 4))
        y = rng.integers(0, 2, size=37).astype(float)
        model = nf.Sequential([Dense(4, 1, seed=1)])
        model.compile(optimizer=nf.SGD(lr=0.01), loss=nf.BinaryCrossEntropy(), metrics=["binary_accuracy"])
        metrics = ["binary_accuracy", BinaryAccuracy(0.8), "bin_acc"]
        for batch_size in (1, 6, 40, None):
            got = model.evaluate(X, y, batch_size=batch_size, return_metrics=True, metrics=metrics)
            expected = _manual_evaluation(model, X, y, batch_size, metrics)
            assert list(got) == list(expected)
            for key in expected:
                assert got[key] == pytest.approx(expected[key], rel=1e-12, abs=1e-12), (batch_size, key)

    def test_streaming_path_does_not_concat_predictions_or_call_full_metrics(self, monkeypatch):
        import neuralpy.training.metrics as metrics_mod

        rng = np.random.default_rng(6)
        X = rng.normal(size=(23, 5))
        y = rng.integers(0, 3, size=23)
        model = nf.MLP(5, 3, hidden_dims=(7,), loss="cross_entropy", optimizer="adam", metrics=["accuracy"], seed=0)

        def unexpected(*args, **kwargs):
            raise AssertionError("streaming evaluation should not materialise full predictions")

        monkeypatch.setattr(metrics_mod.np, "concatenate", unexpected)
        monkeypatch.setattr(metrics_mod, "compute_metrics", unexpected)
        result = model.evaluate(X, y, batch_size=5, return_metrics=True)
        assert set(result) == {"loss", "data_loss", "aux_loss", "accuracy"}
        loss_only = model.evaluate(X, y, batch_size=5, return_metrics=False)
        assert isinstance(loss_only, float)
        assert loss_only == pytest.approx(result["loss"], rel=1e-12, abs=1e-12)

    def test_custom_and_regression_metrics_use_full_prediction_fallback(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(29, 6))
        y = rng.normal(size=(29, 2))
        model = nf.MLP(6, 2, hidden_dims=(9,), loss="mse", optimizer="sgd", seed=1)
        seen = []

        def full_metric(y_true, y_pred, loss_fn=None):
            seen.append((y_true.shape, y_pred.shape))
            return float(np.mean(np.abs(y_pred - y_true)))

        result = model.evaluate(X, y, batch_size=4, return_metrics=True, metrics=[full_metric, "mse"])
        assert seen == [((29, 2), (29, 2))]
        seen.clear()
        expected = _manual_evaluation(model, X, y, 4, [full_metric, "mse"])
        assert seen == [((29, 2), (29, 2))]
        assert set(result) == set(expected)
        for key in expected:
            assert result[key] == pytest.approx(expected[key], rel=1e-12, abs=1e-12)


class TestActivationChunkPaths:
    @pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
    def test_tanh_chunked_backward_matches_reference(self, dtype):
        rng = np.random.default_rng(8)
        x = rng.normal(scale=4, size=(300, 300)).astype(dtype)
        x.reshape(-1)[:5] = [np.nan, np.inf, -np.inf, 0.0, -0.0]
        grad = rng.normal(size=x.shape).astype(dtype)
        layer = Tanh()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = layer(x)
            got = layer.backward(grad)
            expected = grad * (1.0 - out ** 2)
        assert got.dtype == expected.dtype and got.shape == x.shape
        np.testing.assert_allclose(got, expected, rtol=0.0, atol=0.0, equal_nan=True)

    @pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
    def test_gelu_chunked_forward_and_backward_match_reference(self, dtype):
        rng = np.random.default_rng(9)
        x = rng.normal(scale=3, size=(400, 400)).astype(dtype)
        x.reshape(-1)[:5] = [np.nan, np.inf, -np.inf, 0.0, -0.0]
        grad = rng.normal(size=x.shape).astype(dtype)
        layer = GELU()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = layer(x)
            tanh_u = layer.tanh_u
            got_grad = layer.backward(grad)
            raw = x + GELU._A * x ** 3
            u = GELU._C * raw
            expected_tanh = np.tanh(u)
            expected_out = 0.5 * x * (1.0 + expected_tanh)
            du_dx = GELU._C * (1.0 + 3.0 * GELU._A * x ** 2)
            dy_dx = 0.5 * (1.0 + expected_tanh) + 0.5 * x * (1.0 - expected_tanh ** 2) * du_dx
            expected_grad = grad * dy_dx
        assert out.dtype == expected_out.dtype and out.shape == x.shape
        assert tanh_u.dtype == expected_tanh.dtype
        assert got_grad.dtype == expected_grad.dtype
        np.testing.assert_allclose(out, expected_out, rtol=0.0, atol=0.0, equal_nan=True)
        np.testing.assert_allclose(tanh_u, expected_tanh, rtol=0.0, atol=0.0, equal_nan=True)
        np.testing.assert_allclose(got_grad, expected_grad, rtol=0.0, atol=0.0, equal_nan=True)


class TestLossFastPaths:
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_regression_losses_match_reference_formulas(self, dtype):
        rng = np.random.default_rng(10)
        p = rng.normal(scale=2.0, size=(67, 43)).astype(dtype)
        y = rng.normal(scale=2.0, size=p.shape).astype(dtype)
        p.reshape(-1)[:4] = [np.nan, np.inf, -np.inf, -0.0]
        y.reshape(-1)[1:5] = [0.0, 0.0, 0.0, 0.0]

        diff = p - y
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref_mse_loss = float(np.mean(diff ** 2))
            ref_mse_grad = 2.0 * diff / diff.size
            ref_mae_loss = float(np.mean(np.abs(diff)))
            ref_mae_grad = np.sign(diff) / diff.size
            delta = 0.75
            abs_d = np.abs(diff)
            quad = abs_d <= delta
            ref_hub_loss = float(np.mean(np.where(quad, 0.5 * diff ** 2, delta * (abs_d - 0.5 * delta))))
            ref_hub_grad = np.where(quad, diff, delta * np.sign(diff)) / diff.size

            for loss, ref_loss, ref_grad in (
                (nf.MSE(), ref_mse_loss, ref_mse_grad),
                (nf.MAE(), ref_mae_loss, ref_mae_grad),
                (nf.Huber(delta), ref_hub_loss, ref_hub_grad),
            ):
                got_loss, got_grad = loss(p, y)
                np.testing.assert_allclose(got_loss, ref_loss, rtol=0.0, atol=0.0, equal_nan=True)
                assert got_grad.dtype == ref_grad.dtype
                np.testing.assert_allclose(got_grad, ref_grad, rtol=0.0, atol=0.0, equal_nan=True)

    @pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
    @pytest.mark.parametrize("shape", [(9, 7), (300, 300)])
    def test_binary_cross_entropy_chunk_and_small_paths_match_reference(self, dtype, shape):
        rng = np.random.default_rng(11)
        z = rng.normal(scale=5.0, size=shape).astype(dtype)
        t = rng.random(shape).astype(dtype)
        if shape == (9, 7):
            z[0, :5] = [np.nan, np.inf, -np.inf, 0.0, -0.0]
            t[0, :5] = [0.5, 1.0, 0.0, 0.5, 0.5]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got_loss, got_grad = nf.BinaryCrossEntropy()(z, t)
            terms = np.logaddexp(0.0, z)
            terms -= t * z
            ref_loss = float(np.mean(terms))
            ref_grad = sigmoid(z)
            ref_grad -= t
            ref_grad /= z.size
        assert got_grad.dtype == ref_grad.dtype
        # The chunked path accumulates the scalar loss in float64, which can
        # differ from full-array low-precision summation by about one float16
        # ulp (while being at least as accurate); gradients are identical.
        if dtype == np.float16:
            np.testing.assert_allclose(got_loss, ref_loss, rtol=1e-3, atol=2e-3, equal_nan=True)
        else:
            np.testing.assert_allclose(got_loss, ref_loss, rtol=2e-6, atol=2e-7, equal_nan=True)
        np.testing.assert_allclose(got_grad, ref_grad, rtol=0.0, atol=0.0, equal_nan=True)

    @pytest.mark.parametrize("dtype,batch,classes", [(np.float32, 120, 6000), (np.float64, 30, 600)])
    def test_cross_entropy_integer_fast_path_matches_dense_reference(self, dtype, batch, classes):
        rng = np.random.default_rng(12)
        z = rng.normal(scale=2.0, size=(batch, classes)).astype(dtype)
        labels = rng.integers(0, classes, size=batch)
        weights = rng.random(classes)
        configs = [
            ("plain", {}),
            ("smooth", {"label_smoothing": 0.2}),
            ("weights", {"class_weights": weights}),
            ("ignore", {"ignore_index": -100}),
            ("smooth_weights_ignore", {"label_smoothing": 0.15, "class_weights": weights, "ignore_index": -100}),
        ]
        for name, kwargs in configs:
            y = labels.copy()
            if kwargs.get("ignore_index") is not None:
                y[::4] = kwargs["ignore_index"]
            loss = nf.CrossEntropy(**kwargs)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                got_loss, got_grad = loss(z, y)

            valid = np.ones(batch, dtype=bool)
            if loss.ignore_index is not None:
                valid = y != loss.ignore_index
            safe = np.where(valid, y, 0)
            eps = loss.label_smoothing
            targets = np.zeros((batch, classes), dtype=np.float64)
            targets[np.arange(batch), safe] = 1.0
            if eps > 0.0:
                targets = (1.0 - eps) * targets + eps / classes
            targets[~valid] = 0.0
            log_p = log_softmax(z, axis=1)
            probs = np.exp(log_p)
            per_sample = -np.sum(targets * log_p, axis=1)
            if loss.class_weights is not None:
                sample_w = loss.class_weights[safe]
                sample_w = np.where(valid, sample_w, 0.0)
            else:
                sample_w = valid.astype(np.float64)
            denom = float(sample_w.sum())
            ref_loss = float(np.sum(sample_w * per_sample) / denom)
            ref_grad = (probs - targets) * sample_w[:, None] / denom
            assert got_grad.shape == ref_grad.shape and got_grad.dtype == ref_grad.dtype, name
            np.testing.assert_allclose(got_loss, ref_loss, rtol=2e-5, atol=2e-6, equal_nan=True)
            np.testing.assert_allclose(got_grad, ref_grad, rtol=2e-4, atol=1e-7, equal_nan=True)


class TestDenseFastPaths:
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("layout", ["c", "fortran", "slice"])
    def test_forward_and_backward_match_reference_in_zero_and_accumulated_grad(self, dtype, layout):
        rng = np.random.default_rng(13)
        n_in, n_out = 11, 7
        X = rng.normal(size=(9, n_in)).astype(dtype)
        if layout == "fortran":
            X = np.asfortranarray(X)
        elif layout == "slice":
            X = rng.normal(size=(9, n_in * 2)).astype(dtype)[:, ::2]
        grad_base = rng.normal(size=(9, n_out)).astype(dtype)
        grad = grad_base.T.copy().T if layout == "fortran" else grad_base

        layer = Dense(n_in, n_out, seed=3)
        if dtype == np.float32:
            # Recreate the parameters so both data and gradient storage are
            # float32; this also exercises the direct matmul-out path there.
            layer.W = nf.Parameter(layer.W.data.astype(np.float32), name="W", decay=True)
            layer.b = nf.Parameter(layer.b.data.astype(np.float32), name="b", decay=False)
        W = layer.W.data.copy()
        b = layer.b.data.copy()
        x2d = X.reshape(-1, n_in)
        g2d = grad.reshape(-1, n_out)
        expected_out = x2d @ W + b
        expected_dx = g2d @ W.T
        expected_dW = x2d.T @ g2d
        expected_db = g2d.sum(axis=0)

        # ``np.dot`` and ``@`` may select different BLAS layouts for
        # non-contiguous views, so compare with dtype-appropriate tolerances.
        rtol, atol = (1e-5, 1e-6) if dtype is np.float32 else (1e-12, 1e-12)
        layer.zero_grad()
        got_out = layer.forward(X, training=True)
        got_dx = layer.backward(grad)
        assert got_out.dtype == expected_out.dtype and got_dx.dtype == expected_dx.dtype
        np.testing.assert_allclose(got_out, expected_out.reshape(9, n_out), rtol=rtol, atol=atol)
        np.testing.assert_allclose(got_dx, expected_dx.reshape(9, n_in), rtol=rtol, atol=atol)
        np.testing.assert_allclose(layer.W.grad, expected_dW, rtol=rtol, atol=atol)
        np.testing.assert_allclose(layer.b.grad, expected_db, rtol=rtol, atol=atol)

        # Non-zero existing grad takes the accumulation fallback.
        prior = rng.normal(size=(n_in, n_out)).astype(dtype)
        layer.W.grad[...] = prior
        layer.b.grad[...] = 0.0
        layer.forward(X, training=True)
        layer.backward(grad)
        np.testing.assert_allclose(layer.W.grad, prior + expected_dW, rtol=rtol, atol=atol)
        np.testing.assert_allclose(layer.b.grad, expected_db, rtol=rtol, atol=atol)

    def test_dense_mixed_bias_dtype_preserves_promotion(self):
        rng = np.random.default_rng(14)
        layer = Dense(4, 3, seed=0)
        layer.W.data = layer.W.data.astype(np.float32)
        layer.b.data = layer.b.data.astype(np.float32)
        X = rng.normal(size=(5, 4)).astype(np.float64)
        got = layer.forward(X, training=True)
        expected = X @ layer.W.data.astype(np.float64) + layer.b.data.astype(np.float64)
        assert got.dtype == np.float64
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)


# --------------------------------------------------------- optimizer references
def _ref_sgd(p, g, state, lr, momentum, dampening, nesterov):
    if momentum != 0.0:
        buf = state.get("momentum_buffer")
        if buf is None:
            buf = g.copy()
        else:
            buf = buf * momentum + (1.0 - dampening) * g
        state["momentum_buffer"] = buf
        update = g + momentum * buf if nesterov else buf
    else:
        update = g
    return p - lr * update


def _ref_adam(p, g, state, lr, betas, eps, amsgrad, decay_factor, weight_decay):
    beta1, beta2 = betas
    step = state.get("step", 0) + 1
    state["step"] = step
    m = state.get("exp_avg")
    v = state.get("exp_avg_sq")
    if m is None:
        m = np.zeros_like(p)
        v = np.zeros_like(p)
    m = m * beta1 + (1.0 - beta1) * g
    v = v * beta2 + (1.0 - beta2) * g * g
    bias1 = 1.0 - beta1 ** step
    bias2 = 1.0 - beta2 ** step
    if amsgrad:
        vmax = state.get("max_exp_avg_sq")
        vmax = v.copy() if vmax is None else np.maximum(vmax, v)
        denom = np.sqrt(vmax) / np.sqrt(bias2) + eps
    else:
        denom = np.sqrt(v) / np.sqrt(bias2) + eps
    update = (m / bias1) / denom
    state["exp_avg"] = m
    state["exp_avg_sq"] = v
    if amsgrad:
        state["max_exp_avg_sq"] = vmax
    if weight_decay > 0.0:
        p = p * decay_factor
    return p - lr * update


def _ref_rmsprop(p, g, state, lr, alpha, eps, centered, momentum):
    sq = state.get("square_avg")
    if sq is None:
        sq = np.zeros_like(p)
    sq = sq * alpha + (1.0 - alpha) * g * g
    state["square_avg"] = sq
    if centered:
        ga = state.get("grad_avg")
        if ga is None:
            ga = np.zeros_like(p)
        ga = ga * alpha + (1.0 - alpha) * g
        state["grad_avg"] = ga
        denom = np.sqrt(np.maximum(sq - ga * ga, 0.0)) + eps
    else:
        denom = np.sqrt(sq) + eps
    update = g / denom
    if momentum > 0.0:
        buf = state.get("momentum_buffer")
        if buf is None:
            buf = np.zeros_like(p)
        buf = buf * momentum + update
        state["momentum_buffer"] = buf
        update = buf
    return p - lr * update


class TestOptimizerChunkedPaths:
    @pytest.mark.parametrize(
        "name,factory,kind,seed",
        [
            ("sgd", lambda: nf.SGD(lr=0.13), "sgd", 0),
            ("sgd_momentum", lambda: nf.SGD(lr=0.13, momentum=0.8), "sgd", 1),
            ("sgd_nesterov_lr1", lambda: nf.SGD(lr=1.0, momentum=0.8, nesterov=True), "sgd", 2),
            ("rmsprop", lambda: nf.RMSProp(lr=0.03), "rms", 3),
            ("rmsprop_centered_momentum", lambda: nf.RMSProp(lr=0.03, centered=True, momentum=0.7), "rms", 4),
            ("adam", lambda: nf.Adam(lr=0.01), "adam", 5),
            ("adam_amsgrad", lambda: nf.Adam(lr=0.01, amsgrad=True), "adam", 6),
            ("adamw", lambda: nf.AdamW(lr=0.01, weight_decay=0.1), "adamw", 7),
        ],
    )
    def test_chunked_optimizer_matches_reference_trajectory(self, name, factory, kind, seed):
        rng = np.random.default_rng(seed)
        # 144,000 elements is above the 131,072-element float64 chunk threshold.
        shape = (320, 450)
        opt = factory()
        param = nf.Parameter(rng.normal(size=shape), name="p", decay=True)
        p_ref = param.data.copy()
        ref_state = {}
        grads = [rng.normal(size=shape) for _ in range(4)]
        for step, g in enumerate(grads):
            param.grad[...] = g
            opt.step(param)
            if kind == "sgd":
                p_ref = _ref_sgd(
                    p_ref,
                    g,
                    ref_state,
                    opt.lr,
                    getattr(opt, "momentum", 0.0),
                    getattr(opt, "dampening", 0.0),
                    getattr(opt, "nesterov", False),
                )
            elif kind == "rms":
                p_ref = _ref_rmsprop(
                    p_ref,
                    g,
                    ref_state,
                    opt.lr,
                    opt.alpha,
                    opt.eps,
                    opt.centered,
                    opt.momentum,
                )
            else:
                decay_factor = 1.0
                weight_decay = opt.weight_decay
                if kind == "adamw" and weight_decay > 0.0 and param.decay:
                    decay_factor = 1.0 - opt.lr * weight_decay
                else:
                    weight_decay = 0.0
                p_ref = _ref_adam(
                    p_ref,
                    g,
                    ref_state,
                    opt.lr,
                    opt.betas,
                    opt.eps,
                    opt.amsgrad,
                    decay_factor,
                    weight_decay,
                )
            np.testing.assert_allclose(param.data, p_ref, rtol=2e-10, atol=2e-12, err_msg=f"{name} step {step}")
            if kind == "adam" and opt.amsgrad and step == 0:
                # On the first AMSGrad step the maximum state must start from
                # the current squared average, not stay at zero.
                state = opt.state["p"]
                np.testing.assert_array_equal(state["max_exp_avg_sq"], state["exp_avg_sq"])

    @pytest.mark.parametrize(
        "name,factory,kind,seed",
        [
            ("sgd_momentum", lambda: nf.SGD(lr=0.13, momentum=0.8), "sgd", 10),
            ("rmsprop_centered", lambda: nf.RMSProp(lr=0.03, centered=True, momentum=0.7), "rms", 11),
            ("adam", lambda: nf.Adam(lr=0.01), "adam", 12),
            ("adamw_amsgrad", lambda: nf.AdamW(lr=0.01, amsgrad=True, weight_decay=0.1), "adamw", 13),
        ],
    )
    def test_chunked_optimizer_float32_matches_reference_trajectory(self, name, factory, kind, seed):
        rng = np.random.default_rng(seed)
        # 265,000 elements is above the 262,144-element float32 chunk threshold.
        shape = (530, 500)
        opt = factory()
        param = nf.Parameter(rng.normal(size=shape).astype(np.float32), name="p", decay=True)
        p_ref = param.data.astype(np.float32).copy()
        ref_state = {}
        grads = [rng.normal(size=shape).astype(np.float32) for _ in range(3)]
        for step, g in enumerate(grads):
            param.grad[...] = g
            opt.step(param)
            if kind == "sgd":
                p_ref = _ref_sgd(p_ref, g, ref_state, opt.lr, opt.momentum, 0.0, False)
            elif kind == "rms":
                p_ref = _ref_rmsprop(p_ref, g, ref_state, opt.lr, opt.alpha, opt.eps, opt.centered, opt.momentum)
            else:
                decay_factor = 1.0
                weight_decay = opt.weight_decay
                if kind == "adamw" and weight_decay > 0.0 and param.decay:
                    decay_factor = 1.0 - opt.lr * weight_decay
                else:
                    weight_decay = 0.0
                p_ref = _ref_adam(
                    p_ref, g, ref_state, opt.lr, opt.betas, opt.eps, opt.amsgrad, decay_factor, weight_decay
                )
            np.testing.assert_allclose(param.data, p_ref, rtol=2e-4, atol=5e-7, err_msg=f"{name} step {step}")


class TestMoEGroupAssignments:
    @pytest.mark.parametrize("num_experts", [1, 3, 7])
    @pytest.mark.parametrize("dtype", [np.int64, np.float64])
    def test_group_assignments_match_reference_scan(self, num_experts, dtype):
        rng = np.random.default_rng(15)
        idx = rng.integers(0, num_experts, size=(257, 3)).astype(dtype)
        expected = []
        for expert_id in range(num_experts):
            tokens, slots = np.nonzero(idx == expert_id)
            if tokens.size:
                expected.append((expert_id, tokens.astype(np.intp), slots.astype(np.intp)))
        got = group_assignments(idx, num_experts)
        assert len(got) == len(expected)
        for (e1, t1, s1), (e2, t2, s2) in zip(got, expected):
            assert e1 == e2
            np.testing.assert_array_equal(t1, t2)
            np.testing.assert_array_equal(s1, s2)
            assert t1.dtype == np.intp and s1.dtype == np.intp

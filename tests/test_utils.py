"""Tests for utility modules: validation, RNG, logging, init, ops, gradients,
pruning and quantization."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from numpyforge import (
    Adam,
    BatchNorm,
    Dense,
    Dropout,
    Embedding,
    MLP,
    Module,
    Sequential,
    SGD,
    Tanh,
)
from numpyforge.core import (
    col2im,
    compute_fans,
    constant,
    conv2d_backward,
    conv2d_forward,
    conv_output_size,
    format_grad_check,
    grad_check_layer,
    grad_check_model,
    he_normal,
    he_uniform,
    im2col,
    initialize_weights,
    lecun_normal,
    lecun_uniform,
    log_softmax,
    normal,
    numerical_gradient,
    one_hot,
    ones,
    orthogonal,
    resolve_init_name,
    sigmoid,
    softmax,
    uniform,
    xavier_normal,
    xavier_uniform,
    zeros,
)
from numpyforge.core.parameter import Parameter as CoreParameter
from numpyforge.core.serialization import load_model, save_model
from numpyforge.utils import (
    apply_pruning,
    check_array,
    check_finite,
    check_int,
    check_positive_int,
    check_probability,
    check_same_shape,
    clear_parameter_mask,
    compute_mask,
    dequantize,
    estimate_quantized_size,
    fake_quantize_parameter,
    get_global_rng,
    get_logger,
    get_rng,
    logger,
    prune_model,
    prune_parameter,
    pruning_statistics,
    quantize_model,
    quantize_tensor,
    set_log_level,
    set_parameter_mask,
    set_seed,
)

from conftest import max_array_diff


# ------------------------------------------------------------------ validation
class TestValidationHelpers:
    def test_check_positive_int(self):
        assert check_positive_int(3, "n") == 3
        assert check_positive_int(np.int64(2), "n") == 2
        assert check_positive_int(0, "n", allow_zero=True) == 0
        with pytest.raises(ValueError):
            check_positive_int(0, "n")
        with pytest.raises(ValueError):
            check_positive_int(-1, "n", allow_zero=True)
        with pytest.raises(TypeError):
            check_positive_int(1.0, "n")
        with pytest.raises(TypeError):
            check_positive_int("2", "n")
        with pytest.raises(TypeError):
            check_positive_int(True, "n")
        with pytest.raises(TypeError):
            check_positive_int(np.bool_(True), "n")

    def test_check_int(self):
        assert check_int(4, "k") == 4
        assert check_int(-7, "k") == -7
        assert check_int(np.int32(2), "k") == 2
        with pytest.raises(TypeError):
            check_int(2.0, "k")
        with pytest.raises(TypeError):
            check_int(False, "k")
        with pytest.raises(TypeError):
            check_int("3", "k")

    def test_check_probability(self):
        assert check_probability(0, "p") == 0.0
        assert check_probability(1, "p") == 1.0
        assert check_probability(0.25, "p") == pytest.approx(0.25)
        assert check_probability(np.float32(0.5), "p") == pytest.approx(0.5)
        with pytest.raises(ValueError):
            check_probability(1.0, "p", allow_one=False)
        assert check_probability(0.999, "p", allow_one=False) == pytest.approx(0.999)
        with pytest.raises(ValueError):
            check_probability(-0.1, "p")
        with pytest.raises(ValueError):
            check_probability(1.1, "p")
        with pytest.raises(ValueError):
            check_probability(np.nan, "p")
        with pytest.raises(ValueError):
            check_probability(np.inf, "p")
        with pytest.raises(TypeError):
            check_probability(True, "p")
        with pytest.raises(TypeError):
            check_probability("0.5", "p")
        with pytest.raises(TypeError):
            check_probability(np.array([0.5]), "p")

    def test_check_array(self):
        arr = check_array([[1, 2], [3, 4]], "x", ndim=2, dtype=np.float64)
        assert arr.dtype == np.float64 and arr.shape == (2, 2)
        # The default dtype=float casts everything to float64.
        ints = check_array(np.array([1, 2, 3]), "x")
        assert ints.dtype == np.float64
        assert check_array(np.array([1.0, 2.0], dtype=np.float32), "x").dtype == np.float64
        # An explicit dtype is honoured, and dtype=None preserves input dtypes.
        f32 = check_array(np.array([1.0, 2.0], dtype=np.float32), "x", dtype=np.float32)
        assert f32.dtype == np.float32
        assert check_array(np.array([1, 2]), "x", dtype=None).dtype == np.int64
        assert check_array(np.array([1.0, 2.0], dtype=np.float32), "x", dtype=None).dtype == np.float32
        with pytest.raises(TypeError):
            check_array(np.array([{"a": 1}], dtype=object), "x")
        with pytest.raises(TypeError):
            check_array([[{"a": 1}]], "x", dtype=np.float64)
        with pytest.raises(ValueError):
            check_array(np.array(1.0), "x")
        with pytest.raises(ValueError):
            check_array(np.ones((2, 2)), "x", ndim=1)
        assert check_array(np.ones((2, 2)), "x", dtype=None).shape == (2, 2)

    def test_check_same_shape_and_finite(self):
        a = np.ones((2, 3))
        assert check_same_shape(a, a.copy()) is None
        with pytest.raises(ValueError):
            check_same_shape(a, np.ones((3, 2)), "pred", "target")
        assert check_finite(np.array([1.0, -2.0])) is None
        with pytest.raises(FloatingPointError):
            check_finite(np.array([1.0, np.inf]))
        with pytest.raises(FloatingPointError):
            check_finite(np.array([1.0, np.nan]), "weights")
        with pytest.raises(FloatingPointError):
            check_finite(np.array([1.0, -np.inf]))


# ------------------------------------------------------------------ random/rng
class TestRandomAndLogging:
    def test_get_rng_is_seeded(self):
        a = get_rng(5).normal(size=4)
        b = get_rng(5).normal(size=4)
        c = get_rng(6).normal(size=4)
        assert np.array_equal(a, b) and not np.array_equal(a, c)
        assert isinstance(get_rng(), np.random.Generator)

    def test_set_seed_resets_global_generator(self):
        set_seed(123)
        first = get_global_rng().normal(size=3)
        g = get_global_rng()
        set_seed(123)
        assert get_global_rng() is not g
        assert np.array_equal(get_global_rng().normal(size=3), first)
        # Model weight initialisation without explicit seeds follows set_seed.
        set_seed(11)
        m1 = Dense(3, 2)
        set_seed(11)
        m2 = Dense(3, 2)
        assert np.array_equal(m1.W.data, m2.W.data)
        # And set_seed returns the new generator.
        gen = set_seed(7)
        assert gen is get_global_rng()

    def test_logger_helpers(self):
        assert get_logger() is logger
        assert get_logger("") is logger
        child = get_logger("training")
        assert child.name == "numpyforge.training"
        assert get_logger("numpyforge.custom").name == "numpyforge.custom"
        assert isinstance(child, logging.Logger)
        old = logger.level
        try:
            set_log_level(logging.DEBUG)
            assert logger.level == logging.DEBUG
            set_log_level("ERROR")
            assert logger.level == logging.ERROR
        finally:
            set_log_level(old)


# ---------------------------------------------------------- init & operations
class TestInitialization:
    def test_compute_fans(self):
        assert compute_fans((10, 4)) == (10, 4)
        assert compute_fans((8,)) == (8, 8)
        assert compute_fans((3, 3, 4, 8)) == (36, 72)
        assert compute_fans((3, 3, 4, 8), fan_in=5, fan_out=6) == (5, 6)
        assert compute_fans((2, 2, 1, 1)) == (4, 4)

    def test_resolve_init_name(self):
        assert resolve_init_name("he") == "he_normal"
        assert resolve_init_name("He-Normal") == "he_normal"
        assert resolve_init_name("xavier") == "xavier_normal"
        assert resolve_init_name("glorot") == "xavier_normal"
        assert resolve_init_name("kaiming") == "he_normal"
        assert resolve_init_name(" glorot_uniform ") == "xavier_uniform"
        assert resolve_init_name("lecun") == "lecun_normal"
        assert resolve_init_name("ZEROS") == "zeros"
        with pytest.raises(ValueError, match="Unknown initialization"):
            resolve_init_name("magic")
        with pytest.raises(TypeError):
            resolve_init_name(5)

    def test_known_distributions(self):
        shape = (200, 100)
        rng = np.random.default_rng(0)
        w = xavier_normal(shape, rng=rng)
        assert w.shape == shape and abs(w.std() - np.sqrt(2.0 / 300)) < 0.005
        w = xavier_uniform(shape, rng=rng, gain=2.0)
        limit = 2.0 * np.sqrt(6.0 / 300)
        assert w.max() <= limit and w.min() >= -limit and abs(w.std() - limit / np.sqrt(3)) < 0.01
        w = he_normal(shape, rng=rng)
        assert abs(w.std() - np.sqrt(2.0 / 200)) < 0.005
        w = he_uniform(shape, rng=rng, gain=0.5)
        limit = 0.5 * np.sqrt(6.0 / 200)
        assert w.max() <= limit and w.min() >= -limit
        w = lecun_normal(shape, rng=rng)
        assert abs(w.std() - np.sqrt(1.0 / 200)) < 0.004
        w = lecun_uniform(shape, rng=rng)
        limit = np.sqrt(3.0 / 200)
        assert w.max() <= limit and w.min() >= -limit
        # Explicit fan_in/fan_out override shape inference.
        assert abs(xavier_normal((60, 40), rng=rng, fan_in=100, fan_out=100).std() - 0.1) < 0.01

    def test_deterministic_and_fixed_inits(self):
        for fn in (xavier_normal, xavier_uniform, he_normal, he_uniform, lecun_normal, lecun_uniform):
            a = fn((4, 5), rng=np.random.default_rng(3))
            b = fn((4, 5), rng=np.random.default_rng(3))
            assert np.array_equal(a, b) and a.shape == (4, 5)
        assert np.array_equal(zeros((2, 3)), np.zeros((2, 3)))
        assert np.array_equal(ones((2, 3)), np.ones((2, 3)))
        assert np.array_equal(constant((2, 2), 3.5), np.full((2, 2), 3.5))
        n = normal((50, 40), rng=np.random.default_rng(0), std=0.3, mean=1.0, gain=2.0)
        assert abs(n.mean() - 1.0) < 0.05 and abs(n.std() - 0.6) < 0.02
        u = uniform((50, 40), rng=np.random.default_rng(0), limit=0.25)
        assert u.max() <= 0.25 and u.min() >= -0.25

    def test_orthogonal(self):
        rng = np.random.default_rng(1)
        # Tall matrix (rows >= cols): Gram of columns is identity (times gain^2).
        w = orthogonal((20, 8), rng=rng, gain=2.0)
        assert np.allclose(w.T @ w, 4.0 * np.eye(8), atol=1e-10)
        # Wide matrix: Gram of rows is identity.
        w2 = orthogonal((8, 20), rng=rng)
        assert np.allclose(w2 @ w2.T, np.eye(8), atol=1e-10)
        # Conv-style kernels flatten non-first axes.
        w3 = orthogonal((6, 3, 2), rng=rng)
        flat = w3.reshape(6, 6)
        assert np.allclose(flat @ flat.T, np.eye(6), atol=1e-10)
        a = orthogonal((5, 4), rng=np.random.default_rng(2))
        b = orthogonal((5, 4), rng=np.random.default_rng(2))
        assert np.array_equal(a, b)
        with pytest.raises(ValueError):
            orthogonal((5,))

    def test_initialize_weights_dispatch(self):
        rng = np.random.default_rng(0)
        for init in ("he", "he_uniform", "xavier", "xavier_uniform", "lecun", "lecun_uniform",
                     "orthogonal", "zeros", "ones", "constant", "normal", "uniform"):
            w = initialize_weights((6, 4), init=init, rng=rng)
            assert w.shape == (6, 4) and w.dtype == np.float64
        assert np.all(initialize_weights((3, 3), init="zeros") == 0.0)
        assert np.all(initialize_weights((3, 3), init="ones") == 1.0)
        assert np.all(initialize_weights((3, 3), init="constant", value=2.5) == 2.5)
        assert initialize_weights((100, 50), init="normal", scale=0.2, rng=rng).std() == pytest.approx(0.2, rel=0.05)
        assert initialize_weights((100, 50), init="uniform", scale=0.2, rng=rng).max() <= 0.2
        with pytest.raises(ValueError):
            initialize_weights((3, 3), init="invalid")


class TestOperations:
    def test_sigmoid_stable(self):
        x = np.array([-1000.0, -1.0, 0.0, 1.0, 1000.0])
        out = sigmoid(x)
        assert np.all(np.isfinite(out))
        assert out[0] == 0.0 and out[-1] == 1.0 and out[2] == 0.5
        assert np.allclose(out, 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500))), atol=1e-12)
        assert sigmoid(0) == 0.5  # scalar

    def test_softmax_and_log_softmax(self):
        x = np.array([[1000.0, 1001.0, 999.0], [-1.0, 0.0, 1.0]])
        p = softmax(x)
        assert np.all(np.isfinite(p)) and np.allclose(p.sum(axis=1), 1.0)
        ls = log_softmax(x)
        assert np.all(np.isfinite(ls))
        assert np.allclose(np.exp(ls).sum(axis=1), 1.0)
        assert np.allclose(ls, np.log(p), atol=1e-12)
        # axis argument and integer input conversion.
        cols = softmax(np.array([[1, 2], [3, 4], [5, 6]]), axis=0)
        assert cols.dtype == np.float64 and np.allclose(cols.sum(axis=0), 1.0)
        assert log_softmax(np.array([[1, 2]]), axis=1).shape == (1, 2)

    def test_one_hot(self):
        oh = one_hot(np.array([0, 2, 1]), 3)
        assert np.array_equal(oh, np.eye(3)[[0, 2, 1]])
        assert one_hot(np.array([], dtype=int), 4).shape == (0, 4)
        # Integer-valued floats are accepted; fractional ones rejected.
        assert np.array_equal(one_hot(np.array([1.0, 0.0]), 2), np.eye(2)[[1, 0]])
        with pytest.raises(TypeError):
            one_hot(np.array([0.5, 1.0]), 2)
        with pytest.raises(ValueError):
            one_hot(np.array([0, 3]), 3)
        with pytest.raises(ValueError):
            one_hot(np.array([-1, 0]), 3)
        with pytest.raises(ValueError):
            one_hot(np.zeros((2, 2), dtype=int), 2)

    def test_conv_output_size(self):
        assert conv_output_size(5, 3, stride=1, padding=0) == 3
        assert conv_output_size(5, 3, stride=1, padding=1) == 5
        assert conv_output_size(6, 3, stride=2, padding=1) == 3
        assert conv_output_size(7, 3, stride=1, padding=0, dilation=2) == 3
        with pytest.raises(ValueError):
            conv_output_size(2, 3)
        with pytest.raises(ValueError):
            conv_output_size(4, 5, stride=2)

    def test_im2col_col2im_shapes_and_adjointness(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(2, 6, 6, 3))
        kh = kw = 3
        out_h = conv_output_size(6, 3, stride=2, padding=1)
        xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
        cols = im2col(xp, kh, kw, 2, 1, out_h, out_h)
        assert cols.shape == (2, out_h, out_h, 27)
        dx_padded = col2im(cols, x.shape, kh, kw, 2, 1, 1, out_h, out_h)
        assert dx_padded.shape == xp.shape
        # col2im is the adjoint of im2col: <im2col(a), b> == <a, col2im(b)>.
        a = rng.normal(size=xp.shape)
        b = rng.normal(size=cols.shape)
        lhs = np.sum(im2col(a, kh, kw, 2, 1, out_h, out_h) * b)
        rhs = np.sum(a * col2im(b, x.shape, kh, kw, 2, 1, 1, out_h, out_h))
        assert lhs == pytest.approx(rhs, rel=1e-12)

    def test_conv2d_forward_backward_matches_naive_and_adjoint(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(1, 4, 4, 1))
        weight = rng.normal(size=(3, 3, 1, 1))
        bias = np.array([0.3])
        out, cache = conv2d_forward(x, weight, bias, stride=1, padding=0)
        assert out.shape == (1, 2, 2, 1)
        # naive reference
        expected = np.zeros((2, 2))
        for i in range(2):
            for j in range(2):
                expected[i, j] = np.sum(x[0, i : i + 3, j : j + 3, 0] * weight[:, :, 0, 0]) + 0.3
        assert np.allclose(out[0, :, :, 0], expected)
        grad = rng.normal(size=out.shape)
        dx, dw, db = conv2d_backward(grad, cache)
        assert dx.shape == x.shape and dw.shape == weight.shape and db.shape == bias.shape
        # numerical check of the full gradient
        scalar = lambda xx: float(np.sum(conv2d_forward(xx, weight, bias)[0] * grad))
        num_dx = numerical_gradient(scalar, x.copy(), eps=1e-6)
        assert np.allclose(dx, num_dx, atol=1e-6)
        assert np.allclose(db, grad.sum(axis=(0, 1, 2)))
        # grouped convolution: 4 input channels in 2 groups, 2 output channels.
        xg = rng.normal(size=(1, 4, 4, 4))
        wg = rng.normal(size=(2, 2, 2, 2))
        og, cg = conv2d_forward(xg, wg, groups=2, stride=2)
        assert og.shape == (1, 2, 2, 2)
        dg = rng.normal(size=og.shape)
        dxg, dwg, dbg = conv2d_backward(dg, cg)
        assert dxg.shape == xg.shape and dwg.shape == wg.shape and dbg is None
        with pytest.raises(ValueError):
            conv2d_forward(np.ones((4, 4, 4)), wg)
        with pytest.raises(ValueError):
            conv2d_forward(np.ones((1, 4, 4, 3)), wg, groups=2)
        with pytest.raises(ValueError):
            conv2d_forward(np.ones((1, 4, 4, 4)), wg, groups=0)
        with pytest.raises(ValueError):
            conv2d_backward(np.ones((1, 2, 2, 1)), cg)


# ------------------------------------------------------------- gradient checks
class _BadBackwardLayer(Module):
    """Layer whose backward is deliberately wrong, to test failure reporting."""

    def __init__(self):
        super().__init__()
        self.W = CoreParameter(np.array([[0.5, -0.2], [0.1, 0.3]]), name="W")
        self._x = None

    def forward(self, x, training=None):
        self._x = np.asarray(x, dtype=np.float64)
        return self._x @ self.W.data

    def backward(self, grad):
        self.W.grad += 2.0 * (self._x.T @ grad)  # 2x too large
        return np.asarray(grad) @ self.W.data.T


class TestGradientCheckHelpers:
    def test_numerical_gradient(self):
        x = np.array([[1.0, 2.0], [3.0, -1.0]])
        f = lambda a: np.sum(a**3)
        num = numerical_gradient(f, x.copy(), eps=1e-6)
        assert np.allclose(num, 3 * x**2, atol=1e-5)
        with pytest.raises(TypeError):
            numerical_gradient(f, np.array([1, 2]))
        with pytest.raises(ValueError):
            numerical_gradient(f, x.copy(), eps=0.0)

    def test_grad_check_layer_pass_and_failure(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(3, 2))
        good = Sequential([Dense(2, 3, seed=0), Tanh(), Dense(3, 2, seed=1)])
        # Sequential is a Module; grad_check_layer needs backward + named_parameters
        report = grad_check_layer(good, x)
        assert report["passed"] and report["failures"] == []
        assert report["num_checked"] == x.size + 2 * 3 + 3 + 3 * 2 + 2
        assert report["max_abs_error"] < 1e-6 and report["max_rel_error"] < 1e-5
        assert "PASSED" in format_grad_check(report)
        # grads are cleared and parameters untouched
        assert all(np.all(p.grad == 0.0) for p in good.parameters())

        bad = _BadBackwardLayer()
        rep_bad = grad_check_layer(bad, x)
        assert not rep_bad["passed"]
        assert rep_bad["failures"] and any(f["name"] == "W" for f in rep_bad["failures"])
        # Input gradient is correct even though parameter grads are wrong.
        assert not any(f["name"] == "input" for f in rep_bad["failures"])
        text = format_grad_check(rep_bad)
        assert "FAILED" in text and "W" in text
        # grad_output shape mismatch and bad input dtype.
        with pytest.raises(ValueError, match="grad_output shape"):
            grad_check_layer(good, x, grad_output=np.ones((2, 2)))
        with pytest.raises(TypeError):
            grad_check_layer(good, np.array([["a", "b"]]))

    def test_grad_check_layer_integer_inputs(self):
        emb = Embedding(6, 3, seed=0)
        idx = np.array([[0, 3], [5, 1]], dtype=np.int64)
        report = grad_check_layer(emb, idx)
        assert report["passed"]
        # Only parameters (6*3) are checked, not the integer input.
        assert report["num_checked"] == 18

    def test_grad_check_model(self, regression_data):
        X, y = regression_data
        model = MLP(5, 2, hidden_dims=(4,), activation="tanh", loss="mse", l2=0.01, seed=1)
        report = grad_check_model(model, X[:6], y[:6], eps=1e-6)
        assert report["passed"], format_grad_check(report)
        assert report["num_checked"] == model.count_params(trainable_only=True)
        assert all(np.all(p.grad == 0.0) for p in model.parameters())

        with pytest.raises(RuntimeError, match="compiled"):
            grad_check_model(Sequential([Dense(5, 2)]), X[:2], y[:2])
        with pytest.raises(ValueError, match="exceeding max_params"):
            grad_check_model(model, X[:2], y[:2], max_params=3)

    def test_grad_check_model_detects_wrong_gradient(self, regression_data):
        X, y = regression_data

        class Wrong(MLP):
            def backward(self, grad):
                g = super().backward(grad)
                for p in self.parameters():
                    p.grad *= 0.5
                return g

        model = Wrong(5, 2, hidden_dims=(), activation="linear", loss="mse", seed=0)
        report = grad_check_model(model, X[:4], y[:4])
        assert not report["passed"] and report["failures"]

    def test_grad_check_model_stochastic_and_batchnorm(self, classification_data):
        X, y = classification_data
        model = Sequential(
            [
                Dense(2, 6, seed=0),
                BatchNorm(6),
                Dropout(0.3),
                Dense(6, 3, seed=1),
                Tanh(),
                Dropout(0.2),
                Dense(3, 3, seed=2),
            ],
            loss="cross_entropy",
            optimizer="sgd",
        )
        model.seed(3)
        report = grad_check_model(model, X[:5], y[:5], eps=1e-6, rtol=1e-4, atol=1e-6)
        assert report["passed"], format_grad_check(report)


# ---------------------------------------------------------------------- pruning
class TestPruning:
    def test_compute_mask_unstructured(self):
        data = np.array([[0.1, -9.0, 0.2], [3.0, 0.05, -0.3]])
        mask = compute_mask(data, 0.5)
        # 6 elements -> 3 smallest magnitudes (0.05, 0.1, 0.2) removed.
        assert mask.shape == (2, 3) and mask.dtype == bool
        assert int((~mask).sum()) == 3
        assert not mask[1, 1] and not mask[0, 0] and not mask[0, 2]
        assert mask[0, 1] and mask[1, 0] and mask[1, 2]
        # Ties keep lower indices in C order.
        tie = np.array([[1.0, 1.0, 1.0, 1.0]])
        assert compute_mask(tie, 0.5).tolist() == [[False, False, True, True]]
        # amount=0 -> no pruning; rounding to zero also prunes nothing.
        assert compute_mask(data, 0.0).all()
        assert compute_mask(data, 0.01).all()
        # Works on a Parameter too.
        p = CoreParameter(data.copy())
        assert np.array_equal(compute_mask(p, 0.5), mask)
        # All but one: round(0.99*6)=6 -> everything pruned (still valid).
        assert not compute_mask(data, 0.99).any()

    def test_compute_mask_structured(self):
        data = np.array([[1.0, -5.0, 0.1], [0.0, 4.0, -0.2], [0.0, 3.0, 0.0]])
        # Prune 1 of 3 output units (columns) with smallest L2 norm.
        mask_cols = compute_mask(data, 1 / 3, dim=1)
        assert not mask_cols[:, 2].any()
        assert mask_cols[:, :2].all()
        # Prune 1 of 3 input units (rows) with smallest L2 norm -> row 2.
        mask_rows = compute_mask(data, 1 / 3, dim=0)
        assert not mask_rows[2, :].any()
        assert mask_rows[:2, :].all()
        # Negative axis aliases and explicit step.
        assert np.array_equal(compute_mask(data, 1 / 3, dim=-1), mask_cols)
        assert np.array_equal(compute_mask(data, 2 / 3, dim=0), np.array([[True] * 3, [False] * 3, [False] * 3]))
        # 4-D conv kernel: prune 25% of the 4 output filters (last axis).
        kernel = np.arange(2 * 2 * 3 * 4, dtype=float).reshape(2, 2, 3, 4)
        mk = compute_mask(kernel, 0.25, dim=3)
        assert not mk[..., 0].any() and mk[..., 1:].all()
        # 1-D parameter structured along its only axis.
        vec = np.array([0.5, -2.0, 0.1, 3.0])
        mv = compute_mask(vec, 0.5, dim=0)
        assert mv.tolist() == [False, True, False, True] and not mv.shape == (2, 2)
        mk2 = compute_mask(kernel, 0.25, dim=2)
        assert not mk2[:, :, 0, :].any()  # smallest input channel (slice 0) removed

    def test_compute_mask_validation(self):
        data = np.ones((2, 3))
        for bad_amount in (-0.1, 1.0, 1.5, np.nan, np.inf):
            with pytest.raises(ValueError):
                compute_mask(data, bad_amount)
        with pytest.raises(ValueError):
            compute_mask(data, "half")  # float('half') fails with ValueError
        with pytest.raises(TypeError):
            compute_mask(data, 0.5, method=3)
        with pytest.raises(ValueError):
            compute_mask(data, 0.5, method="random")
        assert np.allclose(compute_mask(data, 0.3, method="l1"), compute_mask(data, 0.3))
        assert np.allclose(compute_mask(data, 0.3, method="Weight-Magnitude"), compute_mask(data, 0.3))
        with pytest.raises(TypeError):
            compute_mask(data, 0.5, dim=1.0)
        with pytest.raises(TypeError):
            compute_mask(data, 0.5, dim=True)
        with pytest.raises(ValueError):
            compute_mask(data, 0.5, dim=2)
        with pytest.raises(ValueError):
            compute_mask(data, 0.5, dim=-3)
        with pytest.raises(ValueError):
            compute_mask(np.array(3.0), 0.5)

    def test_mask_attach_accumulate_clear(self):
        p = CoreParameter(np.arange(6.0).reshape(2, 3), name="W")
        with pytest.raises(TypeError):
            set_parameter_mask(np.ones((2, 3)), np.ones((2, 3), dtype=bool))
        with pytest.raises(ValueError):
            set_parameter_mask(p, np.ones((3, 2), dtype=bool))
        m1 = np.array([[True, False, True], [True, True, False]])
        ret = set_parameter_mask(p, m1)
        assert ret is not None and p.mask is not None
        assert ret is not m1  # a copy is stored
        assert np.allclose(p.data, np.array([[0, 0, 2], [3, 4, 0]]))
        # Accumulate intersects with the existing mask.
        m2 = np.array([[True, True, False], [True, False, True]])
        set_parameter_mask(p, m2, accumulate=True)
        assert np.array_equal(p.mask, m1 & m2)
        assert np.allclose(p.data, np.array([[0, 0, 0], [3, 0, 0]]))
        # accumulate=False replaces the mask.
        set_parameter_mask(p, m2, accumulate=False)
        assert np.array_equal(p.mask, m2)
        # Non-bool arrays are cast to bool.
        set_parameter_mask(p, np.ones((2, 3), dtype=int), accumulate=False)
        assert p.mask.dtype == bool and p.mask.all()
        clear_parameter_mask(p)
        assert p.mask is None
        with pytest.raises(TypeError):
            clear_parameter_mask(np.ones(2))
        # copy() clones the mask
        p2 = p.copy()
        set_parameter_mask(p2, m1)
        p3 = p2.copy()
        assert p3.mask is not p2.mask and np.array_equal(p3.mask, p2.mask)

    def test_prune_parameter_and_stats(self):
        model = MLP(4, 3, hidden_dims=(6,), loss="mse", optimizer="sgd", lr=0.01, seed=0)
        stats0 = pruning_statistics(model)
        assert stats0["masked_parameters"] == 0 and stats0["mask_sparsity"] == 0.0
        stats = apply_pruning(model, 0.5)
        assert prune_model is apply_pruning
        assert stats["pruned_parameters"] == ["layers.0.W", "layers.2.W"]
        assert stats["target_count"] == 2 and stats["amount"] == 0.5 and stats["dim"] is None
        assert stats["masked_parameters"] == 2
        assert stats["masked_elements"] == 24 // 2 + 18 // 2  # round(.5*24)+round(.5*18)
        # mask_sparsity is relative to the parameters that carry a mask
        # (weights here: 24 + 18 = 42 elements, 21 masked).
        assert stats["mask_sparsity"] == pytest.approx(21 / 42)
        assert stats["mask_sparsity"] == pytest.approx(0.5)
        assert stats["parameter_sparsity"] > 0.0
        # Biases are untouched by default; offsets are zero in an untrained net.
        assert model.layers[0].b.mask is None and model.layers[2].b.mask is None
        assert np.all(model.layers[0].b.data == 0.0)
        entries = stats["per_parameter"]
        assert entries["layers.0.W"]["has_mask"] and entries["layers.0.W"]["shape"] == (4, 6)
        assert entries["layers.0.W"]["masked_fraction"] == pytest.approx(0.5)
        assert not entries["layers.0.b"]["has_mask"]
        # Model.prune is the same operation.
        stats2 = model.prune(0.5, include_bias=True)
        assert "layers.0.b" in stats2["pruned_parameters"]
        assert model.layers[0].b.mask is not None
        assert stats2["masked_parameters"] == 4

    def test_prune_parameter_structured_and_accumulate_false(self):
        model = MLP(6, 4, hidden_dims=(8,), loss="mse", optimizer="sgd", lr=0.01, seed=1)
        w0 = model.layers[0].W
        orig_w0 = w0.data.copy()
        model.prune(0.25, dim=1)  # 25% of output units of each weight matrix
        # Each column is either fully kept or fully masked (structured pruning).
        assert np.all(w0.mask.all(axis=0) | ~w0.mask.any(axis=0))
        expected = np.argsort(np.linalg.norm(orig_w0, axis=0), kind="stable")[:2]
        removed_cols = np.flatnonzero(~w0.mask.any(axis=0))
        assert removed_cols.tolist() == expected.tolist()  # 0.25*8 = 2 output units removed
        w2 = model.layers[2].W
        assert int((~w2.mask.any(axis=0)).sum()) == 1  # 0.25*4 = 1 output unit
        assert np.all(w0.data[~w0.mask] == 0.0)
        # accumulate=False may re-enable previously pruned entries.
        old_mask = w0.mask.copy()
        model.prune(0.25, dim=1, accumulate=False)
        assert np.array_equal(w0.mask, old_mask)  # deterministic same choice
        model.prune(0.25, dim=1, accumulate=False)
        model.prune(0.25, dim=0, accumulate=False)
        # 0.25 * 6 = 1.5 -> round-half-even gives 2 input units removed.
        assert int((~w0.mask.all(axis=1)).sum()) == 2
        assert w0.mask.any(axis=0).all()  # accumulate=False replaced the column mask

    def test_apply_pruning_no_eligible_or_frozen(self):
        class BiasOnly(Module):
            def __init__(self):
                super().__init__()
                self.b = CoreParameter(np.ones(3), name="b", decay=False)

        with pytest.raises(ValueError, match="No eligible"):
            apply_pruning(BiasOnly(), 0.5)
        # Frozen (requires_grad=False) weights are skipped.
        class Frozen(Module):
            def __init__(self):
                super().__init__()
                self.W = CoreParameter(np.ones((2, 2)), name="W", requires_grad=False)

        with pytest.raises(ValueError, match="No eligible"):
            apply_pruning(Frozen(), 0.5)
        # include_bias=True makes bias-only models eligible.
        m = BiasOnly()
        stats = apply_pruning(m, 0.0, include_bias=True)
        assert stats["pruned_parameters"] == ["b"]

    def test_optimizer_keeps_pruned_entries_zero(self, regression_data):
        X, y = regression_data
        for opt_name in ("sgd", "adam"):
            model = MLP(5, 2, hidden_dims=(6,), loss="mse", optimizer=opt_name, lr=0.05, seed=2)
            model.prune(0.5)
            masks = {n: p.mask.copy() for n, p in model.named_parameters() if p.mask is not None}
            assert masks
            model.fit(X, y, epochs=4, batch_size=10, shuffle=False, verbose=0)
            for name, mask in masks.items():
                p = dict(model.named_parameters())[name]
                assert np.array_equal(p.mask, mask)
                assert np.all(p.data[~mask] == 0.0), (opt_name, name)
                # surviving weights actually moved (training happened)
            w0 = model.layers[0].W
            assert np.any(w0.data[w0.mask] != 0.0)

    def test_pruning_masks_persist_through_save_and_load(self, tmp_path):
        model = MLP(4, 3, hidden_dims=(5,), loss="mse", optimizer="adam", lr=0.01, seed=4)
        model.prune(0.4)
        path = tmp_path / "pruned.npz"
        save_model(model, str(path))
        loaded = load_model(str(path))
        assert max_array_diff(model.state_dict(), loaded.state_dict()) == 0.0
        for (n1, p1), (n2, p2) in zip(model.named_parameters(), loaded.named_parameters()):
            assert n1 == n2
            assert (p1.mask is None) == (p2.mask is None), n1
            if p1.mask is not None:
                assert np.array_equal(p1.mask, p2.mask), n1
                assert np.all(p2.data[~p2.mask] == 0.0)
        # Inference after loading equals the original model.
        rng = np.random.default_rng(0)
        X_eval = rng.normal(size=(5, 4))
        assert np.allclose(model.predict(X_eval), loaded.predict(X_eval))
        # Continuing training on the loaded model keeps the mask zeroed.
        loaded.fit(rng.normal(size=(12, 4)), rng.normal(size=(12, 3)), epochs=2, verbose=0)
        for name, p in loaded.named_parameters():
            if p.mask is not None:
                assert np.all(p.data[~p.mask] == 0.0), name


# ------------------------------------------------------------------ quantization
class TestQuantization:
    def test_quantize_tensor_asymmetric_per_tensor(self):
        rng = np.random.default_rng(0)
        values = rng.normal(loc=1.5, scale=2.0, size=(32, 16))
        deq, meta = quantize_tensor(values, bits=8)
        assert deq.shape == values.shape and deq.dtype == np.float64
        assert meta["bits"] == 8 and meta["axis"] is None and meta["symmetric"] is False
        assert meta["q"].dtype == np.uint8 and meta["qmin"] == 0 and meta["qmax"] == 255
        assert np.ndim(meta["scale"]) == 0 and np.ndim(meta["zero_point"]) == 0
        # Zero is exactly representable by construction.
        zero_deq, zero_meta = quantize_tensor(np.array([0.0, 0.0, 0.0]))
        assert np.allclose(zero_deq, 0.0) and int(zero_meta["zero_point"]) == 0
        # Reconstruction via meta['q'] matches and error is bounded by half a step.
        reconstructed = dequantize(meta["q"], meta["scale"], meta["zero_point"])
        assert np.allclose(reconstructed, deq)
        assert meta["max_abs_error"] <= float(meta["scale"]) / 2 + 1e-12
        assert meta["rmse"] == pytest.approx(np.sqrt(np.mean((deq - values) ** 2)))
        assert meta["mean_abs_error"] == pytest.approx(np.mean(np.abs(deq - values)))
        # Zero is in the representable range so zeros survive exactly.
        v = np.array([-2.0, 0.0, 3.0])
        d, m = quantize_tensor(v)
        assert d[1] == 0.0

    def test_quantize_tensor_symmetric(self):
        values = np.array([-1.0, -0.25, 0.0, 0.5, 1.0])
        deq, meta = quantize_tensor(values, bits=8, symmetric=True)
        assert meta["symmetric"] is True and meta["q"].dtype == np.int8
        assert np.all(meta["zero_point"] == 0)
        assert (meta["qmin"], meta["qmax"]) == (-127, 127)
        assert meta["q"].tolist() == [-127, -32, 0, 64, 127]
        assert deq[2] == 0.0 and deq[4] == pytest.approx(1.0) and deq[0] == pytest.approx(-1.0)
        # All-zero input does not divide by zero.
        z, zm = quantize_tensor(np.zeros((3, 3)), symmetric=True)
        assert np.all(z == 0.0) and np.all(zm["q"] == 0) and float(zm["scale"]) == 1.0
        # 4-bit symmetric range
        d4, m4 = quantize_tensor(values, bits=4, symmetric=True)
        assert m4["qmax"] == 7 and m4["qmin"] == -7 and m4["q"].dtype == np.int32
        assert np.max(np.abs(d4 - values)) <= float(m4["scale"]) / 2 + 1e-12

    def test_quantize_tensor_per_channel_and_bits(self):
        rng = np.random.default_rng(1)
        values = rng.normal(size=(5, 3)) * np.array([1.0, 10.0, 100.0])
        deq, meta = quantize_tensor(values, bits=8, axis=-1)
        assert meta["scale"].shape == (1, 3) and meta["zero_point"].shape == (1, 3)
        # Every column has its own range, so each column's error is bounded by
        # its own scale/2 (the large-scale column does not drown the others).
        assert np.all(np.max(np.abs(deq - values), axis=0) <= meta["scale"].ravel() / 2 + 1e-12)
        deq_rows, meta_rows = quantize_tensor(values, bits=8, axis=0)
        assert meta_rows["scale"].shape == (5, 1)
        assert np.array_equal(deq_rows, deq) is False
        # Different bit widths use int32 codes and reduce error monotonically.
        errs = []
        for bits in (2, 4, 8, 16):
            d, m = quantize_tensor(values, bits=bits)
            assert m["bits"] == bits
            assert m["q"].dtype == (np.uint8 if bits == 8 else np.int32)
            errs.append(m["max_abs_error"])
        assert errs[0] > errs[1] > errs[2] >= errs[3] - 1e-12
        assert errs[3] < 1e-2
        # 16-bit codes fit in int32 without overflow.
        _, m16s = quantize_tensor(values, bits=16, symmetric=True)
        assert m16s["qmax"] == 32767 and m16s["q"].dtype == np.int32

    def test_quantize_tensor_edge_cases_and_validation(self):
        # Constant non-zero positive tensor (asymmetric range includes 0).
        d, m = quantize_tensor(np.full((4, 4), 3.0))
        assert m["max_abs_error"] <= float(m["scale"]) / 2 + 1e-12
        # Constant negative tensor
        d, m = quantize_tensor(np.full((4, 4), -2.0), symmetric=True)
        assert d[0, 0] == pytest.approx(-2.0, abs=1e-12)
        # Scalars are accepted and treated as 1-element arrays.
        d, m = quantize_tensor(1.5)
        assert d.shape == (1,) and m["q"].shape == (1,)
        # Empty arrays are rejected with a clear error.
        with pytest.raises(ValueError, match="non-empty"):
            quantize_tensor(np.zeros((0, 3)))
        # dequantize without zero point
        assert np.allclose(dequantize(np.array([0, 2, 4]), 0.5), [0.0, 1.0, 2.0])
        assert np.allclose(dequantize(np.array([1, 3]), 0.5, zero_point=1), [0.0, 1.0])

        for bad_bits in (1, 0, 17, 100):
            with pytest.raises(ValueError):
                quantize_tensor(np.ones((2, 2)), bits=bad_bits)
        for bad_bits in (1.5, "8", None, True):
            with pytest.raises(TypeError):
                quantize_tensor(np.ones((2, 2)), bits=bad_bits)
        with pytest.raises(TypeError):
            quantize_tensor(np.ones((2, 2)), axis=0.0)
        with pytest.raises(TypeError):
            quantize_tensor(np.ones((2, 2)), axis=True)
        with pytest.raises(ValueError):
            quantize_tensor(np.ones((2, 2)), axis=2)
        with pytest.raises(ValueError):
            quantize_tensor(np.ones((2, 2)), axis=-3)

    def test_fake_quantize_parameter(self):
        p = CoreParameter(np.array([[0.1234, -2.5], [3.75, 0.0]], dtype=np.float32), name="W")
        original = p.data.copy()
        meta = fake_quantize_parameter(p, bits=8)
        assert p.data.dtype == np.float32
        assert not np.array_equal(p.data, original)
        assert "q" not in meta and meta["shape"] == (2, 2)
        assert np.max(np.abs((p.data - original).astype(np.float64))) <= meta["max_abs_error"] + 1e-6
        with pytest.raises(TypeError):
            fake_quantize_parameter(np.ones((2, 2)))
        # Optional parameter (decay=False) still quantizes when called directly.
        b = CoreParameter(np.array([0.111, 0.999], dtype=np.float64), decay=False)
        b_orig = b.data.copy()
        fake_quantize_parameter(b, bits=4)
        assert not np.array_equal(b.data, b_orig)
        # Masks stay respected after fake quantization.
        masked = CoreParameter(np.array([[0.1, 2.0], [3.0, 4.0]]), name="W")
        set_parameter_mask(masked, np.array([[False, True], [True, True]]))
        before_masked = masked.data.copy()
        fake_quantize_parameter(masked, bits=4)
        assert masked.data[0, 0] == 0.0 and before_masked[0, 0] == 0.0
        assert np.all(masked.data[~masked.mask] == 0.0)

    def test_quantize_model_report_and_state(self):
        model = MLP(6, 4, hidden_dims=(8,), loss="mse", optimizer="adam", lr=0.01, seed=5)
        before = {n: p.data.copy() for n, p in model.named_parameters()}
        report = quantize_model(model, bits=8, per_channel=True)
        assert report["bits"] == 8 and report["per_channel"] is True and report["symmetric"] is False
        assert report["quantized_parameters"] == ["layers.0.W", "layers.2.W"]
        assert report["num_parameters"] == 2 and report["elements"] == 6 * 8 + 8 * 4
        assert report["float_weight_bytes"] == report["elements"] * 8  # float64 storage
        assert report["packed_weight_bytes"] == report["elements"]
        # per-channel asymmetric: scale (float32) + zero point (int32) per output unit
        assert report["overhead_bytes"] == (8 + 4) * 4 * 2
        assert report["estimated_quantized_bytes"] == report["packed_weight_bytes"] + report["overhead_bytes"]
        assert report["estimated_compression_ratio"] == pytest.approx(
            report["float_weight_bytes"] / report["estimated_quantized_bytes"]
        )
        assert report["estimated_compression_ratio"] > 1.0
        assert report["max_abs_error"] > 0.0
        assert 0.0 < report["rmse"] <= report["max_abs_error"]
        assert report["mean_abs_error"] <= report["rmse"] + 1e-12
        assert "per_parameter" in report and set(report["per_parameter"]) == {"layers.0.W", "layers.2.W"}
        for name, pmeta in report["per_parameter"].items():
            assert pmeta["axis"] == 1 and pmeta["shape"] == before[name].shape
            assert "q" not in pmeta
        # Weights changed, biases unchanged (default include_bias=False).
        for name, p in model.named_parameters():
            if name.endswith(".W"):
                assert not np.array_equal(p.data, before[name])
                assert p.data.dtype == np.float64
            else:
                assert np.array_equal(p.data, before[name])
        # Model records the quantization report.
        assert set(model._quantization) == {"bits", "per_channel", "symmetric", "report"}
        assert "per_parameter" not in model._quantization["report"]
        assert model._quantization["bits"] == 8
        assert "Fake quantization" in report["note"]

        # The model still works for inference and training after fake quantization.
        rng = np.random.default_rng(0)
        X, y = rng.normal(size=(6, 6)), rng.normal(size=(6, 4))
        assert model.predict(X).shape == (6, 4)
        hist = model.fit(X, y, epochs=2, batch_size=3, verbose=0)
        assert len(hist) == 2 and np.isfinite(list(hist)).all()

    def test_quantize_model_options_and_size_estimate(self):
        model = MLP(6, 4, hidden_dims=(8,), loss="mse", optimizer="sgd", lr=0.01, seed=5)
        est = estimate_quantized_size(model, bits=8, per_channel=True, symmetric=False)
        rep = quantize_model(model, bits=8, per_channel=True, symmetric=False)
        assert est["packed_weight_bytes"] == rep["packed_weight_bytes"]
        assert est["overhead_bytes"] == rep["overhead_bytes"]
        assert est["float_bytes"] == rep["float_weight_bytes"]
        assert est["estimated_total_bytes"] == rep["estimated_quantized_bytes"]
        assert est["estimated_compression_ratio"] == pytest.approx(rep["estimated_compression_ratio"])
        assert est["num_parameters"] == 2

        # Symmetric per-channel: int8-style codes, no zero points stored.
        est_s = estimate_quantized_size(model, bits=8, per_channel=True, symmetric=True)
        assert est_s["overhead_bytes"] == 8 * 4 + 4 * 4
        rep_s = quantize_model(model, bits=8, per_channel=True, symmetric=True)
        assert rep_s["symmetric"] is True and rep_s["overhead_bytes"] == est_s["overhead_bytes"]
        assert rep_s["per_parameter"]["layers.0.W"]["axis"] == 1

        # Per-tensor and 4-bit estimates.
        est_t = estimate_quantized_size(model, bits=4, per_channel=False, symmetric=False)
        n_el = 6 * 8 + 8 * 4
        assert est_t["packed_weight_bytes"] == n_el * 1  # ceil(4/8)
        assert est_t["overhead_bytes"] == 2 * (4 + 4)
        est_16 = estimate_quantized_size(model, bits=16, per_channel=False, symmetric=True)
        assert est_16["packed_weight_bytes"] == n_el * 2 and est_16["overhead_bytes"] == 2 * 4

        # include_bias=True quantizes 1-D biases as per-tensor too.
        m2 = MLP(6, 4, hidden_dims=(8,), loss="mse", optimizer="sgd", lr=0.01, seed=5)
        rep_b = quantize_model(m2, bits=8, include_bias=True, per_channel=True)
        assert rep_b["num_parameters"] == 4
        assert set(rep_b["quantized_parameters"]) == {"layers.0.W", "layers.0.b", "layers.2.W", "layers.2.b"}
        b_meta = rep_b["per_parameter"]["layers.0.b"]
        assert b_meta["axis"] is None and b_meta["shape"] == (8,)

        # Validation
        with pytest.raises(TypeError):
            quantize_model(model, per_channel=1)
        with pytest.raises(TypeError):
            quantize_model(model, bits=True)
        with pytest.raises(ValueError):
            quantize_model(model, bits=32)
        with pytest.raises(ValueError):
            estimate_quantized_size(model, bits=1)
        with pytest.raises(TypeError):
            estimate_quantized_size(model, bits=8.0)

    def test_quantize_model_without_weights_raises(self):
        empty = Module()
        empty.b = CoreParameter(np.ones(3), name="b", decay=False)
        with pytest.raises(ValueError, match="No weight parameters"):
            quantize_model(empty)
        # A bias-only module still works with include_bias=True.
        rep = quantize_model(empty, include_bias=True, bits=8)
        assert rep["quantized_parameters"] == ["b"] and rep["num_parameters"] == 1
        # Only frozen weight matrices -> nothing to quantize.
        frozen = Module()
        frozen.W = CoreParameter(np.ones((3, 3)), name="W", requires_grad=False)
        with pytest.raises(ValueError, match="No weight parameters"):
            quantize_model(frozen)

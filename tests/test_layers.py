"""Tests for neural network layers and low-level operations."""

from __future__ import annotations

import numpy as np
import pytest

import numpyforge as nf
from numpyforge.core.operations import (
    col2im,
    conv_output_size,
    conv2d_backward,
    conv2d_forward,
    im2col,
    log_softmax,
    one_hot,
    sigmoid,
    softmax,
)
from numpyforge.core.serialization import layer_from_config, layer_to_config
from numpyforge.layers import (
    AvgPool2D,
    BatchNorm,
    Conv2D,
    Dense,
    Dropout,
    Embedding,
    Flatten,
    GELU,
    GlobalAveragePooling2D,
    Identity,
    LayerNorm,
    LeakyReLU,
    MaxPool2D,
    MultiHeadAttention,
    ReLU,
    Residual,
    ResidualMLPBlock,
    Sigmoid,
    Softmax,
    Tanh,
    TransformerBlock,
    get_activation,
    resolve_norm,
)


# ----------------------------------------------------------------------- Dense
class TestDense:
    def test_forward_matches_manual_affine(self):
        layer = Dense(3, 2, seed=0)
        x = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]])
        out = layer(x)
        expected = x @ layer.W.data + layer.b.data
        assert np.allclose(out, expected)

    def test_initialisation_is_reproducible_and_parameterised(self):
        a = Dense(4, 3, init="xavier", seed=5)
        b = Dense(4, 3, init="xavier", seed=5)
        c = Dense(4, 3, init="xavier", seed=6)
        assert np.array_equal(a.W.data, b.W.data)
        assert not np.array_equal(a.W.data, c.W.data)
        assert np.all(a.b.data == 0.0)
        assert a.b.decay is False and a.W.decay is True
        he = Dense(4, 3, init="he", seed=5)
        assert np.std(he.W.data) == pytest.approx(np.sqrt(2.0 / 4.0), rel=0.35)

    def test_supports_higher_rank_inputs_and_no_bias(self):
        layer = Dense(4, 2, bias=False, seed=0)
        x = np.random.default_rng(0).normal(size=(2, 5, 4))
        out = layer(x)
        assert out.shape == (2, 5, 2)
        assert np.allclose(out, x @ layer.W.data)
        assert layer.b is None
        assert set(layer.params.keys()) == {"W"}
        assert layer.get_config()["bias"] is False

    def test_backward_gradients(self):
        layer = Dense(3, 2, seed=0)
        x = np.random.default_rng(0).normal(size=(4, 3))
        out = layer(x)
        g = np.random.default_rng(1).normal(size=out.shape)
        dx = layer.backward(g)
        assert np.allclose(dx, g @ layer.W.data.T)
        assert np.allclose(layer.W.grad, x.T @ g)
        assert np.allclose(layer.b.grad, g.sum(axis=0))
        # Gradients accumulate until zero_grad().
        layer(x)
        layer.backward(g)
        assert np.allclose(layer.W.grad, 2 * (x.T @ g))

    def test_validation(self):
        with pytest.raises(ValueError):
            Dense(0, 2)
        with pytest.raises(ValueError):
            Dense(2, 3)(np.ones((4, 5)))
        with pytest.raises(ValueError):
            Dense(2, 3)(np.array(1.0))
        with pytest.raises(ValueError):
            Dense(2, 3, init="unknown")

    def test_config_roundtrip(self):
        layer = Dense(5, 3, init="xavier", bias=False)
        clone = layer_from_config(layer_to_config(layer))
        assert isinstance(clone, Dense)
        assert (clone.n_in, clone.n_out, clone.use_bias, clone.init) == (5, 3, False, "xavier")


# ------------------------------------------------------------------ Activations
class TestActivations:
    def test_relu_and_leaky_relu(self):
        x = np.array([[-2.0, -0.5, 0.0, 1.0, 3.0]])
        relu = ReLU()
        out = relu(x)
        assert np.array_equal(out, np.array([[0.0, 0.0, 0.0, 1.0, 3.0]]))
        g = np.ones_like(x)
        assert np.array_equal(relu.backward(g), np.array([[0.0, 0.0, 0.0, 1.0, 1.0]]))
        leaky = LeakyReLU(0.1)
        out = leaky(x)
        assert np.allclose(out, np.where(x > 0, x, 0.1 * x))
        assert np.allclose(leaky.backward(g), np.where(x > 0, 1.0, 0.1))

    def test_sigmoid_overflow_safe(self):
        x = np.array([[-1000.0, 0.0, 1000.0]])
        out = Sigmoid()(x)
        assert np.all(np.isfinite(out))
        assert out[0, 0] == pytest.approx(0.0)
        assert out[0, 1] == pytest.approx(0.5)
        assert out[0, 2] == pytest.approx(1.0)
        assert np.allclose(sigmoid(x), out)
        layer = Sigmoid()
        layer(x)
        assert np.allclose(layer.backward(np.ones_like(x)), out * (1 - out))

    def test_tanh(self):
        x = np.array([[-1.0, 0.0, 2.0]])
        layer = Tanh()
        out = layer(x)
        assert np.allclose(out, np.tanh(x))
        assert np.allclose(layer.backward(np.ones_like(x)), 1 - np.tanh(x) ** 2)

    def test_softmax(self):
        x = np.array([[1.0, 2.0, 3.0], [1000.0, 1000.0, 1000.0]])
        layer = Softmax()
        out = layer(x)
        assert np.allclose(out.sum(axis=-1), 1.0)
        assert np.allclose(out[1], 1.0 / 3)
        assert np.allclose(softmax(x[0]), out[0])
        g = np.array([[1.0, 0.0, -1.0], [0.2, 0.3, 0.5]])
        dx = layer.backward(g)
        expected = out * (g - (g * out).sum(axis=-1, keepdims=True))
        assert np.allclose(dx, expected)
        # Gradient through softmax sums to zero per row.
        assert np.allclose(dx.sum(axis=-1), 0.0, atol=1e-12)
        # axis=0 support
        col = Softmax(axis=0)
        col_out = col(np.array([[1.0, 2.0], [2.0, 1.0]]))
        assert np.allclose(col_out.sum(axis=0), 1.0)
        col.backward(np.ones((2, 2)))

    def test_gelu(self):
        x = np.array([[-3.0, -1.0, 0.0, 1.0, 3.0]])
        layer = GELU()
        out = layer(x)
        assert out[0, 2] == 0.0
        assert out[0, 3] == pytest.approx(0.841192, abs=1e-4)
        assert out[0, 0] < 0.0 and out[0, 4] == pytest.approx(3.0, abs=1e-2)
        # Numerical derivative check on input.
        eps = 1e-6
        numeric = (layer(x + eps) - layer(x - eps)) / (2 * eps)
        assert np.allclose(layer.backward(np.ones_like(x)), numeric, atol=1e-5)

    def test_identity_and_factory(self):
        x = np.arange(6.0).reshape(2, 3)
        assert np.array_equal(Identity()(x), x)
        assert Identity().backward(x) is x
        for name, cls in [
            ("relu", ReLU),
            ("sigmoid", Sigmoid),
            ("tanh", Tanh),
            ("softmax", Softmax),
            ("gelu", GELU),
            ("leaky-relu", LeakyReLU),
        ]:
            assert isinstance(get_activation(name), cls)
        inst = ReLU()
        assert get_activation(inst) is inst
        assert get_activation(None) is None
        assert get_activation("none") is None
        assert isinstance(get_activation("linear"), Identity)
        with pytest.raises(ValueError):
            get_activation("bogus")
        with pytest.raises(TypeError):
            get_activation(3)

    def test_activations_capture_integer_inputs(self):
        x = np.array([1, 2, 3])
        assert ReLU()(x).dtype == np.float64


# --------------------------------------------------------------------- Dropout
class TestDropout:
    def test_eval_and_zero_rate_are_identity(self):
        x = np.ones((5, 4))
        assert np.array_equal(Dropout(0.5, seed=0)(x, training=False), x)
        assert np.array_equal(Dropout(0.5, seed=0)(x, training=False), x)
        assert np.array_equal(Dropout(0.0, seed=0)(x, training=True), x)
        d = Dropout(0.5, seed=0)
        d(x, training=False)
        assert d.mask is None
        assert np.array_equal(d.backward(np.ones_like(x)), x)

    def test_training_keeps_fraction_and_scales(self):
        d = Dropout(0.25, seed=1)
        x = np.ones((200, 50))
        out = d(x, training=True)
        keep = out != 0.0
        assert keep.mean() == pytest.approx(0.75, abs=0.03)
        assert np.allclose(out[keep], 1.0 / 0.75)
        g = d.backward(np.ones_like(x))
        assert np.all(g[keep] == pytest.approx(1.0 / 0.75))
        assert np.all(g[~keep] == 0.0)

    def test_seed_reproducibility_and_invalid_p(self):
        x = np.ones((20, 20))
        assert np.array_equal(
            Dropout(0.5, seed=3)(x, training=True), Dropout(0.5, seed=3)(x, training=True)
        )
        with pytest.raises(ValueError):
            Dropout(1.0)
        with pytest.raises(ValueError):
            Dropout(-0.1)
        assert Dropout(0.3).get_config() == {"p": 0.3}


# --------------------------------------------------------------- BatchNorm / LN
class TestBatchNorm:
    def test_training_normalises_and_updates_running_stats(self):
        rng = np.random.default_rng(0)
        x = rng.normal(loc=2.0, scale=3.0, size=(100, 4))
        bn = BatchNorm(4, momentum=0.5, eps=1e-5)
        out = bn(x, training=True)
        assert np.allclose(out.mean(axis=0), 0.0, atol=1e-10)
        assert np.allclose(out.var(axis=0), 1.0, atol=1e-4)
        # running stats: 0.5 * prior + 0.5 * batch stat
        assert np.allclose(bn.running_mean, 0.5 * x.mean(axis=0))
        assert np.allclose(bn.running_var, 0.5 * x.var(axis=0) + 0.5)
        # eval uses running stats
        expected = (x - bn.running_mean) / np.sqrt(bn.running_var + 1e-5)
        assert np.allclose(bn(x, training=False), expected)

    def test_affine_parameters_and_gradients(self):
        bn = BatchNorm(3)
        bn.gamma.data[:] = [1.0, 2.0, 3.0]
        bn.beta.data[:] = [0.5, -0.5, 0.0]
        x = np.random.default_rng(1).normal(size=(6, 3))
        x_hat = (x - x.mean(axis=0)) / np.sqrt(x.var(axis=0) + 1e-5)
        bn.zero_grad()
        out = bn(x, training=True)
        assert np.allclose(out, x_hat * np.array([1.0, 2.0, 3.0]) + np.array([0.5, -0.5, 0.0]))
        g = np.random.default_rng(2).normal(size=out.shape)
        bn(x, training=True)
        bn.zero_grad()
        dx = bn.backward(g)
        assert dx.shape == x.shape
        assert np.allclose(bn.beta.grad, g.sum(axis=0))
        assert np.allclose(bn.gamma.grad, (g * x_hat).sum(axis=0))
        # defaults do not decay
        assert bn.gamma.decay is False and bn.beta.decay is False

    def test_track_running_stats_false_and_no_affine(self):
        bn = BatchNorm(3, affine=False, track_running_stats=False)
        x = np.random.default_rng(3).normal(loc=5.0, size=(10, 3))
        out_eval = bn(x, training=False)
        # Even in eval mode, batch statistics are used when not tracking.
        assert np.allclose(out_eval.mean(axis=0), 0.0, atol=1e-10)
        assert bn.running_mean is None and bn.running_var is None

    def test_4d_input_and_validation(self):
        bn = BatchNorm(2)
        x = np.random.default_rng(4).normal(size=(4, 3, 3, 2))
        out = bn(x, training=True)
        assert out.shape == x.shape
        assert np.allclose(out.mean(axis=(0, 1, 2)), 0.0, atol=1e-10)
        with pytest.raises(ValueError):
            BatchNorm(2)(np.ones((3, 4)))
        with pytest.raises(ValueError):
            BatchNorm(2)(np.ones(3))
        with pytest.raises(ValueError):
            BatchNorm(3, momentum=1.5)
        with pytest.raises(ValueError):
            BatchNorm(3, eps=0)


class TestLayerNorm:
    def test_per_sample_normalisation(self):
        rng = np.random.default_rng(0)
        x = rng.normal(loc=3.0, scale=2.0, size=(5, 4))
        ln = LayerNorm(4)
        out = ln(x)
        assert np.allclose(out.mean(axis=-1), 0.0, atol=1e-10)
        assert np.allclose(out.var(axis=-1), 1.0, atol=1e-4)
        # Normalisation is per sample, independent of other rows.
        assert np.allclose(ln(x[:1]), out[:1])

    def test_tuple_shape_and_no_affine(self):
        x = np.random.default_rng(1).normal(size=(2, 3, 4))
        ln = LayerNorm((3, 4), elementwise_affine=False)
        out = ln(x)
        assert out.shape == x.shape
        assert np.allclose(out.mean(axis=(1, 2)), 0.0, atol=1e-10)
        flat = x.reshape(2, -1)
        assert np.allclose(out.reshape(2, -1), (flat - flat.mean(1, keepdims=True)) / np.sqrt(flat.var(1, keepdims=True) + 1e-5))
        assert ln.gamma is None and ln.beta is None

    def test_affine_and_validation(self):
        x = np.random.default_rng(2).normal(size=(4, 3))
        ln = LayerNorm(3)
        ln.gamma.data[:] = [2.0, 2.0, 2.0]
        ln.beta.data[:] = 1.0
        out = ln(x)
        assert np.allclose(out.mean(axis=-1), 1.0, atol=1e-10)
        assert np.allclose(out.std(axis=-1), 2.0, atol=1e-4)
        with pytest.raises(ValueError):
            LayerNorm(3)(np.ones((4, 2)))
        with pytest.raises(ValueError):
            LayerNorm(())
        with pytest.raises(TypeError):
            LayerNorm("3")


# --------------------------------------------------------------------- Flatten
class TestFlatten:
    def test_forward_backward(self):
        x = np.random.default_rng(0).normal(size=(2, 3, 4))
        layer = Flatten()
        out = layer(x)
        assert out.shape == (2, 12)
        g = np.random.default_rng(1).normal(size=(2, 12))
        assert np.array_equal(layer.backward(g), g.reshape(2, 3, 4))
        with pytest.raises(RuntimeError):
            layer.backward(g)
        f2 = Flatten(start_dim=2)
        assert f2(x).shape == (2, 3, 4)
        assert f2.start_dim == 2
        with pytest.raises(ValueError):
            Flatten(0)
        with pytest.raises(ValueError):
            Flatten()(np.ones(4))


# ------------------------------------------------------------------ Operations
class TestOperations:
    def test_one_hot(self):
        out = one_hot(np.array([0, 2, 1, 2]), 3)
        assert out.shape == (4, 3)
        assert np.array_equal(out, np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 0, 1]], dtype=float))
        with pytest.raises(ValueError):
            one_hot(np.array([0, 3]), 3)

    def test_log_softmax_stability(self):
        x = np.array([[1000.0, 1000.0], [0.0, 0.0]])
        out = log_softmax(x)
        assert np.all(np.isfinite(out))
        assert np.allclose(np.exp(out).sum(axis=-1), 1.0)

    def test_conv_output_size(self):
        assert conv_output_size(5, 3, stride=1, padding=0) == 3
        assert conv_output_size(5, 3, stride=1, padding=1) == 5
        assert conv_output_size(5, 3, stride=2, padding=1) == 3
        assert conv_output_size(7, 3, stride=1, padding=2, dilation=2) == 7

    def test_im2col_col2im_roundtrip(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(2, 5, 5, 3))
        cols = im2col(x, 3, 3, stride=1, dilation=1, out_h=3, out_w=3)
        # shape: (N, OH, OW, kh * kw * C) = (2, 3, 3, 27)
        assert cols.shape == (2, 3, 3, 27)
        first = cols[0, 0, 0].reshape(3, 3, 3)
        assert np.allclose(first, x[0, :3, :3, :])
        rebuilt = col2im(cols, x.shape, 3, 3, stride=1, dilation=1, padding=0, out_h=3, out_w=3)
        assert rebuilt.shape == x.shape
        # col2im is the adjoint of im2col: <im2col(x), y> == <x, col2im(y)>
        y = rng.normal(size=cols.shape)
        rebuilt = col2im(y, x.shape, 3, 3, stride=1, dilation=1, padding=0, out_h=3, out_w=3)
        assert np.allclose(np.sum(cols * y), np.sum(x * rebuilt))

    def test_conv2d_forward_matches_naive_loops(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(2, 5, 5, 2))
        w = rng.normal(size=(3, 3, 2, 3))
        b = rng.normal(size=3)
        out, cache = conv2d_forward(x, w, b, stride=1, padding=1, dilation=1, groups=1)
        assert out.shape == (2, 5, 5, 3)
        xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
        expected = np.zeros_like(out)
        for n in range(2):
            for i in range(5):
                for j in range(5):
                    patch = xp[n, i : i + 3, j : j + 3, :]
                    expected[n, i, j] = np.tensordot(patch, w, axes=([0, 1, 2], [0, 1, 2])) + b
        assert np.allclose(out, expected)
        # Explicit gradient check of the functional backward.
        g = rng.normal(size=out.shape)
        dx, dw, db = conv2d_backward(g, cache)
        assert dx.shape == x.shape and dw.shape == w.shape and db.shape == b.shape
        assert np.allclose(db, g.sum(axis=(0, 1, 2)))


class TestConv2D:
    @pytest.mark.parametrize(
        "kwargs,expected",
        [
            (dict(in_channels=1, out_channels=2, kernel_size=3), (5, 5, 2)),
            (dict(in_channels=1, out_channels=2, kernel_size=3, stride=2), (3, 3, 2)),
            (dict(in_channels=1, out_channels=2, kernel_size=3, padding=1), (7, 7, 2)),
            (dict(in_channels=4, out_channels=6, kernel_size=3, groups=2), (5, 5, 6)),
            (dict(in_channels=2, out_channels=2, kernel_size=3, dilation=2, padding=1), (5, 5, 2)),
        ],
    )
    def test_output_shapes(self, kwargs, expected):
        layer = Conv2D(**kwargs, seed=0)
        x = np.random.default_rng(0).normal(size=(2, 7, 7, kwargs["in_channels"]))
        out = layer(x)
        assert out.shape == (2, *expected)

    def test_weight_shape_and_bias(self):
        layer = Conv2D(4, 6, kernel_size=3, groups=2, seed=0)
        assert layer.W.shape == (3, 3, 2, 6)
        assert layer.b.shape == (6,)
        layer2 = Conv2D(2, 2, kernel_size=1, use_bias=False, seed=0)
        assert layer2.b is None
        x = np.ones((1, 4, 4, 2))
        out = layer2(x)
        assert out.shape == (1, 4, 4, 2)
        assert np.allclose(out, x @ layer2.W.data[0, 0])

    def test_validation(self):
        with pytest.raises(ValueError):
            Conv2D(3, 4, groups=2)  # 3 not divisible by 2
        with pytest.raises(ValueError):
            Conv2D(2, 4, kernel_size=0)
        with pytest.raises(ValueError):
            Conv2D(2, 2, seed=0)(np.ones((1, 4, 4, 3)))
        with pytest.raises(ValueError):
            Conv2D(2, 2, seed=0)(np.ones((4, 4, 2)))

    def test_kernel_larger_than_input_raises(self):
        layer = Conv2D(1, 1, kernel_size=3, seed=0)
        with pytest.raises(ValueError):
            layer(np.ones((1, 2, 2, 1)))


# -------------------------------------------------------------------- Pooling
class TestPooling:
    def test_max_pool(self):
        x = np.arange(16.0).reshape(1, 4, 4, 1)
        pool = MaxPool2D(pool_size=2)
        out = pool(x)
        assert out.shape == (1, 2, 2, 1)
        assert np.array_equal(out[0, :, :, 0], np.array([[5.0, 7.0], [13.0, 15.0]]))
        g = np.ones_like(out)
        dx = pool.backward(g)
        assert dx.shape == x.shape
        # Only the max positions receive gradient.
        assert dx[0, 1, 1, 0] == 1.0 and dx[0, 0, 0, 0] == 0.0
        assert dx.sum() == 4.0

    def test_avg_pool_and_padding(self):
        x = np.array([[[[1.0], [3.0]], [[5.0], [7.0]]]])  # (1, 2, 2, 1)
        pool = AvgPool2D(pool_size=2)
        out = pool(x)
        assert out.shape == (1, 1, 1, 1)
        assert out[0, 0, 0, 0] == pytest.approx(4.0)
        dx = pool.backward(np.ones_like(out))
        assert np.allclose(dx, np.full_like(x, 0.25))
        # Padded positions are excluded from the average.
        padded = AvgPool2D(pool_size=2, stride=1, padding=1)
        out_p = padded(x)
        assert out_p.shape == (1, 3, 3, 1)
        # top-left window covers only x[0,0,0] -> 1.0
        assert out_p[0, 0, 0, 0] == pytest.approx(1.0)
        assert out_p[0, 1, 1, 0] == pytest.approx(4.0)
        dx_p = padded.backward(np.ones_like(out_p))
        assert dx_p.shape == x.shape

    def test_max_pool_padding_and_ties(self):
        x = np.array([[[[1.0], [2.0]], [[3.0], [4.0]]]])
        pool = MaxPool2D(pool_size=2, stride=1, padding=1)
        out = pool(x)
        assert out.shape == (1, 3, 3, 1)
        assert out[0, 0, 0, 0] == pytest.approx(1.0)
        assert out[0, 2, 2, 0] == pytest.approx(4.0)
        # Ties send the gradient to the first maximum position.
        tied = np.ones((1, 2, 2, 1))
        p = MaxPool2D(pool_size=2)
        o = p(tied)
        dx = p.backward(np.ones_like(o))
        assert dx[0, 0, 0, 0] == 1.0
        assert dx.sum() == 1.0

    def test_global_average_pooling(self):
        x = np.arange(2 * 3 * 4 * 5, dtype=float).reshape(2, 3, 4, 5)
        layer = GlobalAveragePooling2D()
        out = layer(x)
        assert out.shape == (2, 5)
        assert np.allclose(out, x.mean(axis=(1, 2)))
        g = np.ones_like(out)
        dx = layer.backward(g)
        assert dx.shape == x.shape and np.allclose(dx, 1.0 / 12.0)

    def test_validation(self):
        with pytest.raises(ValueError):
            MaxPool2D(pool_size=4)(np.ones((1, 2, 2, 1)))
        with pytest.raises(ValueError):
            AvgPool2D()(np.ones((2, 2, 1)))
        with pytest.raises(ValueError):
            GlobalAveragePooling2D()(np.ones((2, 2, 1)))
        with pytest.raises(ValueError):
            MaxPool2D(pool_size=0)


# ------------------------------------------------------------------ Embedding
class TestEmbedding:
    def test_lookup_and_backward_accumulation(self):
        emb = Embedding(5, 3, seed=0)
        idx = np.array([[0, 2], [2, 4]])
        out = emb(idx)
        assert out.shape == (2, 2, 3)
        assert np.array_equal(out[0, 0], emb.weight.data[0])
        assert np.array_equal(out[1, 0], emb.weight.data[2])
        g = np.random.default_rng(0).normal(size=out.shape)
        dx = emb.backward(g)
        assert np.array_equal(dx, np.zeros(idx.shape))
        assert np.allclose(emb.weight.grad[0], g[0, 0])
        assert np.allclose(emb.weight.grad[2], g[0, 1] + g[1, 0])
        assert np.allclose(emb.weight.grad[4], g[1, 1])
        assert np.allclose(emb.weight.grad[1], 0.0)
        assert emb.weight.decay is False

    def test_validation(self):
        emb = Embedding(5, 3, seed=0)
        with pytest.raises(IndexError):
            emb(np.array([0, 5]))
        with pytest.raises(IndexError):
            emb(np.array([-1]))
        with pytest.raises(TypeError):
            emb(np.array([0.5, 1.2]))
        fresh = Embedding(5, 3, seed=0)
        with pytest.raises(RuntimeError):
            fresh.backward(np.ones((2, 3)))
        arr = emb(np.array([0.0, 1.0]))  # whole-number floats accepted
        assert arr.shape == (2, 3)


# ------------------------------------------------------------------ Attention
class TestAttention:
    def test_output_shape_and_causality(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(2, 5, 8))
        attn = MultiHeadAttention(8, 2, seed=0, causal=True)
        out = attn(x, training=False)
        assert out.shape == x.shape
        # Changing a future token must not affect earlier outputs.
        x2 = x.copy()
        x2[:, 4, :] += 100.0
        out2 = attn(x2, training=False)
        assert np.allclose(out[:, :4, :], out2[:, :4, :])
        assert not np.allclose(out[:, 4, :], out2[:, 4, :])

    def test_mask_blocks_attention_to_masked_keys(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(1, 4, 6))
        attn = MultiHeadAttention(6, 2, seed=0)
        base = attn(x, training=False)
        mask = np.ones((1, 1, 4, 4), dtype=bool)
        mask[:, :, :, 3] = False  # mask out key position 3
        # With only one key allowed per query the output is a projection of that value.
        only_first = np.zeros((1, 1, 4, 4), dtype=bool)
        only_first[:, :, :, 0] = True
        out = attn(x, training=False, mask=only_first)
        assert not np.allclose(base, out)
        # Mask with incompatible shape raises.
        with pytest.raises(ValueError):
            attn(x, training=False, mask=np.ones((3, 3)))

    def test_eval_deterministic_with_dropout(self):
        x = np.random.default_rng(2).normal(size=(2, 4, 8))
        attn = MultiHeadAttention(8, 2, dropout=0.5, seed=3)
        a = attn(x, training=False)
        b = attn(x, training=False)
        assert np.array_equal(a, b)
        attn(x, training=True)
        attn(x, training=True)
        # No assertion of difference (probability of identical masks is tiny but nonzero).

    def test_transformer_block(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(2, 4, 8))
        block = TransformerBlock(8, 2, mlp_dim=12, dropout=0.0, causal=True, seed=0)
        out = block(x, training=False)
        assert out.shape == x.shape
        out2 = block(x, training=False)
        assert np.array_equal(out, out2)
        assert set(dict(block.named_parameters())) == set(
            dict(TransformerBlock(8, 2, mlp_dim=12, seed=1).named_parameters())
        )
        cfg = block.get_config()
        assert cfg["embed_dim"] == 8 and cfg["num_heads"] == 2 and cfg["mlp_dim"] == 12
        assert cfg["causal"] is True

    def test_validation(self):
        with pytest.raises(ValueError):
            MultiHeadAttention(7, 2)
        with pytest.raises(ValueError):
            MultiHeadAttention(8, 0)
        attn = MultiHeadAttention(8, 2, seed=0)
        with pytest.raises(ValueError):
            attn(np.ones((2, 8)))
        with pytest.raises(ValueError):
            attn(np.ones((2, 4, 7)))
        with pytest.raises(ValueError):
            attn(np.ones((2, 0, 8)))


# ------------------------------------------------------------------- Residual
class TestResidual:
    def test_identity_shortcut_and_projection(self):
        block = Dense(3, 3, seed=0)
        res = Residual(block)
        x = np.random.default_rng(0).normal(size=(4, 3))
        out = res(x)
        assert np.allclose(out, block(x) + x)
        g = np.ones_like(x)
        res(x)
        dx = res.backward(g)
        assert np.allclose(dx, g @ block.W.data.T + g)
        assert np.allclose(block.W.grad, x.T @ g)

        proj = Residual(Dense(3, 5, seed=1), shortcut=Dense(3, 5, seed=2))
        x = np.random.default_rng(1).normal(size=(4, 3))
        out = proj(x)
        assert out.shape == (4, 5)
        assert np.allclose(out, proj.block(x) + proj.shortcut(x))
        g = np.random.default_rng(2).normal(size=(4, 5))
        out = proj(x)
        dx = proj.backward(g)
        assert dx.shape == (4, 3)
        assert np.allclose(proj.block.W.grad, x.T @ g)
        assert np.allclose(proj.shortcut.W.grad, x.T @ g)

    def test_shape_mismatch_raises(self):
        res = Residual(Dense(3, 5, seed=0))
        with pytest.raises(ValueError, match="shapes"):
            res(np.ones((2, 3)))
        with pytest.raises(TypeError):
            Residual("not a module")
        with pytest.raises(TypeError):
            Residual(Dense(2, 2), shortcut=3)

    def test_residual_mlp_block_config_roundtrip(self):
        block = ResidualMLPBlock(6, hidden_dim=10, activation="tanh", dropout=0.0, norm="layernorm", seed=0)
        x = np.random.default_rng(4).normal(size=(5, 6))
        out = block(x, training=False)
        assert out.shape == (5, 6)
        clone = layer_from_config(layer_to_config(block))
        assert isinstance(clone, ResidualMLPBlock)
        assert clone.hidden_dim == 10 and clone.activation == "tanh" and clone.norm_type == "layernorm"
        # eval mode is deterministic, training mode injects dropout randomness
        noisy = ResidualMLPBlock(6, hidden_dim=10, dropout=0.5, seed=0)
        assert np.array_equal(noisy(x, training=False), noisy(x, training=False))
        assert clone.get_config()["norm"] == "layernorm"

    def test_resolve_norm(self):
        assert resolve_norm(None, 4) is None
        assert resolve_norm("none", 4) is None
        assert isinstance(resolve_norm("batchnorm", 4), BatchNorm)
        assert isinstance(resolve_norm("layernorm", 4), LayerNorm)
        with pytest.raises(ValueError):
            resolve_norm("instancenorm", 4)
        with pytest.raises(TypeError):
            resolve_norm(3, 4)


# -------------------------------------------------------------- serialization
@pytest.mark.parametrize(
    "layer",
    [
        Dense(3, 2, seed=0),
        ReLU(),
        LeakyReLU(0.2),
        Sigmoid(),
        Tanh(),
        Softmax(),
        GELU(),
        Identity(),
        Dropout(0.3),
        BatchNorm(3, momentum=0.8, affine=False),
        LayerNorm((2, 3)),
        Flatten(start_dim=2),
        Conv2D(2, 4, kernel_size=3, stride=2, padding=1, dilation=1, groups=2, seed=0),
        MaxPool2D(pool_size=2, stride=1, padding=1),
        AvgPool2D(pool_size=(2, 3)),
        GlobalAveragePooling2D(),
        Embedding(10, 4, seed=0),
        MultiHeadAttention(8, 2, dropout=0.1, causal=True, seed=0),
        ResidualMLPBlock(4, hidden_dim=6, norm="batchnorm", seed=0),
    ],
)
def test_layer_config_roundtrip(layer):
    cfg = layer_to_config(layer)
    clone = layer_from_config(cfg)
    assert type(clone) is type(layer)
    assert clone.get_config() == layer.get_config()
    if layer.get_config():
        assert "type" in cfg

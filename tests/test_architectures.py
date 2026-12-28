"""Tests for the built-in architectures and the architecture registry."""

from __future__ import annotations

import numpy as np
import pytest

import numpyforge as nf
from numpyforge import Adam, CrossEntropy, MSE, SGD, Sequential
from numpyforge.architectures import (
    Autoencoder,
    BasicCNN,
    CNNClassifier,
    CNNMoE,
    DeepCNN,
    DeepMLP,
    DenoisingAutoencoder,
    DenseMoE,
    FullyConnectedClassifier,
    FullyConnectedRegressor,
    HierarchicalMoE,
    MLP,
    ResidualConvBlock,
    ResidualMLP,
    ResidualMoE,
    ResNetCNN,
    SparseMoE,
    Top1MoE,
    Top2MoE,
    VariationalAutoencoder,
    WideMLP,
    create_architecture,
    get_architecture,
    list_architectures,
    register_architecture,
)
from numpyforge.core.gradients import format_grad_check, grad_check_model

# --------------------------------------------------------------------- fixtures
RNG = np.random.default_rng(42)
X_REG = RNG.normal(size=(4, 4))
Y_REG = RNG.normal(size=(4, 3))
Y_REG2 = RNG.normal(size=(4, 2))
LABELS = np.array([0, 2, 1, 2])
X_IMG = RNG.normal(size=(3, 5, 5, 1))
LABELS_IMG = np.array([0, 2, 1])
X_IMG6 = RNG.normal(size=(3, 6, 6, 1))


def small_architectures():
    """Small instances covering every exported architecture class."""
    return {
        "MLP": (
            MLP(4, 3, hidden_dims=(5,), activation="tanh", seed=0),
            X_REG,
            Y_REG,
        ),
        "DeepMLP": (
            DeepMLP(4, 3, hidden_dims=(3, 4), activation="tanh", dropout=0.0, seed=0),
            X_REG,
            Y_REG,
        ),
        "WideMLP": (
            WideMLP(4, 3, hidden_dims=(4,), activation="tanh", seed=0),
            X_REG,
            Y_REG,
        ),
        "ResidualMLP": (
            ResidualMLP(
                4, 3, hidden_dim=4, num_blocks=2, block_hidden_dim=3, activation="tanh", seed=0
            ),
            X_REG,
            Y_REG,
        ),
        "FullyConnectedClassifier": (
            FullyConnectedClassifier(4, 3, hidden_dims=(4,), activation="tanh", seed=0),
            X_REG,
            LABELS,
        ),
        "FullyConnectedRegressor": (
            FullyConnectedRegressor(4, output_dim=2, hidden_dims=(4,), activation="tanh", seed=0),
            X_REG,
            Y_REG2,
        ),
        "BasicCNN": (
            BasicCNN(
                input_shape=(5, 5, 1),
                num_classes=3,
                conv_channels=(2,),
                pool_size=2,
                hidden_dims=(3,),
                activation="tanh",
                use_batchnorm=False,
                seed=0,
            ),
            X_IMG,
            LABELS_IMG,
        ),
        "DeepCNN": (
            DeepCNN(
                input_shape=(5, 5, 1),
                num_classes=3,
                conv_channels=(2, 2),
                pool_size=2,
                hidden_dims=(3,),
                activation="tanh",
                dropout=0.0,
                use_batchnorm=False,
                loss="cross_entropy",
                seed=0,
            ),
            X_IMG,
            LABELS_IMG,
        ),
        "CNNClassifier": (
            CNNClassifier(
                input_shape=(5, 5, 1),
                num_classes=3,
                conv_channels=(2,),
                pool_size=2,
                hidden_dims=(3,),
                activation="tanh",
                use_batchnorm=False,
                seed=0,
            ),
            X_IMG,
            LABELS_IMG,
        ),
        "ResNetCNN": (
            ResNetCNN(
                input_shape=(6, 6, 1),
                num_classes=3,
                channels=(2, 2),
                blocks_per_stage=1,
                hidden_dims=(4,),
                activation="tanh",
                use_batchnorm=False,
                loss="cross_entropy",
                seed=0,
            ),
            X_IMG6,
            LABELS_IMG,
        ),
        "Autoencoder": (
            Autoencoder(4, encoder_dims=(5,), latent_dim=2, activation="tanh", seed=0),
            X_REG,
            X_REG,
        ),
        "DenoisingAutoencoder": (
            DenoisingAutoencoder(
                4, encoder_dims=(5,), latent_dim=2, activation="tanh", noise_std=0.1, seed=0
            ),
            X_REG,
            X_REG,
        ),
        "VariationalAutoencoder": (
            VariationalAutoencoder(4, encoder_dims=(5,), latent_dim=2, activation="tanh", seed=0),
            X_REG,
            X_REG,
        ),
        "SparseMoE": (
            SparseMoE(
                4, 3, num_experts=2, hidden_dims=(3,), top_k=1, activation="tanh", seed=0
            ),
            X_REG,
            Y_REG,
        ),
        "DenseMoE": (
            DenseMoE(4, 3, num_experts=2, hidden_dims=(3,), activation="tanh", seed=0),
            X_REG,
            Y_REG,
        ),
        "Top1MoE": (
            Top1MoE(4, 3, num_experts=2, hidden_dims=(3,), activation="tanh", seed=0),
            X_REG,
            Y_REG,
        ),
        "Top2MoE": (
            Top2MoE(4, 3, num_experts=3, hidden_dims=(3,), activation="tanh", seed=0),
            X_REG,
            Y_REG,
        ),
        "ResidualMoE": (
            ResidualMoE(
                4, 3, num_experts=2, hidden_dims=(3,), top_k=1, model_dim=4, activation="tanh", seed=0
            ),
            X_REG,
            Y_REG,
        ),
        "HierarchicalMoE": (
            HierarchicalMoE(
                4,
                3,
                num_groups=2,
                experts_per_group=2,
                model_dim=4,
                hidden_dims=(3,),
                activation="tanh",
                seed=0,
            ),
            X_REG,
            Y_REG,
        ),
        "CNNMoE": (
            CNNMoE(
                input_shape=(5, 5, 1),
                num_classes=3,
                conv_channels=(2,),
                pool_size=2,
                model_dim=4,
                num_experts=2,
                hidden_dims=(3,),
                top_k=1,
                activation="tanh",
                use_batchnorm=False,
                seed=0,
            ),
            X_IMG,
            LABELS_IMG,
        ),
    }


ALL_ARCH_NAMES = list(small_architectures())


# --------------------------------------------------------------------- registry
class TestRegistry:
    def test_expected_classes_registered(self):
        names = list_architectures()
        for expected in [
            "mlp",
            "deep_mlp",
            "wide_mlp",
            "residual_mlp",
            "fully_connected_classifier",
            "fully_connected_regressor",
            "basic_cnn",
            "deep_cnn",
            "resnet_cnn",
            "cnn_classifier",
            "autoencoder",
            "denoising_autoencoder",
            "variational_autoencoder",
            "dense_moe",
            "sparse_moe",
            "top1_moe",
            "top2_moe",
            "residual_moe",
            "hierarchical_moe",
            "cnn_moe",
        ]:
            assert expected in names
        assert "multilayer_perceptron" in names and "cnn" in names and "vae" in names

    def test_get_architecture_normalisation(self):
        assert get_architecture("MLP") is MLP
        assert get_architecture("mlp") is MLP
        assert get_architecture("  MultiLayer-Perceptron ") is MLP
        assert get_architecture("fully-connected-classifier") is FullyConnectedClassifier
        assert get_architecture("VAE") is VariationalAutoencoder
        assert get_architecture("cnn-classifier") is CNNClassifier
        assert get_architecture(MLP) is MLP
        with pytest.raises(ValueError, match="Unknown architecture"):
            get_architecture("does_not_exist")

    def test_create_architecture(self):
        model = create_architecture("mlp", 3, 2, hidden_dims=(4,), seed=0)
        assert isinstance(model, MLP) and model.output_dim == 2
        clf = create_architecture("cnn-classifier", input_shape=(8, 8, 1), num_classes=2, seed=0)
        assert isinstance(clf, CNNClassifier)

    def test_register_duplicate_and_decorator(self):
        # Re-registering the same class is idempotent; a different class under a
        # taken name is rejected.
        assert register_architecture("mlp", MLP) is MLP
        class Other(MLP):
            pass
        with pytest.raises(ValueError, match="already registered"):
            register_architecture("mlp", Other)

        @register_architecture("tiny_custom_model", aliases=["tiny_custom_alias"])
        class TinyCustom(MLP):
            pass

        assert get_architecture("tiny-custom-model") is TinyCustom
        assert get_architecture("tiny_custom_alias") is TinyCustom
        assert TinyCustom(input_dim=2, output_dim=2, hidden_dims=(), seed=0).output_dim == 2
        with pytest.raises(ValueError):
            register_architecture("", TinyCustom)


# ---------------------------------------------------------------- model basics
class TestMLPFamily:
    def test_mlp_defaults_and_shapes(self):
        model = MLP(5, 3, hidden_dims=(8, 4), seed=0)
        assert model.input_dim == 5 and model.output_dim == 3
        assert isinstance(model.loss_fn, MSE)
        assert isinstance(model.optimizer, Adam)
        assert model.optimizer.lr == pytest.approx(0.001)
        assert model.get_config()["lr"] == pytest.approx(0.001)
        x = np.random.default_rng(0).normal(size=(6, 5))
        out = model.forward(x, training=False)
        assert out.shape == (6, 3)
        assert np.all(np.isfinite(out))
        model.eval()
        assert np.allclose(out, model.forward(x, training=False))

    def test_mlp_default_output_dim_and_empty_hidden(self):
        model = MLP(4, hidden_dims=(), seed=0)
        assert model.output_dim == 4
        # Only a single Dense layer.
        assert len(model.layers) == 1
        out = model.forward(X_REG, training=False)
        assert out.shape == (4, 4)

    def test_mlp_layers_with_norm_dropout_and_output_activation(self):
        model = MLP(
            4,
            2,
            hidden_dims=(6, 5),
            activation="tanh",
            output_activation="sigmoid",
            dropout=0.2,
            norm="layernorm",
            seed=0,
        )
        types = [type(l).__name__ for l in model.layers]
        assert types == [
            "Dense",
            "Tanh",
            "LayerNorm",
            "Dropout",
            "Dense",
            "Tanh",
            "LayerNorm",
            "Dropout",
            "Dense",
            "Sigmoid",
        ]
        out = model.forward(X_REG, training=False)
        assert np.all((out > 0) & (out < 1))

        bn_model = MLP(4, 2, hidden_dims=(6,), activation="relu", norm="batchnorm", seed=0)
        assert any(isinstance(l, nf.BatchNorm) for l in bn_model.layers)
        assert bn_model.get_config()["norm"] == "batchnorm"
        # BatchNorm running stats update in training mode, not in eval mode.
        before = bn_model.layers[2].running_mean.copy()
        bn_model.forward(X_REG, training=True)
        assert not np.array_equal(before, bn_model.layers[2].running_mean)
        frozen = bn_model.layers[2].running_mean.copy()
        bn_model.forward(X_REG, training=False)
        assert np.array_equal(frozen, bn_model.layers[2].running_mean)
        assert "batchnorm" in bn_model.summary(input_shape=(4,)).lower()

    def test_mlp_loss_override_and_learning_rate(self):
        model = MLP(4, 3, hidden_dims=(5,), loss="cross_entropy", optimizer="sgd", lr=0.2, l2=0.01, seed=0)
        assert isinstance(model.loss_fn, CrossEntropy)
        assert isinstance(model.optimizer, SGD)
        assert model.optimizer.lr == pytest.approx(0.2)
        assert model.l2 == pytest.approx(0.01)
        with_lr = MLP(4, 3, lr=0.05, seed=0)
        assert with_lr.optimizer.lr == pytest.approx(0.05)

    def test_deep_and_wide_defaults(self):
        deep = DeepMLP(3, 2, hidden_dims=(8, 6), dropout=0.0, seed=0)
        assert deep.hidden_dims == (8, 6)
        wide = WideMLP(3, 2, hidden_dims=(16,), seed=0)
        assert wide.hidden_dims == (16,)
        assert DeepMLP(3, 2).dropout == pytest.approx(0.1)
        assert WideMLP(3, 2).dropout == pytest.approx(0.0)
        assert DeepMLP(3, 2).hidden_dims == (256, 128, 64)
        assert WideMLP(3, 2).hidden_dims == (1024,)

    def test_fully_connected_classifier_and_regressor(self):
        clf = FullyConnectedClassifier(2, 3, hidden_dims=(6,), seed=0)
        assert isinstance(clf, MLP)
        assert isinstance(clf.loss_fn, CrossEntropy)
        assert clf.output_dim == 3 and clf.num_classes == 3
        x = np.random.default_rng(0).normal(size=(5, 2))
        logits = clf.predict(x)
        assert logits.shape == (5, 3)
        classes = clf.predict_classes(x, batch_size=2)
        assert classes.shape == (5,) and np.array_equal(classes, np.argmax(logits, axis=1))

        reg = FullyConnectedRegressor(2, hidden_dims=(6,), seed=0)
        assert isinstance(reg.loss_fn, MSE)
        assert reg.output_dim == 1
        assert reg.predict(x).shape == (5, 1)
        reg2 = FullyConnectedRegressor(2, output_dim=3, output_activation="tanh", seed=0)
        assert reg2.output_dim == 3
        assert np.all(np.abs(reg2.predict(x)) <= 1.0)

    def test_residual_mlp_shapes_and_shortcut(self):
        model = ResidualMLP(
            4, 6, hidden_dim=5, num_blocks=3, block_hidden_dim=7, activation="tanh", dropout=0.0, seed=0
        )
        assert model.input_layer is not None
        assert model.block_hidden_dim == 7
        assert len(model.blocks) == 3
        out = model.forward(X_REG, training=False)
        assert out.shape == (4, 6)
        same = ResidualMLP(4, 4, hidden_dim=4, num_blocks=1, seed=0)
        assert same.input_layer is None
        assert same.forward(X_REG, training=False).shape == (4, 4)

    def test_mlp_validation(self):
        with pytest.raises(ValueError):
            MLP(0, 2)
        with pytest.raises(ValueError):
            MLP(2, 0)
        with pytest.raises(ValueError):
            MLP(2, 2, hidden_dims=(0,))
        with pytest.raises(ValueError):
            MLP(2, 2, hidden_dims=(4,), dropout=1.0)
        with pytest.raises(ValueError):
            MLP(2, 2, hidden_dims=(4,), dropout=-0.1)
        with pytest.raises(ValueError):
            MLP(2, 2, norm="instancenorm")
        with pytest.raises(TypeError):
            MLP(2, 2, norm=123)
        with pytest.raises(ValueError):
            MLP(2, 2, activation="bogus")
        with pytest.raises(ValueError):
            MLP(2, 2, output_activation="bogus")
        with pytest.raises(ValueError):
            MLP(2, 2, lr=0.0)
        with pytest.raises(ValueError):
            MLP(2, 2, l1=-1.0)
        model = MLP(3, 2, hidden_dims=(4,), seed=0)
        with pytest.raises(ValueError, match="last dimension"):
            model.forward(np.ones((5, 4)))
        with pytest.raises(ValueError):
            model.forward(np.array(1.0))
        with pytest.raises(ValueError):
            ResidualMLP(4, 4, hidden_dim=4, num_blocks=0)


class TestCNNArchitectures:
    def test_basic_cnn_forward_and_defaults(self):
        model = BasicCNN(
            input_shape=(8, 8, 2),
            num_classes=4,
            conv_channels=(3, 4),
            hidden_dims=(5, 6),
            seed=0,
        )
        assert model.feature_shape == (2, 2, 4)
        assert isinstance(model.loss_fn, MSE)  # BasicCNN defaults to MSE
        x = np.random.default_rng(0).normal(size=(2, 8, 8, 2))
        out = model.forward(x, training=False)
        assert out.shape == (2, 4)

    def test_cnn_classifier_defaults_to_cross_entropy(self):
        model = CNNClassifier(input_shape=(8, 8, 1), num_classes=3, conv_channels=(2,), seed=0)
        assert isinstance(model.loss_fn, CrossEntropy)
        assert isinstance(model.optimizer, Adam)
        assert any(isinstance(l, nf.BatchNorm) for l in model.layers)
        x = np.random.default_rng(0).normal(size=(4, 8, 8, 1))
        logits = model.predict(x)
        assert logits.shape == (4, 3)
        assert np.array_equal(model.predict_classes(x), np.argmax(logits, axis=1))
        assert model.get_config()["use_batchnorm"] is True

    def test_deep_cnn_defaults(self):
        model = DeepCNN(input_shape=(16, 16, 1), num_classes=2, seed=0)
        assert isinstance(model, BasicCNN)
        assert model.conv_channels == (32, 64, 128)
        assert model.dropout == pytest.approx(0.2)
        assert model.use_batchnorm is True
        assert isinstance(model.loss_fn, MSE)
        assert model.feature_shape == (2, 2, 128)
        out = model.forward(np.random.default_rng(0).normal(size=(2, 16, 16, 1)))
        assert out.shape == (2, 2)

    def test_cnn_classifier_without_batchnorm(self):
        model = CNNClassifier(
            input_shape=(8, 8, 1), num_classes=2, conv_channels=(2,), use_batchnorm=False, seed=0
        )
        configs = [getattr(l, "use_bias", None) for l in model.layers if isinstance(l, nf.Conv2D)]
        assert configs == [True]
        assert not any(isinstance(l, nf.BatchNorm) for l in model.layers)

    def test_cnn_validation(self):
        with pytest.raises(ValueError, match="odd"):
            BasicCNN(input_shape=(8, 8, 1), kernel_size=2)
        with pytest.raises(ValueError):
            BasicCNN(input_shape=(8, 8))
        with pytest.raises(ValueError):
            BasicCNN(input_shape=(8, 8, 0))
        with pytest.raises(TypeError):
            BasicCNN(input_shape="bad")
        with pytest.raises(ValueError, match="pool_size"):
            BasicCNN(input_shape=(4, 4, 1), conv_channels=(2, 2), pool_size=4)
        with pytest.raises(ValueError):
            BasicCNN(input_shape=(8, 8, 1), conv_channels=())
        with pytest.raises(ValueError):
            BasicCNN(input_shape=(8, 8, 1), dropout=1.0)
        with pytest.raises(ValueError):
            BasicCNN(input_shape=(8, 8, 1), num_classes=0)
        model = BasicCNN(input_shape=(6, 6, 1), conv_channels=(2,), pool_size=2, seed=0)
        with pytest.raises(ValueError, match="4-D"):
            model.forward(np.ones((2, 6, 6)))
        with pytest.raises(ValueError, match="shape"):
            model.forward(np.ones((2, 5, 5, 1)))

    def test_resnet_forward_and_blocks(self):
        model = ResNetCNN(
            input_shape=(8, 8, 1),
            num_classes=3,
            channels=(4, 8),
            blocks_per_stage=2,
            hidden_dims=(6,),
            use_batchnorm=True,
            seed=0,
        )
        assert len(model.stages) == 2
        assert model.get_config()["channels"] == [4, 8]
        x = np.random.default_rng(0).normal(size=(3, 8, 8, 1))
        out = model.forward(x, training=True)
        assert out.shape == (3, 3)
        model.eval()
        assert np.array_equal(model.predict(x), model.predict(x))
        # BatchNorm running stats exist after training forward.
        bn_layers = [m for m in model.modules() if isinstance(m, nf.BatchNorm)]
        assert bn_layers and np.any(bn_layers[0].running_mean != 0)

        block = ResidualConvBlock(2, 4, stride=2, use_batchnorm=False, seed=0)
        assert block.shortcut is not None
        xb = np.random.default_rng(1).normal(size=(2, 6, 6, 2))
        ob = block(xb, training=False)
        assert ob.shape == (2, 3, 3, 4)
        assert block.backward(np.ones_like(ob)).shape == xb.shape
        with pytest.raises(ValueError):
            block(np.ones((2, 6, 6, 3)))
        with pytest.raises(ValueError):
            block(np.ones((6, 6, 2)))
        with pytest.raises(ValueError):
            ResNetCNN(input_shape=(8, 8, 1), channels=(), seed=0)
        with pytest.raises(ValueError):
            ResNetCNN(input_shape=(8, 8, 1), channels=(2,), blocks_per_stage=0, seed=0)
        plain = ResidualConvBlock(2, 2, use_batchnorm=False, seed=0)
        assert plain.shortcut is None


class TestAutoencoderFamily:
    def test_autoencoder_forward_and_helpers(self):
        model = Autoencoder(4, encoder_dims=(6, 5), latent_dim=3, activation="tanh", seed=0)
        assert model.self_supervised is True
        assert model.decoder_dims == (5, 6)
        assert isinstance(model.loss_fn, MSE)
        z = model.encode(X_REG, training=False)
        assert z.shape == (4, 3)
        rec = model.decode(z, training=False)
        assert rec.shape == (4, 4)
        pred = model.predict(X_REG)
        assert np.allclose(pred, model.reconstruct(X_REG))
        assert model.evaluate(X_REG) == pytest.approx(model.evaluate(X_REG, X_REG))
        assert model.forward(X_REG, training=False).shape == (4, 4)
        # Latent / output activations are optional.
        model2 = Autoencoder(
            4, encoder_dims=(5,), latent_dim=2, latent_activation="tanh", output_activation="sigmoid", seed=0
        )
        z2 = model2.encode(X_REG, training=False)
        assert np.all(np.abs(z2) <= 1.0)
        rec2 = model2.decode(z2, training=False)
        assert np.all((rec2 > 0) & (rec2 < 1))

    def test_autoencoder_validation(self):
        with pytest.raises(ValueError):
            Autoencoder(0)
        with pytest.raises(ValueError):
            Autoencoder(4, latent_dim=0)
        with pytest.raises(ValueError):
            Autoencoder(4, dropout=1.5)
        model = Autoencoder(4, encoder_dims=(5,), latent_dim=2, seed=0)
        with pytest.raises(ValueError):
            model.encode(np.ones((3, 5)))
        with pytest.raises(ValueError):
            model.decode(np.ones((3, 3)))
        with pytest.raises(ValueError):
            model.forward(np.ones((5,)))

    def test_denoising_autoencoder_noise_and_eval(self):
        model = DenoisingAutoencoder(
            4, encoder_dims=(6,), latent_dim=2, noise_type="gaussian", noise_std=0.5, seed=3
        )
        assert model.self_supervised is True and model.noise_type == "gaussian"
        model.train()
        out_t = model.forward(X_REG, training=True)
        model.eval()
        out_e = model.forward(X_REG, training=False)
        assert out_t.shape == out_e.shape == (4, 4)
        model.eval()
        # Eval mode is deterministic and noise-free.
        assert np.array_equal(model.predict(X_REG), model.predict(X_REG))
        assert np.array_equal(model.predict(X_REG), model.forward(X_REG, training=False))
        # Noisy training input changes the output compared to clean eval output.
        model.seed(0)
        a = model.forward(X_REG, training=True)
        model.seed(0)
        b = model.forward(X_REG, training=True)
        assert np.array_equal(a, b)
        assert not np.allclose(a, out_e)

        masked = DenoisingAutoencoder(4, encoder_dims=(5,), latent_dim=2, noise_type="masking", mask_prob=0.5, seed=0)
        masked.train()
        masked.seed(0)
        m1 = masked.forward(X_REG, training=True)
        masked.seed(0)
        m2 = masked.forward(X_REG, training=True)
        assert np.array_equal(m1, m2)
        masked.eval()
        assert np.allclose(masked.forward(X_REG, training=False), masked.decode(masked.encode(X_REG, training=False), training=False))
        with pytest.raises(ValueError):
            DenoisingAutoencoder(4, noise_type="salt")
        with pytest.raises(ValueError):
            DenoisingAutoencoder(4, noise_std=-1.0)
        with pytest.raises(ValueError):
            DenoisingAutoencoder(4, mask_prob=1.5)

    def test_vae_forward_encode_decode_sample(self):
        model = VariationalAutoencoder(4, encoder_dims=(6, 5), latent_dim=2, activation="tanh", beta=0.5, seed=0)
        assert model.self_supervised is True
        mu = model.encode(X_REG)
        assert mu.shape == (4, 2)
        mu2, logvar = model.encode_distribution(X_REG, training=False)
        assert np.array_equal(mu, mu2) and logvar.shape == (4, 2)
        # zero-initialised log-var head: unit variance at init before updates
        assert np.allclose(logvar, 0.0)

        model.eval()
        out = model.forward(X_REG, training=False)
        assert out.shape == (4, 4)
        assert np.array_equal(out, model.predict(X_REG))
        model.train()
        loss, grad = model.compute_loss(model.forward(X_REG, training=True), X_REG)
        assert set(model.last_losses) == {"recon_loss", "kl_loss", "loss"}
        assert loss == pytest.approx(model.last_losses["recon_loss"] + 0.5 * model.last_losses["kl_loss"])
        assert grad.shape == (4, 4)
        dx = model.backward(grad)
        assert dx.shape == (4, 4)

        samples = model.sample(3)
        assert samples.shape == (3, 4) and np.all(np.isfinite(samples))
        z = model.reparameterize(np.zeros((2, 2)), np.zeros((2, 2)), rng=np.random.default_rng(0))
        assert z.shape == (2, 2)
        dec = model.decode(z)
        assert dec.shape == (2, 4)

    def test_vae_variational_and_validation(self):
        model = VariationalAutoencoder(4, encoder_dims=(5,), latent_dim=2, seed=0)
        model.train()
        model.seed(0)
        a = model.forward(X_REG, training=True)
        model.seed(0)
        b = model.forward(X_REG, training=True)
        assert np.array_equal(a, b)
        model.eval()
        assert np.array_equal(model.forward(X_REG, training=False), model.forward(X_REG, training=False))
        with pytest.raises(ValueError):
            VariationalAutoencoder(4, beta=-0.1)
        with pytest.raises(ValueError):
            model.forward(np.ones((3, 5)))
        with pytest.raises(ValueError):
            model.forward(np.ones(4))
        with pytest.raises(ValueError):
            model.decode(np.ones((2, 3)))
        with pytest.raises(ValueError):
            model.reparameterize(np.zeros((2, 2)), np.zeros((2, 3)))
        with pytest.raises(RuntimeError):
            VariationalAutoencoder(4, encoder_dims=(5,), latent_dim=2).compute_loss(np.ones((2, 4)), np.ones((2, 4)))
        fresh = VariationalAutoencoder(4, encoder_dims=(5,), latent_dim=2, seed=0)
        with pytest.raises(RuntimeError):
            fresh.backward(np.ones((2, 4)))
        with pytest.raises(ValueError):
            model.sample(0)


class TestMoEArchitectures:
    def test_sparse_moe_defaults_and_routing(self):
        model = SparseMoE(
            4, 3, num_experts=4, hidden_dims=(6,), top_k=2, activation="tanh", seed=0
        )
        assert model.moe.strategy == "topk" and model.moe.dispatch == "sparse"
        assert model.moe.top_k == 2 and model.moe.num_experts == 4
        assert model.moe.normalize_gates is True
        out = model.forward(X_REG, training=False)
        assert out.shape == (4, 3)
        stats = model.routing_stats()
        assert stats["num_tokens"] == 4
        assert model.auxiliary_loss() == 0.0  # only architecture-level MoE layers define it
        assert stats["aux_loss"] == pytest.approx(model.total_auxiliary_loss())
        assert model.total_auxiliary_loss() > 0.0
        rec = model.loss_and_gradients(X_REG, Y_REG)
        assert rec["aux_loss"] > 0.0
        assert rec["loss"] == pytest.approx(rec["data_loss"] + rec["aux_loss"] + rec["reg_loss"])
        assert model.predict_classes(X_REG).shape == (4,)

    def test_dense_moe_soft_routing_no_aux(self):
        model = DenseMoE(4, 3, num_experts=3, hidden_dims=(5,), activation="tanh", seed=0)
        assert model.moe.strategy == "soft" and model.moe.dispatch == "dense"
        assert model.moe.top_k == 3
        assert model.moe.aux_loss_weight == 0.0
        out = model.forward(X_REG, training=False)
        assert out.shape == (4, 3)
        assert model.total_auxiliary_loss() == 0.0
        stats = model.routing_stats()
        assert stats["num_tokens"] == 4
        with pytest.raises(ValueError, match="strategy='soft'"):
            DenseMoE(4, 3, strategy="topk")
        with pytest.raises(ValueError, match="strategy='soft'"):
            DenseMoE(4, 3, dispatch="sparse")

    def test_top1_top2_and_residual_moe(self):
        t1 = Top1MoE(4, 3, num_experts=2, hidden_dims=(4,), activation="tanh", seed=0)
        assert t1.moe.top_k == 1
        with pytest.raises(ValueError):
            Top1MoE(4, 3, top_k=2)
        t2 = Top2MoE(4, 3, num_experts=3, hidden_dims=(4,), activation="tanh", seed=0)
        assert t2.moe.top_k == 2
        with pytest.raises(ValueError):
            Top2MoE(4, 3, top_k=1)
        with pytest.raises(ValueError):
            SparseMoE(4, 3, top_k=0)
        with pytest.raises(ValueError):
            SparseMoE(4, 3, aux_loss_weight=-1.0)
        with pytest.raises(ValueError):
            SparseMoE(4, 3, strategy="weird")

        res_same = ResidualMoE(
            4, 3, num_experts=2, hidden_dims=(4,), top_k=1, model_dim=4, activation="tanh", seed=0
        )
        assert res_same.shortcut is None
        assert res_same.forward(X_REG, training=False).shape == (4, 3)
        res_proj = ResidualMoE(
            4, 3, num_experts=2, hidden_dims=(4,), top_k=1, model_dim=6, activation="tanh", seed=0
        )
        assert res_proj.shortcut is not None and res_proj.shortcut.n_in == 4 and res_proj.shortcut.n_out == 6
        assert res_proj.forward(X_REG, training=False).shape == (4, 3)

    def test_hierarchical_moe_routing(self):
        model = HierarchicalMoE(
            4,
            3,
            num_groups=3,
            experts_per_group=2,
            model_dim=4,
            hidden_dims=(4,),
            activation="tanh",
            seed=0,
        )
        assert len(model.groups) == 3
        X = np.random.default_rng(0).normal(size=(6, 4))
        out = model.forward(X, training=False)
        assert out.shape == (6, 3)
        stats = model.routing_stats()
        assert stats["num_tokens"] == 6 and stats["num_experts"] == 3
        group_stats = model.group_routing_stats()
        assert len(group_stats) == 3
        active = [s for s in group_stats if s is not None]
        assert len(active) >= 1
        assert sum(s["num_tokens"] for s in active) == 6
        aux = model.auxiliary_loss()
        assert aux == pytest.approx(model.last_routing["aux_loss"])
        assert aux > 0.0
        assert model.loss_and_gradients(X[:4], Y_REG)["aux_loss"] >= aux - 1e-12
        with pytest.raises(RuntimeError):
            HierarchicalMoE(4, 3, seed=0).routing_stats()
        with pytest.raises(RuntimeError):
            HierarchicalMoE(4, 3, seed=0).backward(np.ones((2, 3)))
        with pytest.raises(ValueError):
            HierarchicalMoE(4, 3, num_groups=0)
        with pytest.raises(ValueError):
            HierarchicalMoE(4, 3, experts_per_group=0)

    def test_cnn_moe_forward(self):
        model = CNNMoE(
            input_shape=(8, 8, 1),
            num_classes=3,
            conv_channels=(2, 3),
            pool_size=2,
            model_dim=5,
            num_experts=3,
            hidden_dims=(4,),
            top_k=2,
            use_batchnorm=False,
            seed=0,
        )
        assert isinstance(model.loss_fn, CrossEntropy)
        x = np.random.default_rng(0).normal(size=(4, 8, 8, 1))
        out = model.forward(x, training=False)
        assert out.shape == (4, 3)
        assert model.routing_stats()["num_tokens"] == 4
        assert model.total_auxiliary_loss() > 0.0
        classes = model.predict_classes(x)
        assert classes.shape == (4,)
        rec = model.loss_and_gradients(x, np.array([0, 1, 2, 1]))
        assert rec["aux_loss"] > 0.0
        assert rec["loss"] == pytest.approx(rec["data_loss"] + rec["aux_loss"])
        with pytest.raises(ValueError):
            model.forward(np.ones((4, 8, 8, 2)))
        with pytest.raises(ValueError):
            model.forward(np.ones((4, 8, 8)))
        with pytest.raises(ValueError):
            CNNMoE(input_shape=(8, 8, 1), aux_loss_weight=-0.1)
        with pytest.raises(ValueError):
            CNNMoE(input_shape=(8, 8, 1), kernel_size=2)
        with pytest.raises(ValueError):
            CNNMoE(input_shape=(8, 8, 1), top_k=0)


# ---------------------------------------------- forward / config / save / load
@pytest.mark.parametrize("name", ALL_ARCH_NAMES)
def test_architecture_forward_and_config_roundtrip(name, tmp_path):
    model, x, _ = small_architectures()[name]
    model.eval()
    out = model.forward(x, training=False)
    assert isinstance(out, np.ndarray) and out.shape[0] == x.shape[0]
    assert np.all(np.isfinite(out))
    # get_config/from_config round-trip
    config = model.get_config()
    clone = type(model).from_config(config)
    assert isinstance(clone, type(model))
    assert clone.get_config() == config
    # registry lookup using the class name
    assert get_architecture(type(model).__name__)(**config) is not None
    # save / load through the generic loader
    path = model.save(tmp_path / f"{name}.npz", include_optimizer=True)
    loaded = nf.load_model(path)
    assert type(loaded) is type(model)
    assert loaded.get_config() == config
    loaded.eval()
    assert np.allclose(loaded.forward(x, training=False), out, atol=1e-12)
    assert isinstance(loaded.optimizer, type(model.optimizer))


@pytest.mark.parametrize("name", ALL_ARCH_NAMES)
def test_architecture_gradients(name, tmp_path):
    model, x, y = small_architectures()[name]
    if isinstance(model, (BasicCNN,)) and not isinstance(model, CNNClassifier):
        # BasicCNN/DeepCNN default to MSE unless configured; labels are integer
        # class ids here, so use one-hot regression targets for the MSE ones.
        if isinstance(model.loss_fn, MSE):
            y = np.eye(model.num_classes)[y]
    if isinstance(model, (CNNMoE, CNNClassifier)):
        y = LABELS_IMG
    if name == "DeepCNN":
        y = LABELS_IMG
    report = grad_check_model(model, x, y, eps=1e-6, rtol=1e-4, atol=1e-6)
    assert report["passed"], format_grad_check(report)
    assert report["max_abs_error"] < 1e-5


@pytest.mark.parametrize("name", ALL_ARCH_NAMES)
def test_architecture_save_load_after_training_step(name, tmp_path):
    model, x, y = small_architectures()[name]
    if isinstance(model, (BasicCNN,)) and not isinstance(model, CNNClassifier) and isinstance(model.loss_fn, MSE):
        y = np.eye(model.num_classes)[y]
    if name == "CNNMoE":
        y = LABELS_IMG
    model.zero_grad()
    out = model.forward(x, training=True)
    loss, grad = model.compute_loss(out, y)
    model.backward(grad)
    model.optimizer.step(model)
    path = model.save(tmp_path / f"{name}_trained.npz")
    loaded = nf.load_model(path)
    assert np.allclose(model.state_dict()[next(iter(model.state_dict()))], loaded.state_dict()[next(iter(loaded.state_dict()))])
    model.eval()
    loaded.eval()
    assert np.allclose(model.forward(x, training=False), loaded.forward(x, training=False), atol=1e-12)


# -------------------------------------------------------------------- training
class TestArchitectureTraining:
    def _blobs(self, n=20, seed=0):
        rng = np.random.default_rng(seed)
        X = np.vstack(
            [
                rng.normal(loc=(-1.2, -1.2), scale=0.4, size=(n, 2)),
                rng.normal(loc=(1.2, 1.2), scale=0.4, size=(n, 2)),
            ]
        )
        y = np.repeat([0, 1], n)
        order = rng.permutation(len(X))
        return X[order], y[order]

    def test_mlp_classifier_learns_blobs(self):
        X, y = self._blobs()
        model = FullyConnectedClassifier(2, 2, hidden_dims=(8,), lr=0.05, seed=0)
        hist = model.fit(X, y, epochs=40, batch_size=8, verbose=0, seed=0, val=(X, y))
        assert hist.history["loss"][-1] < hist.history["loss"][0] * 0.6
        # Validation metrics are tracked automatically for cross-entropy losses.
        assert "val_accuracy" in hist.history
        accuracy = model.evaluate(X, y, return_metrics=True)["accuracy"]
        assert accuracy > 0.9
        assert hist.history["val_accuracy"][-1] > 0.9
        assert np.mean(model.predict_classes(X) == y) > 0.9

    def test_regressor_learns_linear_function(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(40, 3))
        y = (X @ np.array([[1.5], [-2.0], [0.5]])).reshape(-1)
        model = FullyConnectedRegressor(3, hidden_dims=(8,), output_activation="tanh", lr=0.05, seed=2)
        # With a bounded tanh output the target must be bounded; use linear instead.
        model = FullyConnectedRegressor(3, hidden_dims=(8,), lr=0.05, seed=2)
        first = model.evaluate(X, y)
        hist = model.fit(X, y, epochs=60, batch_size=8, verbose=0, seed=0)
        assert hist.history["loss"][-1] < first
        assert model.evaluate(X, y, metrics=["r2"], return_metrics=True)["r2"] > 0.8

    def test_cnn_classifier_overfits_small_images(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(6, 8, 8, 1))
        y = np.array([0, 1, 2, 0, 1, 2])
        model = CNNClassifier(
            input_shape=(8, 8, 1),
            num_classes=3,
            conv_channels=(3,),
            pool_size=2,
            hidden_dims=(6,),
            lr=0.05,
            seed=0,
        )
        first = model.evaluate(X, y)
        hist = model.fit(X, y, epochs=25, batch_size=6, shuffle=False, verbose=0, seed=0)
        assert hist.history["loss"][-1] < first
        assert model.evaluate(X, y, return_metrics=True)["accuracy"] == pytest.approx(1.0)

    def test_autoencoder_trains_without_targets(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(32, 5))
        model = Autoencoder(5, encoder_dims=(8,), latent_dim=2, lr=0.02, seed=0)
        before = model.evaluate(X)
        hist = model.fit(X, epochs=30, batch_size=8, verbose=0, seed=0)
        assert len(hist) == 30
        assert model.evaluate(X) < before
        assert model.encode(X[:4]).shape == (4, 2)
        assert model.reconstruct(X[:4]).shape == (4, 5)
        # old y=None support in Trainer.evaluate
        assert isinstance(nf.Trainer(model, verbose=0).evaluate(X), dict)

    def test_denoising_autoencoder_trains_without_targets(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(24, 4))
        for noise_type in ("gaussian", "masking"):
            model = DenoisingAutoencoder(
                4, encoder_dims=(6,), latent_dim=2, noise_type=noise_type, lr=0.02, seed=0
            )
            before = model.evaluate(X)
            hist = model.fit(X, epochs=10, batch_size=8, verbose=0, seed=0)
            assert len(hist) == 10
            assert model.evaluate(X) <= before + 1e-9
            assert model.predict(X[:3]).shape == (3, 4)

    def test_vae_trains_without_targets(self):
        rng = np.random.default_rng(4)
        X = rng.normal(size=(24, 4))
        model = VariationalAutoencoder(4, encoder_dims=(6,), latent_dim=2, lr=0.02, seed=0)
        before = model.evaluate(X)
        hist = model.fit(X, epochs=15, batch_size=8, verbose=0, seed=0)
        assert len(hist) == 15
        assert model.evaluate(X) < before
        assert model.sample(4).shape == (4, 4)
        assert model.encode(X[:3]).shape == (3, 2)
        # total loss recorded in history includes KL
        assert hist.history["loss"][-1] < hist.history["loss"][0]
        assert model.last_losses["kl_loss"] > 0.0

    def test_sparse_moe_trains_and_reports_aux(self):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(24, 4))
        y = X @ rng.normal(size=(4, 2))
        model = SparseMoE(
            4,
            2,
            num_experts=4,
            hidden_dims=(6,),
            top_k=2,
            activation="tanh",
            lr=0.02,
            aux_loss_weight=0.01,
            seed=0,
        )
        before = model.evaluate(X, y)
        hist = model.fit(X, y, epochs=15, batch_size=8, verbose=0, seed=0)
        assert hist.history["loss"][-1] < before
        assert "aux_loss" in hist.history
        assert any(v > 0 for v in hist.history["aux_loss"])
        ev = model.evaluate(X, y, return_metrics=True)
        assert ev["aux_loss"] > 0.0
        assert ev["loss"] == pytest.approx(ev["data_loss"] + ev["aux_loss"])

    def test_dense_moe_trains_without_aux_loss(self):
        rng = np.random.default_rng(6)
        X = rng.normal(size=(16, 4))
        y = X @ rng.normal(size=(4, 2))
        model = DenseMoE(4, 2, num_experts=3, hidden_dims=(5,), activation="tanh", lr=0.02, seed=0)
        before = model.evaluate(X, y)
        hist = model.fit(X, y, epochs=8, batch_size=8, verbose=0, seed=0)
        assert hist.history["loss"][-1] < before
        assert "aux_loss" not in hist.history

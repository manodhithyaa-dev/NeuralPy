"""Built-in high-level architectures and the architecture registry."""

from .autoencoder import Autoencoder, DenoisingAutoencoder
from .base import Architecture
from .cnn import BasicCNN, CNNClassifier, DeepCNN
from .hierarchical_moe import HierarchicalMoE
from .mlp import (
    DeepMLP,
    FullyConnectedClassifier,
    FullyConnectedRegressor,
    MLP,
    ResidualMLP,
    WideMLP,
)
from .moe import CNNMoE, DenseMoE, ResidualMoE, SparseMoE, Top1MoE, Top2MoE
from .registry import (
    create_architecture,
    get_architecture,
    list_architectures,
    register_architecture,
)
from .resnet import ResNetCNN, ResidualConvBlock
from .vae import VariationalAutoencoder

register_architecture("mlp", MLP, aliases=["multilayer_perceptron", "dense_network"])
register_architecture("deep_mlp", DeepMLP)
register_architecture("wide_mlp", WideMLP)
register_architecture("residual_mlp", ResidualMLP, aliases=["resmlp", "resnet_mlp"])
register_architecture(
    "fully_connected_classifier",
    FullyConnectedClassifier,
    aliases=["classifier", "fc_classifier", "mlp_classifier"],
)
register_architecture(
    "fully_connected_regressor",
    FullyConnectedRegressor,
    aliases=["regressor", "fc_regressor", "mlp_regressor"],
)
register_architecture("basic_cnn", BasicCNN, aliases=["cnn"])
register_architecture("deep_cnn", DeepCNN)
register_architecture("resnet_cnn", ResNetCNN, aliases=["resnet"])
register_architecture("cnn_classifier", CNNClassifier)
register_architecture("autoencoder", Autoencoder, aliases=["ae"])
register_architecture("denoising_autoencoder", DenoisingAutoencoder, aliases=["dae"])
register_architecture("variational_autoencoder", VariationalAutoencoder, aliases=["vae"])
register_architecture("dense_moe", DenseMoE, aliases=["soft_moe"])
register_architecture("sparse_moe", SparseMoE, aliases=["moe"])
register_architecture("top1_moe", Top1MoE, aliases=["top_1_moe", "switch_moe"])
register_architecture("top2_moe", Top2MoE, aliases=["top_2_moe"])
register_architecture("residual_moe", ResidualMoE)
register_architecture("hierarchical_moe", HierarchicalMoE, aliases=["hier_moe"])
register_architecture("cnn_moe", CNNMoE)

__all__ = [
    "Architecture",
    "MLP",
    "DeepMLP",
    "WideMLP",
    "ResidualMLP",
    "FullyConnectedClassifier",
    "FullyConnectedRegressor",
    "BasicCNN",
    "DeepCNN",
    "ResNetCNN",
    "CNNClassifier",
    "ResidualConvBlock",
    "Autoencoder",
    "DenoisingAutoencoder",
    "VariationalAutoencoder",
    "DenseMoE",
    "SparseMoE",
    "Top1MoE",
    "Top2MoE",
    "ResidualMoE",
    "HierarchicalMoE",
    "CNNMoE",
    "register_architecture",
    "get_architecture",
    "list_architectures",
    "create_architecture",
]

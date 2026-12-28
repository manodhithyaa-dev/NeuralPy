"""Autoencoder and denoising autoencoder architectures (dense vector inputs)."""

from __future__ import annotations

import numpy as np

from ..core.initialization import resolve_init_name
from ..core.layer import ModuleList
from ..layers.activations import get_activation
from ..layers.dense import Dense
from ..layers.dropout import Dropout
from ..utils.random import get_rng
from ..utils.validation import check_positive_int
from .base import (
    Architecture,
    activation_name,
    metrics_to_config,
    resolve_dims,
)


def _mlp_layers(dims, initial, activation, dropout, init, rng, output_activation=None, final_init="xavier"):
    """Stack ``Dense -> activation -> dropout`` layers, ending with a linear layer."""
    layers = []
    prev = initial
    for width in dims:
        layers.append(Dense(prev, width, init=init, rng=rng))
        act = get_activation(activation)
        if act is not None:
            layers.append(act)
        if dropout > 0.0:
            layers.append(Dropout(dropout, rng=rng))
        prev = width
    return layers, prev


class Autoencoder(Architecture):
    """Fully-connected autoencoder: ``x -> encoder -> z -> decoder -> reconstruction``.

    The model is *self-supervised*: call ``model.fit(X)`` (without ``y``) or
    pass ``y=X``; targets are the inputs themselves.  ``predict(X)`` returns
    reconstructions, ``encode(X)`` returns latent codes and ``decode(Z)`` maps
    latent codes back to input space.

    Parameters
    ----------
    input_dim : int
    encoder_dims : sequence of int
        Hidden widths of the encoder before the bottleneck.
    latent_dim : int
        Bottleneck (latent code) size.
    decoder_dims : sequence of int, optional
        Hidden widths of the decoder; defaults to ``reversed(encoder_dims)``.
    activation : str
        Activation between layers.
    latent_activation, output_activation : str, optional
        Optional activations on the latent code / reconstruction.
    dropout : float
        Dropout after each hidden activation (both encoder and decoder).
    init : str
    loss : loss spec, default ``"mse"``
    optimizer : optimizer instance/name, default ``Adam(lr=lr)``
    """

    default_loss = "mse"
    self_supervised = True

    def __init__(
        self,
        input_dim: int,
        encoder_dims=(128, 64),
        latent_dim: int = 16,
        decoder_dims=None,
        activation: str = "relu",
        latent_activation: str | None = None,
        output_activation: str | None = None,
        dropout: float = 0.0,
        init: str = "he",
        loss=None,
        optimizer=None,
        lr: float = 1e-3,
        l1: float = 0.0,
        l2: float = 0.0,
        metrics=None,
        seed=None,
        name: str | None = None,
    ):
        super().__init__(loss=None, optimizer=None, name=name)
        self.input_dim = check_positive_int(input_dim, "input_dim")
        self.encoder_dims = resolve_dims(encoder_dims, "encoder_dims", allow_empty=True)
        self.latent_dim = check_positive_int(latent_dim, "latent_dim")
        if decoder_dims is None:
            decoder_dims = tuple(reversed(self.encoder_dims))
        self.decoder_dims = resolve_dims(decoder_dims, "decoder_dims", allow_empty=True)
        self.activation = activation_name(activation)
        self.latent_activation = activation_name(latent_activation)
        self.output_activation = activation_name(output_activation)
        dropout = float(dropout)
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        self.dropout = dropout
        self.init = resolve_init_name(init)
        rng = get_rng(seed) if seed is not None else None

        enc_layers, prev = _mlp_layers(
            self.encoder_dims, self.input_dim, activation, dropout, self.init, rng
        )
        enc_layers.append(Dense(prev, self.latent_dim, init="xavier", rng=rng))
        if self.latent_activation is not None:
            act = get_activation(self.latent_activation)
            if act is not None:
                enc_layers.append(act)
        self.encoder = ModuleList(enc_layers)

        dec_layers, prev = _mlp_layers(
            self.decoder_dims, self.latent_dim, activation, dropout, self.init, rng
        )
        dec_layers.append(Dense(prev, self.input_dim, init="xavier", rng=rng))
        if self.output_activation is not None:
            act = get_activation(self.output_activation)
            if act is not None:
                dec_layers.append(act)
        self.decoder = ModuleList(dec_layers)

        self._configure(loss=loss, optimizer=optimizer, lr=lr, l1=l1, l2=l2, metrics=metrics)
        self.metrics = metrics
        self._seed_rngs(self, seed)

    # ------------------------------------------------------------------ passes
    def _check_input(self, x):
        arr = np.asarray(x)
        if arr.ndim < 2 or arr.shape[-1] != self.input_dim:
            raise ValueError(
                f"{type(self).__name__} expected input of shape (..., {self.input_dim}), got {arr.shape}"
            )
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        return arr

    def encode(self, x, training=None):
        """Encode inputs to latent codes."""
        arr = self._check_input(x)
        training = self._resolve_training(training)
        h = arr
        for layer in self.encoder:
            h = layer(h, training=training)
        return h

    def decode(self, z, training=None):
        """Decode latent codes back to input space."""
        z_arr = np.asarray(z)
        if z_arr.ndim < 2 or z_arr.shape[-1] != self.latent_dim:
            raise ValueError(
                f"{type(self).__name__} expected latent code of shape (..., {self.latent_dim}), got {z_arr.shape}"
            )
        if not np.issubdtype(z_arr.dtype, np.floating):
            z_arr = z_arr.astype(np.float64)
        training = self._resolve_training(training)
        out = z_arr
        for layer in self.decoder:
            out = layer(out, training=training)
        return out

    def forward(self, x, training=None):
        arr = self._check_input(x)
        training = self._resolve_training(training)
        z = arr
        for layer in self.encoder:
            z = layer(z, training=training)
        out = z
        for layer in self.decoder:
            out = layer(out, training=training)
        return out

    def backward(self, grad):
        g = np.asarray(grad)
        for layer in reversed(self.decoder):
            g = layer.backward(g)
        for layer in reversed(self.encoder):
            g = layer.backward(g)
        return g

    # ------------------------------------------------------------- evaluation
    def evaluate(self, x, y=None, batch_size=None, return_metrics: bool = False, metrics=None):
        """Evaluate reconstruction loss; ``y`` defaults to ``x`` (clean targets)."""
        if y is None:
            y = x
        return super().evaluate(x, y, batch_size=batch_size, return_metrics=return_metrics, metrics=metrics)

    def reconstruct(self, x, batch_size=None):
        """Alias of :meth:`predict`: return reconstructions."""
        return self.predict(x, batch_size=batch_size)

    def get_config(self):
        return {
            "input_dim": self.input_dim,
            "encoder_dims": list(self.encoder_dims),
            "latent_dim": self.latent_dim,
            "decoder_dims": list(self.decoder_dims),
            "activation": self.activation,
            "latent_activation": self.latent_activation,
            "output_activation": self.output_activation,
            "dropout": self.dropout,
            "init": self.init,
            "lr": float(self.optimizer.lr) if self.optimizer is not None else 1e-3,
            "l1": self.l1,
            "l2": self.l2,
            "metrics": metrics_to_config(self.metrics),
            "name": self.name or None,
        }

    @classmethod
    def from_config(cls, config):
        return cls(**config)


class DenoisingAutoencoder(Autoencoder):
    """Autoencoder trained to reconstruct clean inputs from corrupted ones.

    During training (``training=True``) the input is corrupted before encoding:
    ``noise_type="gaussian"`` adds zero-mean Gaussian noise with standard
    deviation ``noise_std``; ``noise_type="masking"`` zeroes each input element
    independently with probability ``mask_prob``.  In evaluation mode no noise
    is added.  Targets (supplied as ``y`` or taken from ``X`` when fitting)
    are the *clean* inputs.
    """

    def __init__(
        self,
        input_dim: int,
        encoder_dims=(128, 64),
        latent_dim: int = 16,
        decoder_dims=None,
        activation: str = "relu",
        latent_activation: str | None = None,
        output_activation: str | None = None,
        dropout: float = 0.0,
        init: str = "he",
        noise_type: str = "gaussian",
        noise_std: float = 0.1,
        mask_prob: float = 0.2,
        loss=None,
        optimizer=None,
        lr: float = 1e-3,
        l1: float = 0.0,
        l2: float = 0.0,
        metrics=None,
        seed=None,
        name: str | None = None,
    ):
        noise_type = str(noise_type).strip().lower()
        if noise_type not in ("gaussian", "masking"):
            raise ValueError(f"noise_type must be 'gaussian' or 'masking', got {noise_type!r}")
        noise_std = float(noise_std)
        if not np.isfinite(noise_std) or noise_std < 0:
            raise ValueError(f"noise_std must be non-negative and finite, got {noise_std}")
        mask_prob = float(mask_prob)
        if not 0.0 <= mask_prob <= 1.0:
            raise ValueError(f"mask_prob must be in [0, 1], got {mask_prob}")
        self.noise_type = noise_type
        self.noise_std = noise_std
        self.mask_prob = mask_prob
        super().__init__(
            input_dim,
            encoder_dims=encoder_dims,
            latent_dim=latent_dim,
            decoder_dims=decoder_dims,
            activation=activation,
            latent_activation=latent_activation,
            output_activation=output_activation,
            dropout=dropout,
            init=init,
            loss=loss,
            optimizer=optimizer,
            lr=lr,
            l1=l1,
            l2=l2,
            metrics=metrics,
            seed=seed,
            name=name,
        )
        if self._rng is None:
            # Own generator so corruption noise is reproducible and grad-checkable.
            object.__setattr__(self, "_rng", get_rng(seed))

    def _corrupt(self, x):
        if self.noise_type == "gaussian":
            if self.noise_std == 0.0:
                return x
            return x + self.rng.normal(0.0, self.noise_std, size=x.shape)
        if self.mask_prob == 0.0:
            return x
        keep = self.rng.random(x.shape) >= self.mask_prob
        return x * keep

    def forward(self, x, training=None):
        arr = self._check_input(x)
        training = self._resolve_training(training)
        noisy = self._corrupt(arr) if training else arr
        return super().forward(noisy, training=training)

    def encode(self, x, training=None):
        arr = self._check_input(x)
        training = self._resolve_training(training)
        noisy = self._corrupt(arr) if training else arr
        return super().encode(noisy, training=training)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "noise_type": self.noise_type,
                "noise_std": self.noise_std,
                "mask_prob": self.mask_prob,
            }
        )
        return config


__all__ = ["Autoencoder", "DenoisingAutoencoder"]

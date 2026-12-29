"""Variational Autoencoder (VAE) with analytic ELBO gradients."""

from __future__ import annotations

import numpy as np

from ..core.initialization import resolve_init_name
from ..core.layer import ModuleList
from ..layers.activations import get_activation
from ..layers.dense import Dense
from ..layers.dropout import Dropout
from ..losses.base import resolve_loss
from ..losses.regression import MSE
from ..utils.random import get_rng
from ..utils.validation import check_positive_int, check_probability
from .base import (
    Architecture,
    activation_name,
    metrics_to_config,
    resolve_dims,
)


def _resolve_recon_loss(loss):
    """Accept a loss object/name, a saved loss metadata dict, or ``None`` (MSE)."""
    if loss is None:
        return MSE()
    if isinstance(loss, dict):
        from ..core.serialization import _loss_from_meta

        resolved = _loss_from_meta(loss)
        if resolved is None:
            raise ValueError(f"Cannot reconstruct reconstruction loss from {loss!r}")
        return resolved
    return resolve_loss(loss)


class VariationalAutoencoder(Architecture):
    """Dense variational autoencoder trained with the ``beta``-weighted ELBO.

    Objective per batch of ``N`` samples::

        loss = reconstruction_loss(x_hat, x) + beta * KL(q(z|x) || N(0, I))
        KL   = 0.5 * mean_n( sum_j (mu_j^2 + exp(logvar_j) - 1 - logvar_j) )

    The KL term is added inside :meth:`compute_loss` and its gradient is added
    to the reparameterization path inside :meth:`backward`; there is no
    auxiliary-loss double counting.  During training ``z = mu + exp(0.5 *
    logvar) * eps`` with ``eps ~ N(0, I)``; in evaluation mode ``z = mu``.

    Parameters
    ----------
    input_dim : int
    encoder_dims : sequence of int
        Hidden widths of the shared encoder trunk.  The mean and log-variance
        heads are linear layers ``Dense(last_hidden, latent_dim)``; the
        log-variance head is initialized to zero (unit initial variance).
    latent_dim : int
    decoder_dims : sequence of int, optional
        Hidden widths of the decoder (default: reversed ``encoder_dims``).
    activation : str
    output_activation : str, optional
    dropout : float
    init : str
    beta : float
        Weight of the KL term (``beta=1`` is the standard VAE; ``beta>1``
        encourages disentangled / lower-capacity latents).
    loss : reconstruction loss (default :class:`~numpyforge.losses.MSE`)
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
        output_activation: str | None = None,
        dropout: float = 0.0,
        init: str = "he",
        beta: float = 1.0,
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
        self.output_activation = activation_name(output_activation)
        dropout = check_probability(dropout, "dropout", allow_one=False)
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        self.dropout = dropout
        self.init = resolve_init_name(init)
        beta = float(beta)
        if not np.isfinite(beta) or beta < 0:
            raise ValueError(f"beta must be non-negative and finite, got {beta}")
        self.beta = beta
        self.recon_loss_fn = _resolve_recon_loss(loss)
        rng = get_rng(seed) if seed is not None else None

        enc = []
        prev = self.input_dim
        for width in self.encoder_dims:
            enc.append(Dense(prev, width, init=self.init, rng=rng))
            act = get_activation(activation)
            if act is not None:
                enc.append(act)
            if self.dropout > 0.0:
                enc.append(Dropout(self.dropout, rng=rng))
            prev = width
        self.encoder = ModuleList(enc)
        self.last_hidden_dim = prev
        self.mu_layer = Dense(prev, self.latent_dim, init="xavier", rng=rng)
        self.logvar_layer = Dense(prev, self.latent_dim, init="zeros", rng=rng)

        dec = []
        prev = self.latent_dim
        for width in self.decoder_dims:
            dec.append(Dense(prev, width, init=self.init, rng=rng))
            act = get_activation(activation)
            if act is not None:
                dec.append(act)
            if self.dropout > 0.0:
                dec.append(Dropout(self.dropout, rng=rng))
            prev = width
        dec.append(Dense(prev, self.input_dim, init="xavier", rng=rng))
        if self.output_activation is not None:
            act = get_activation(self.output_activation)
            if act is not None:
                dec.append(act)
        self.decoder = ModuleList(dec)

        self._cache = None
        self._kl = None
        self.last_losses = {}
        self._configure(loss=self.recon_loss_fn, optimizer=optimizer, lr=lr, l1=l1, l2=l2, metrics=metrics)
        self.metrics = metrics
        self._seed_rngs(self, seed)
        if self._rng is None:
            # Private generator so sampling is independent of the global RNG and
            # gradient checks can snapshot/restore it.
            object.__setattr__(self, "_rng", get_rng(None))

    # ------------------------------------------------------------------ model
    def _check_input(self, x):
        arr = np.asarray(x)
        if arr.ndim != 2 or arr.shape[1] != self.input_dim:
            raise ValueError(
                f"VariationalAutoencoder expects input of shape (batch, {self.input_dim}), got {arr.shape}"
            )
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        return arr

    def _encode_trunk(self, x, training):
        h = x
        for layer in self.encoder:
            h = layer(h, training=training)
        return h

    def _decode(self, z, training):
        out = z
        for layer in self.decoder:
            out = layer(out, training=training)
        return out

    def encode(self, x):
        """Return the mean ``mu`` of the approximate posterior (deterministic)."""
        arr = self._check_input(x)
        training = self._resolve_training(None)
        h = self._encode_trunk(arr, training)
        return self.mu_layer(h, training=training)

    def encode_distribution(self, x, training=None):
        """Return ``(mu, logvar)`` for inputs ``x``."""
        arr = self._check_input(x)
        training = self._resolve_training(training)
        h = self._encode_trunk(arr, training)
        return self.mu_layer(h, training=training), self.logvar_layer(h, training=training)

    def reparameterize(self, mu, logvar, rng=None):
        """Sample ``z = mu + std * eps`` with ``eps ~ N(0, I)``."""
        mu = np.asarray(mu, dtype=np.float64)
        logvar = np.asarray(logvar, dtype=np.float64)
        if mu.shape != logvar.shape:
            raise ValueError(f"mu shape {mu.shape} does not match logvar shape {logvar.shape}")
        gen = self.rng if rng is None else rng
        eps = gen.standard_normal(mu.shape)
        return mu + np.exp(0.5 * logvar) * eps

    def decode(self, z):
        """Decode latent codes ``z`` in evaluation mode."""
        z = np.asarray(z)
        if z.ndim != 2 or z.shape[1] != self.latent_dim:
            raise ValueError(f"Expected latent codes of shape (batch, {self.latent_dim}), got {z.shape}")
        if not np.issubdtype(z.dtype, np.floating):
            z = z.astype(np.float64)
        return self._decode(z, self._training)

    def sample(self, num_samples: int, rng=None):
        """Generate ``num_samples`` reconstructions from the prior ``N(0, I)``."""
        num_samples = check_positive_int(num_samples, "num_samples")
        gen = self.rng if rng is None else rng
        z = gen.standard_normal((num_samples, self.latent_dim))
        modes = [(m, m._training) for m in self.modules()]
        self.eval()
        try:
            return self._decode(z, False)
        finally:
            for m, mode in modes:
                object.__setattr__(m, "_training", mode)

    @staticmethod
    def _kl_per_sample(mu, logvar):
        return 0.5 * np.sum(mu * mu + np.exp(logvar) - 1.0 - logvar, axis=-1)

    def forward(self, x, training=None):
        arr = self._check_input(x)
        training = self._resolve_training(training)
        h = self._encode_trunk(arr, training)
        mu = self.mu_layer(h, training=training)
        logvar = self.logvar_layer(h, training=training)
        if training:
            eps = self.rng.standard_normal(mu.shape)
            std = np.exp(0.5 * logvar)
            z = mu + std * eps
        else:
            eps = None
            std = None
            z = mu
        out = self._decode(z, training)
        self._cache = {
            "h": h,
            "mu": mu,
            "logvar": logvar,
            "eps": eps,
            "std": std,
            "z": z,
            "training": training,
            "input_shape": arr.shape,
        }
        return out

    def compute_loss(self, pred, y):
        if self._cache is None:
            raise RuntimeError("VariationalAutoencoder.compute_loss requires a forward pass first")
        recon_loss, grad = self.recon_loss_fn(pred, y)
        mu = self._cache["mu"]
        logvar = self._cache["logvar"]
        kl = float(np.mean(self._kl_per_sample(mu, logvar)))
        self._kl = kl
        self.last_losses = {"recon_loss": float(recon_loss), "kl_loss": kl, "loss": float(recon_loss) + self.beta * kl}
        return float(recon_loss) + self.beta * kl, grad

    def backward(self, grad):
        c = self._cache
        if c is None:
            raise RuntimeError("VariationalAutoencoder.backward called before forward")
        mu, logvar, eps, std = c["mu"], c["logvar"], c["eps"], c["std"]
        batch = mu.shape[0]
        # Gradient of reconstruction loss through the decoder and z.
        d = np.asarray(grad)
        for layer in reversed(self.decoder):
            d = layer.backward(d)
        dz = d
        if eps is not None:
            dmu = dz + self.beta * mu / batch
            dlogvar = dz * eps * 0.5 * std + self.beta * 0.5 * (np.exp(logvar) - 1.0) / batch
        else:  # evaluation-mode backward (not used for training)
            dmu = dz + self.beta * mu / batch
            dlogvar = self.beta * 0.5 * (np.exp(logvar) - 1.0) / batch
        dh = self.mu_layer.backward(dmu) + self.logvar_layer.backward(dlogvar)
        g = dh
        for layer in reversed(self.encoder):
            g = layer.backward(g)
        self._cache = None
        return g

    # ------------------------------------------------------------- evaluation
    def evaluate(self, x, y=None, batch_size=None, return_metrics: bool = False, metrics=None):
        """Evaluate the ELBO loss; ``y`` defaults to ``x``."""
        if y is None:
            y = x
        return super().evaluate(x, y, batch_size=batch_size, return_metrics=return_metrics, metrics=metrics)

    def get_config(self):
        from ..core.serialization import _loss_to_meta

        return {
            "input_dim": self.input_dim,
            "encoder_dims": list(self.encoder_dims),
            "latent_dim": self.latent_dim,
            "decoder_dims": list(self.decoder_dims),
            "activation": self.activation,
            "output_activation": self.output_activation,
            "dropout": self.dropout,
            "init": self.init,
            "beta": self.beta,
            "loss": _loss_to_meta(self.recon_loss_fn),
            "lr": float(self.optimizer.lr) if self.optimizer is not None else 1e-3,
            "l1": self.l1,
            "l2": self.l2,
            "metrics": metrics_to_config(self.metrics),
            "name": self.name or None,
        }

    @classmethod
    def from_config(cls, config):
        return cls(**config)


__all__ = ["VariationalAutoencoder"]

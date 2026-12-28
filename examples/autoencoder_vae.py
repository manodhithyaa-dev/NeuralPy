"""Autoencoder and VariationalAutoencoder on low-dimensional synthetic data."""

from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from numpyforge import Autoencoder, VariationalAutoencoder
from numpyforge.architectures import DenoisingAutoencoder


def make_manifold(n=400, dim=8, seed=0):
    """Data lying near a 2-D nonlinear manifold embedded in 8-D space."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(-1.5, 1.5, size=(n, 1))
    s = rng.uniform(-1.0, 1.0, size=(n, 1))
    base = np.concatenate(
        [
            np.sin(t), np.cos(t), t * s, s, 0.5 * t**2, np.sin(2 * s), 0.3 * t, 0.2 * s,
        ],
        axis=1,
    )[:, :dim]
    return base + 0.02 * rng.normal(size=base.shape)


def main() -> None:
    X = make_manifold()
    X_train, X_test = X[:320], X[320:]

    # ---------------------------------------------------------- plain autoencoder
    ae = Autoencoder(
        input_dim=X.shape[1],
        encoder_dims=(16, 8),
        latent_dim=2,
        decoder_dims=(8, 16),
        activation="relu",
        output_activation=None,
        loss="mse",
        optimizer="adam",
        lr=0.01,
        seed=0,
    )
    history = ae.fit(X_train, epochs=40, batch_size=32, log_every=20, seed=0, verbose=1)
    recon = ae.reconstruct(X_test)
    mse = float(np.mean((recon - X_test) ** 2))
    print(f"Autoencoder test reconstruction MSE: {mse:.5f} (final train loss {history.history['loss'][-1]:.5f})")
    print(f"Latent codes shape: {ae.encode(X_test).shape}")

    # ------------------------------------------------------- denoising autoencoder
    dae = DenoisingAutoencoder(
        input_dim=X.shape[1],
        encoder_dims=(16,),
        latent_dim=2,
        noise_type="gaussian",
        noise_std=0.2,
        loss="mse",
        optimizer="adam",
        lr=0.01,
        seed=1,
    )
    dae.fit(X_train, epochs=20, batch_size=32, log_every=20, verbose=0, seed=0)
    clean_recon = dae.reconstruct(X_test)
    dae_mse = float(np.mean((clean_recon - X_test) ** 2))
    print(f"Denoising autoencoder clean-input reconstruction MSE: {dae_mse:.5f}")

    # ---------------------------------------------------------- variational AE
    vae = VariationalAutoencoder(
        input_dim=X.shape[1],
        encoder_dims=(16, 8),
        latent_dim=2,
        decoder_dims=(8, 16),
        beta=0.05,
        loss="mse",
        optimizer="adam",
        lr=0.01,
        seed=2,
    )
    vae.fit(X_train, epochs=50, batch_size=32, log_every=25, seed=0, verbose=1)
    mu, logvar = vae.encode_distribution(X_test)
    print(f"VAE latent mu shape: {mu.shape}, logvar shape: {logvar.shape}")
    print("VAE last training losses:", {k: round(v, 5) for k, v in vae.last_losses.items()})
    samples = vae.sample(4, rng=np.random.default_rng(0))
    print(f"VAE prior samples shape: {samples.shape}")
    print(f"VAE test ELBO loss: {vae.evaluate(X_test):.5f}")


if __name__ == "__main__":
    main()

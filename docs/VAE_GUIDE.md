# VAE Guide

`VariationalAutoencoder` (`numpyforge/architectures/vae.py`) is a dense,
variational autoencoder trained with a `beta`-weighted ELBO. It is a
self-supervised model: call `fit(X)` without `y`, or pass `y=X`; targets are
the inputs themselves. A non-variational `Autoencoder` and
`DenoisingAutoencoder` live in `numpyforge/architectures/autoencoder.py`.

See also: [Loss Functions](LOSS_FUNCTIONS.md), [Training Guide](TRAINING_GUIDE.md),
[Regularization](REGULARIZATION.md), [Neural Networks](NEURAL_NETWORKS.md),
[CNN Guide](CNN_GUIDE.md), [Checkpoints and Serialization](CHECKPOINTS_AND_SERIALIZATION.md).

## Objective

For a batch of `N` samples:

```text
loss = reconstruction_loss(x_hat, x) + beta * KL(q(z|x) || N(0, I))
KL   = 0.5 * mean_n( sum_j (mu_j^2 + exp(logvar_j) - 1 - logvar_j) )
```

- `beta=1.0` is the standard VAE; `beta > 1` penalizes the KL term more heavily.
  `beta` must be finite and non-negative.
- The KL term is added inside `compute_loss(pred, y)` and its gradient is added
  to the reparameterization path inside `backward(grad)`; there is no
  auxiliary-loss double counting. `compute_loss` returns
  `(loss, grad_reconstruction)` and `last_losses` records
  `{"recon_loss", "kl_loss", "loss"}`.
- During training, `z = mu + exp(0.5 * logvar) * eps` with `eps ~ N(0, I)`.
- In evaluation mode (`model.eval()` / `training=False`), `z = mu`; sampling
  noise is not used and the reconstruction is deterministic given the encoder
  parameters.

## Constructor

```python
VariationalAutoencoder(
    input_dim, encoder_dims=(128, 64), latent_dim=16, decoder_dims=None,
    activation="relu", output_activation=None, dropout=0.0, init="he",
    beta=1.0, loss=None, optimizer=None, lr=1e-3, l1=0.0, l2=0.0,
    metrics=None, seed=None, name=None,
)
```

- `encoder_dims` is the hidden widths of the shared encoder trunk.
  `mu_layer` and `logvar_layer` are `Dense(last_hidden, latent_dim)`;
  `mu_layer` uses `xavier` initialization and `logvar_layer` uses `zeros`
  (unit initial variance).
- `decoder_dims` defaults to `reversed(encoder_dims)`; the decoder ends with a
  `Dense(prev, input_dim, init="xavier")` followed by `output_activation` if
  given.
- `loss` defaults to `MSE`; it accepts a loss object/name or saved loss
  metadata dict. `optimizer` defaults to `Adam(lr=lr)` (a string optimizer name
  is resolved and its `lr` is set to `lr`).
- `dropout` is applied after each hidden activation in both encoder and
  decoder; `l1`/`l2` are model regularization strengths passed to `compile`.
- `seed` seeds module RNGs; the VAE always has a private generator used for
  reparameterization/sampling, so latent sampling does not consume the global
  NumPyForge RNG.

## Inputs and methods

Inputs are 2-D `(batch, input_dim)` float arrays; other shapes raise
`ValueError`.

| Method | Behaviour |
| --- | --- |
| `forward(x, training=None)` | Full pass returning `x_hat`; samples `z` in training mode and uses `z=mu` in eval mode. |
| `encode(x)` | Returns the posterior mean `mu` (deterministic load; uses the current module training mode). |
| `encode_distribution(x, training=None)` | Returns `(mu, logvar)`. |
| `decode(z)` | Decodes latent codes `(batch, latent_dim)` using the current training mode. |
| `reparameterize(mu, logvar, rng=None)` | Returns `mu + exp(0.5 * logvar) * eps`; uses `self.rng` unless `rng` is given. |
| `sample(num_samples, rng=None)` | Draws `z ~ N(0, I)` and decodes with the decoder temporarily in eval mode, restoring modes afterwards. Returns `(num_samples, input_dim)`. |
| `compute_loss(pred, y)` | Returns weighted ELBO and reconstruction gradient; requires a prior `forward`. |
| `backward(grad)` | Backprops reconstruction gradient plus KL gradient through `z = mu + std * eps`. |
| `fit(X, ...)` | Self-supervised mini-batch training (delegates to `Model.fit`/`Trainer`). |
| `predict(X, batch_size=None)` | Reconstructions in eval mode. |
| `evaluate(x, y=None, batch_size=None, return_metrics=False, metrics=None)` | Mean ELBO loss; `y` defaults to `x`. |

## Quick start

```python
import numpy as np
import numpyforge as nf

rng = np.random.default_rng(0)
X = rng.normal(size=(128, 8))

vae = nf.VariationalAutoencoder(
    input_dim=8, encoder_dims=(16, 8), latent_dim=2,
    decoder_dims=(8, 16), beta=0.5,
    loss="mse", optimizer="adam", lr=0.01, seed=0,
)
history = vae.fit(X, epochs=10, batch_size=32, verbose=0, seed=1)
print(sorted(history.history.keys()))
# includes 'loss', 'data_loss', 'val_*' only if validation is configured, 'lr', 'time'

mu, logvar = vae.encode_distribution(X[:4])
print(mu.shape, logvar.shape)            # (4, 2) (4, 2)

samples = vae.sample(4, rng=np.random.default_rng(0))
print(samples.shape)                     # (4, 8)

vae.eval()
z = vae.encode(X[:4])
recon = vae.decode(z)                    # deterministic (no sampling)
print(recon.shape)                       # (4, 8)
print(vae.last_losses.keys())            # dict_keys(['recon_loss', 'kl_loss', 'loss'])
```

`last_losses` is populated by `compute_loss`, so it reflects the most recent
loss evaluation (for example the last validation batch during `fit`, or a
manual `forward` + `compute_loss` call). The `history` loss is the total
weighted ELBO reported by `Trainer` (data loss plus regularization, with the
KL included in `data_loss` because it is part of `compute_loss`).

## Training notes

- `fit(X)` works without `y` because `self_supervised = True`; `Trainer`
  substitutes `y = X`. `evaluate(X)` also defaults `y = X`.
- Because KL is inside `compute_loss`/`backward`, `Model.loss_and_gradients`,
  `Model.train_step` and `Trainer` see the full ELBO in the data loss; no extra
  auxiliary term is involved.
- In eval mode the forward pass uses `z = mu`, so `evaluate` and `predict` are
  deterministic with respect to latent sampling (dropout, if enabled, is
  disabled in eval mode).
- If you use gradient checking on a VAE, prefer `nf.grad_check_model`, which
  handles stochastic layers with a fixed seed; see
  [Gradient Validation](GRADIENT_VALIDATION.md).
- With `use_batchnorm`-like architectures or parallel training, VAE sampling
  uses each replica's own RNG; see [Parallel Processing](PARALLEL_PROCESSING.md)
  for parity caveats.

## Limitations

- Dense vector inputs only (`(batch, input_dim)`); there is no convolutional
  VAE layer or image-shaped VAE architecture.
- The posterior is diagonal Gaussian and the KL is computed analytically
  against `N(0, I)`; the reconstruction loss is whatever loss you configure
  (default MSE).
- `decode(z)` and `encode(x)` use the model's current training mode; call
  `model.eval()` before deterministic inference if you want dropout disabled.
- The decoder/sample methods temporarily change module modes during `sample`;
  do not call them concurrently on a shared model instance from multiple
  threads (layers also cache forward state on `self`).
- `sample()` draws latent codes from the unit Gaussian prior; it does not
  expose a temperature or posterior sampling option.

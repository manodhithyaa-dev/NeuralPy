# Layers

Every layer is a `Module` with a NumPy `forward` and a hand-written
`backward`. This page lists the built-in layers, their constructor
signatures, input/output shapes and the gradient they accumulate. Element-wise
activations live in [Activations](ACTIVATIONS.md).

See also: [Neural Networks](NEURAL_NETWORKS.md),
[Mathematical Foundations](MATHEMATICAL_FOUNDATIONS.md),
[Backpropagation](BACKPROPAGATION.md), [Initialization](INITIALIZATION.md).

## Dense

```python
Dense(n_in, n_out, init="he", bias=True, rng=None, seed=None,
      gain=1.0, init_scale=None, init_value=None)
```

Affine map `y = x @ W + b` applied to the last axis. Inputs may have any
leading dimensions; the leading shape is preserved.

| Tensor | Shape |
| --- | --- |
| input `x` | `(..., n_in)` |
| weight `W` | `(n_in, n_out)`, `decay=True` |
| bias `b` | `(n_out,)`, `decay=False` (or `None`) |
| output | `(..., n_out)` |

`backward` accumulates `W.grad += x2d.T @ g2d` and `b.grad += g2d.sum(0)`,
and returns `dx = g2d @ W.data.T`.

## Flatten

```python
Flatten(start_dim=1)
```

Collapses dimensions from `start_dim` onward into one axis. `start_dim` must
be `>= 1` so the batch axis is kept. `(N, C, H, W) -> (N, C*H*W)`.

## Dropout

```python
Dropout(p=0.5, rng=None, seed=None)
```

**Inverted dropout.** During training each element is kept with probability
`1 - p` and surviving activations are scaled by `1 / (1 - p)`, so the
expected value is unchanged and inference is the identity. `p` must satisfy
`0 <= p < 1` (a rate of exactly 1 is rejected). In eval mode the layer is a
no-op and stores no mask.

## BatchNorm

```python
BatchNorm(num_features, momentum=0.9, eps=1e-5,
          affine=True, track_running_stats=True)
```

Normalizes over every axis except the last. For `(N, C)` inputs the
statistics are per-channel over the batch; for `(..., C)` they are computed
over all leading axes flattened.

$$\hat{x} = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad y = \gamma \hat{x} + \beta.$$

- Training uses the **biased** batch variance (`ddof=0`).
- Running statistics update as `running = momentum*running + (1-momentum)*batch`.
- Eval uses running statistics when `track_running_stats=True`; otherwise
  batch statistics are always used.
- `gamma`/`beta` are created with `decay=False`.

## LayerNorm

```python
LayerNorm(normalized_shape, eps=1e-5, elementwise_affine=True)
```

Normalizes the trailing `normalized_shape` axes (an int or tuple),
independently for every leading position. `(batch, seq, d)` with
`normalized_shape=d` normalizes each token's feature vector; a tuple such as
`(H, W)` normalizes each image's spatial map. `gamma`/`beta` have
`decay=False`.

## Conv2D

```python
Conv2D(in_channels, out_channels, kernel_size=3, stride=1, padding=0,
       dilation=1, groups=1, use_bias=True, init="he", rng=None, seed=None)
```

Channels-last 2-D convolution. `kernel_size` may be an int or a pair;
`stride`, `padding`, `dilation` are square single ints.

| Tensor | Shape |
| --- | --- |
| input | `(N, H, W, in_channels)` |
| weight `W` | `(kh, kw, in_channels // groups, out_channels)`, `decay=True` |
| bias `b` | `(out_channels,)`, `decay=False` |
| output | `(N, H_out, W_out, out_channels)` |

`in_channels` and `out_channels` must be divisible by `groups`. The forward
pass uses `im2col` (`numpyforge/core/operations.py`), which materializes
patches — exact but memory-heavy for large feature maps.

```python
import numpy as np, numpyforge as nf
conv = nf.Conv2D(3, 8, kernel_size=3, padding=1)
print(conv(np.zeros((2, 16, 16, 3))).shape)   # (2, 16, 16, 8)
```

## Pooling

```python
MaxPool2D(pool_size=2, stride=None, padding=0)
AvgPool2D(pool_size=2, stride=None, padding=0)
GlobalAveragePooling2D()
```

All expect 4-D NHWC inputs. `stride` defaults to `pool_size`. `MaxPool2D`
propagates the gradient to the first maximum on ties; `AvgPool2D` excludes
padded positions from the average. `GlobalAveragePooling2D` averages the
spatial axes: `(N, H, W, C) -> (N, C)`.

## Embedding

```python
Embedding(num_embeddings, embedding_dim, init="normal", init_scale=0.01,
          rng=None, seed=None)
```

Maps integer indices in `[0, num_embeddings)` to dense vectors. Input `(...)`
of integers, output `(..., embedding_dim)`; the weight is
`(num_embeddings, embedding_dim)` with `decay=False`. `backward` scatter-adds
into `weight.grad` with `np.add.at` and returns zeros for the integer input.

## MultiHeadAttention

```python
MultiHeadAttention(embed_dim, num_heads, dropout=0.0, bias=True,
                   causal=False, rng=None, seed=None)
```

Self-attention for `(batch, seq, embed_dim)` inputs. `embed_dim` must be
divisible by `num_heads`; `head_dim = embed_dim // num_heads`.

$$ \text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_{head}}}\right) V. $$

`forward(x, training=None, mask=None)` accepts a boolean `mask` broadcastable
to `(batch, heads, seq, seq)` where `True` **keeps** a key. `causal=True`
restricts position `t` to keys `<= t`; fully-masked query rows get all-zero
attention instead of `NaN`. Dropout is applied to the attention
probabilities during training.

## TransformerBlock

```python
TransformerBlock(embed_dim, num_heads, mlp_dim=None, dropout=0.0,
                 activation="gelu", causal=False, rng=None, seed=None)
```

Pre-norm encoder block: `h = x + dropout(attn(norm1(x)))`,
`y = h + dropout(ffn(norm2(h)))`. `mlp_dim` defaults to `4 * embed_dim`; the
FFN is `Dense -> activation -> Dense`. `activation=None`/`"linear"` is
replaced by `"gelu"`.

## Residual

```python
Residual(block, shortcut=None)
```

Additive skip connection `y = block(x) + shortcut(x)`. `shortcut` defaults to
the identity; pass a projection (e.g. `Dense`) when the block changes shape.
`backward` sums the gradients of the block and the shortcut.

## ResidualMLPBlock

```python
ResidualMLPBlock(dim, hidden_dim=None, activation="relu", dropout=0.0,
                 norm="layernorm", init="he", rng=None, seed=None)
```

Pre-normalized residual MLP:

$$ y = x + \text{dropout}\big(\text{Dense}(\text{act}(\text{Dense}(\text{norm}(x))))\big). $$

`hidden_dim` defaults to `2 * dim`. `norm` may be `None`, `"batchnorm"`,
`"layernorm"` or a `Module`; `resolve_norm(spec, num_features)` exposes the
resolver.

## Common notes

- Biases and normalization parameters are created with `decay=False`, so
  weight decay and L2 regularization skip them (see
  [Regularization](REGULARIZATION.md)).
- Every layer validates input shape and raises `ValueError` on mismatch.
- `get_config()` returns a JSON-serializable constructor description used by
  save/load.

# Attention and Transformers

NumPyForge provides multi-head **self-attention** and a pre-norm transformer
encoder block in `numpyforge/layers/attention.py`. There is no built-in
positional-encoding layer, tokenizer, cross-attention or decoder block; models
are assembled from `Embedding`, attention/transformer layers and dense heads.

See also: [Layers](LAYERS.md), [CNN Guide](CNN_GUIDE.md), [Training Guide](TRAINING_GUIDE.md),
[Backpropagation](BACKPROPAGATION.md), [Neural Networks](NEURAL_NETWORKS.md),
[MoE Guide](MOE_GUIDE.md).

## Quick start

```python
import numpy as np
import numpyforge as nf

rng = np.random.default_rng(0)
x = rng.normal(size=(2, 5, 16))          # (batch, seq, embed_dim)

attn = nf.MultiHeadAttention(embed_dim=16, num_heads=4, causal=True, seed=0)
y = attn(x, training=False)
print(y.shape)                            # (2, 5, 16)
```

## `MultiHeadAttention`

```python
MultiHeadAttention(embed_dim, num_heads, dropout=0.0, bias=True,
                   causal=False, rng=None, seed=None)
```

- Input is `(batch, seq, embed_dim)` — equivalently `(N, T, E)` — with
  `embed_dim % num_heads == 0`; `head_dim = embed_dim // num_heads`. Other
  ranks and empty sequences raise `ValueError`.
- It is plain **self-attention** over that `(N, T, E)` tensor: `q_proj`,
  `k_proj` and `v_proj` are all
  `Dense(embed_dim, embed_dim, init="xavier")` layers applied to the same input
  `x`, and `out_proj` projects the merged heads back to `embed_dim`.
- `dropout` is applied to the attention probabilities during training
  (`attn_dropout`); `bias=False` disables biases in all four projections.
- Scores are `Q Kᵀ / sqrt(head_dim)`; the context is `attn @ V`; heads are
  merged and projected by `out_proj`.

### Causal masking

```python
causal = nf.MultiHeadAttention(embed_dim=16, num_heads=4, causal=True, seed=1)
y_causal = causal(x, training=False)
# Position t attends only to key positions <= t.
```

With `causal=True`, a lower-triangular keep mask is combined (logical AND) with
any user-provided `mask`.

### `mask` argument

`forward(x, training=None, mask=None)` accepts a boolean array broadcastable to
`(batch, num_heads, seq, seq)`, where **`True` means the key position is kept
(allowed) and `False` means masked out**. A non-boolean array is cast to bool.

```python
mask = np.array([True, True, True, False, False])   # broadcasts over queries
y_padded = attn(x, training=False, mask=mask)
```

```python
# Fully masked query rows: every key is False for query row 4.
mask = np.ones((5, 5), dtype=bool)
mask[4, :] = False
y = attn(x, training=False, mask=mask)
# Attention weights for row 4 are all zero (not NaN, and not uniform).
```

Masked scores are filled with `-inf`. For query rows where every key is masked,
the attention weights are all zero instead of `NaN` or uniform weights. During
backward, those rows contribute zero attention gradient because the softmax
Jacobian uses the stored weights.

### State and caching

`forward` stores `(q, k, v, attn, attn_dropped, merged, arr.shape, batch, seq)`
on `self._cache`; `backward` consumes and clears it and requires `forward` to
have run first. Sharing one attention instance across concurrent threads is
therefore unsafe. `get_config()` returns `embed_dim`, `num_heads`, `dropout`,
`bias` and `causal`, so the layer round-trips through
`layer_to_config`/`layer_from_config` and model archives.

## `TransformerBlock`

```python
TransformerBlock(embed_dim, num_heads, mlp_dim=None, dropout=0.0,
                 activation="gelu", causal=False, rng=None, seed=None)
```

`TransformerBlock` is a **pre-norm** encoder block:

```text
h = x + dropout(attn(norm1(x)))
y = h + dropout(ffn(norm2(h)))
```

- `norm1` and `norm2` are `LayerNorm(embed_dim)`.
- `attn` is a `MultiHeadAttention(embed_dim, num_heads, dropout=dropout, causal=causal)`.
- `ffn` is `Sequential([Dense(embed_dim, mlp_dim, init="he"), activation, Dense(mlp_dim, embed_dim, init="he")])`.
- `mlp_dim` defaults to `4 * embed_dim`.
- `activation` defaults to `"gelu"`; `None` or `"linear"`/`"identity"`/`"none"`
  are replaced with `"gelu"`.
- When `dropout > 0`, residual-branch dropout (`drop1`, `drop2`) is applied
  after attention and after the FFN; `forward` forwards `mask` to the attention
  layer and returns a tensor of the same shape as `x`.
- `backward` reverses both residual branches, including the norms.

```python
block = nf.TransformerBlock(embed_dim=16, num_heads=4, mlp_dim=32, causal=True, seed=2)
out = block(x, training=False, mask=mask)
print(out.shape)                         # (2, 5, 16)
```

## A small classifier with `Sequential`

```python
import numpy as np
import numpyforge as nf

rng = np.random.default_rng(0)
tokens = rng.integers(0, 50, size=(16, 8))       # batch=16, seq=8
labels = rng.integers(0, 2, size=16)

model = nf.Sequential(
    [
        nf.Embedding(50, 16, seed=0),            # (16, 8) -> (16, 8, 16)
        nf.TransformerBlock(embed_dim=16, num_heads=4, causal=True, seed=1),
        nf.Flatten(),                            # (16, 8 * 16)
        nf.Dense(8 * 16, 2, seed=2),             # raw logits
    ],
    loss="cross_entropy",
    optimizer="adam",
)
history = model.fit(tokens, labels, epochs=3, batch_size=8, verbose=0, seed=0)
logits = model.predict(tokens)
print(logits.shape)                          # (16, 2)
```

`Embedding` maps integer indices `(...,)` to `(..., embedding_dim)` vectors.
Because there is no positional encoding layer, add positional information
yourself (for example concatenate or add sinusoidal features before the block).

## Limitations

- Attention computes and stores a `seq x seq` score/weight matrix per batch and
  head, so cost grows quadratically with sequence length.
- Multi-head attention is self-attention only; there is no separate
  query/key/value input API and no cross-attention layer.
- `dropout` in `MultiHeadAttention` is on attention weights only; the
  transformer block's `drop1`/`drop2` handle residual dropout.
- Dropout masks are sampled from the layer's RNG during training; use `seed=` /
  `model.seed()` for reproducible runs.
- Attention and transformer layers cache forward state on `self`, so one
  instance is not thread-safe.
- Gradients for custom attention variants can be verified with
  `nf.grad_check_layer`; see [Gradient Validation](GRADIENT_VALIDATION.md).

"""Multi-head self-attention and a transformer encoder block."""

from __future__ import annotations

import numpy as np

from ..core.layer import Layer
from ..core.model import Sequential
from ..core.operations import softmax
from ..utils.random import get_rng
from ..utils.validation import check_probability, check_positive_int
from .activations import get_activation
from .dense import Dense
from .dropout import Dropout
from .layernorm import LayerNorm


class MultiHeadAttention(Layer):
    """Multi-head self-attention for ``(batch, seq, embed_dim)`` inputs.

    Parameters
    ----------
    embed_dim : int
        Model width; must be divisible by ``num_heads``.
    num_heads : int
    dropout : float
        Dropout applied to the attention probabilities during training.
    causal : bool
        If ``True``, position ``t`` may only attend to positions ``<= t``.
    mask : optional bool array passed to ``forward``
        Broadcastable to ``(batch, heads, seq, seq)`` where ``True`` means the
        key position is **allowed** (kept) and ``False`` means masked out.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        causal: bool = False,
        rng=None,
        seed=None,
    ):
        super().__init__()
        self.embed_dim = check_positive_int(embed_dim, "embed_dim")
        self.num_heads = check_positive_int(num_heads, "num_heads")
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        self.head_dim = self.embed_dim // self.num_heads
        self.dropout = check_probability(dropout, "dropout", allow_one=False)
        self.use_bias = bool(bias)
        self.causal = bool(causal)
        rng = get_rng(seed) if seed is not None else rng
        self.q_proj = Dense(self.embed_dim, self.embed_dim, init="xavier", bias=bias, rng=rng)
        self.k_proj = Dense(self.embed_dim, self.embed_dim, init="xavier", bias=bias, rng=rng)
        self.v_proj = Dense(self.embed_dim, self.embed_dim, init="xavier", bias=bias, rng=rng)
        self.out_proj = Dense(self.embed_dim, self.embed_dim, init="xavier", bias=bias, rng=rng)
        self.attn_dropout = Dropout(self.dropout, rng=rng) if self.dropout > 0 else None
        self._cache = None

    def _split_heads(self, t, batch, seq):
        return t.reshape(batch, seq, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

    def _merge_heads(self, t, batch, seq):
        return t.transpose(0, 2, 1, 3).reshape(batch, seq, self.embed_dim)

    def _build_keep_mask(self, batch, seq, mask):
        keep = np.ones((batch, 1, seq, seq), dtype=bool)
        if self.causal:
            keep = keep & np.tril(np.ones((seq, seq), dtype=bool))[None, None, :, :]
        if mask is not None:
            m = np.asarray(mask)
            if m.dtype != bool:
                m = m.astype(bool)
            try:
                m = np.broadcast_to(m, (batch, self.num_heads, seq, seq))
            except ValueError as exc:
                raise ValueError(
                    f"mask with shape {np.shape(mask)} is not broadcastable to "
                    f"{(batch, self.num_heads, seq, seq)}"
                ) from exc
            keep = keep & m
        return keep

    def forward(self, x, training=None, mask=None):
        arr = np.asarray(x)
        if arr.ndim != 3:
            raise ValueError(f"MultiHeadAttention expects (batch, seq, embed_dim), got shape {arr.shape}")
        if arr.shape[-1] != self.embed_dim:
            raise ValueError(
                f"MultiHeadAttention expected embed_dim={self.embed_dim}, got input shape {arr.shape}"
            )
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        training = self._resolve_training(training)
        batch, seq, _ = arr.shape
        if seq == 0:
            raise ValueError("MultiHeadAttention received an empty sequence")
        q = self._split_heads(self.q_proj(arr, training=training), batch, seq)
        k = self._split_heads(self.k_proj(arr, training=training), batch, seq)
        v = self._split_heads(self.v_proj(arr, training=training), batch, seq)
        scale = 1.0 / np.sqrt(self.head_dim)
        scores = (q @ k.transpose(0, 1, 3, 2)) * scale
        keep = self._build_keep_mask(batch, seq, mask)
        if np.all(keep):
            attn = softmax(scores, axis=-1)
        else:
            # Masked entries are excluded with -inf.  For query rows where
            # every key is masked the softmax is defined as all zeros instead
            # of uniform weights (which -1e30 would produce).
            scores = np.where(keep, scores, -np.inf)
            row_has_keep = np.any(keep, axis=-1, keepdims=True)
            row_max = np.max(np.where(keep, scores, -np.inf), axis=-1, keepdims=True)
            row_max = np.where(row_has_keep, row_max, 0.0)
            exp = np.exp(scores - row_max)
            denom = np.sum(exp, axis=-1, keepdims=True)
            attn = np.divide(exp, denom, out=np.zeros_like(exp), where=denom > 0.0)
        attn_dropped = self.attn_dropout(attn, training=training) if self.attn_dropout is not None else attn
        context = attn_dropped @ v
        merged = self._merge_heads(context, batch, seq)
        out = self.out_proj(merged, training=training)
        self._cache = (q, k, v, attn, attn_dropped, merged, arr.shape, batch, seq)
        return out

    def backward(self, grad):
        if self._cache is None:
            raise RuntimeError("MultiHeadAttention.backward called before forward")
        q, k, v, attn, attn_dropped, merged, in_shape, batch, seq = self._cache
        grad = np.asarray(grad)
        if grad.shape != in_shape:
            raise ValueError(f"MultiHeadAttention gradient shape mismatch: expected {in_shape}, got {grad.shape}")
        d_merged = self.out_proj.backward(grad)
        d_context = d_merged.reshape(batch, seq, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        d_attn_dropped = d_context @ v.transpose(0, 1, 3, 2)
        d_v = attn_dropped.transpose(0, 1, 3, 2) @ d_context
        if self.attn_dropout is not None:
            d_attn = self.attn_dropout.backward(d_attn_dropped)
        else:
            d_attn = d_attn_dropped
        # Softmax Jacobian-vector product (masked entries have attention weight 0).
        d_scores = attn * (d_attn - np.sum(d_attn * attn, axis=-1, keepdims=True))
        d_scores = d_scores / np.sqrt(self.head_dim)
        d_q = d_scores @ k
        d_k = d_scores.transpose(0, 1, 3, 2) @ q
        d_q_in = self.q_proj.backward(self._merge_heads(d_q, batch, seq))
        d_k_in = self.k_proj.backward(self._merge_heads(d_k, batch, seq))
        d_v_in = self.v_proj.backward(self._merge_heads(d_v, batch, seq))
        self._cache = None
        return d_q_in + d_k_in + d_v_in

    def get_config(self):
        return {
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "dropout": self.dropout,
            "bias": self.use_bias,
            "causal": self.causal,
        }

    def extra_repr(self):
        return f"embed_dim={self.embed_dim}, num_heads={self.num_heads}, causal={self.causal}"


class TransformerBlock(Layer):
    """Pre-norm transformer encoder block: attention + position-wise MLP."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_dim: int | None = None,
        dropout: float = 0.0,
        activation: str = "gelu",
        causal: bool = False,
        rng=None,
        seed=None,
    ):
        super().__init__()
        self.embed_dim = check_positive_int(embed_dim, "embed_dim")
        self.mlp_dim = check_positive_int(
            4 * self.embed_dim if mlp_dim is None else mlp_dim, "mlp_dim"
        )
        self.dropout = check_probability(dropout, "dropout", allow_one=False)
        act_spec = activation
        if act_spec is None or (
            isinstance(act_spec, str) and act_spec.strip().lower() in ("linear", "identity", "none")
        ):
            act_spec = "gelu"
        self.activation = act_spec
        self.causal = bool(causal)
        rng = get_rng(seed) if seed is not None else rng
        self.norm1 = LayerNorm(self.embed_dim)
        self.attn = MultiHeadAttention(
            self.embed_dim, num_heads, dropout=self.dropout, causal=causal, rng=rng
        )
        self.norm2 = LayerNorm(self.embed_dim)
        ffn_layers = [
            Dense(self.embed_dim, self.mlp_dim, init="he", rng=rng),
            get_activation(act_spec),
            Dense(self.mlp_dim, self.embed_dim, init="he", rng=rng),
        ]
        self.ffn = Sequential(ffn_layers)
        self.drop1 = Dropout(self.dropout, rng=rng) if self.dropout > 0 else None
        self.drop2 = Dropout(self.dropout, rng=rng) if self.dropout > 0 else None
        self._cache = None

    def forward(self, x, training=None, mask=None):
        training = self._resolve_training(training)
        normed = self.norm1(x, training=training)
        attn_out = self.attn(normed, training=training, mask=mask)
        if self.drop1 is not None:
            attn_out = self.drop1(attn_out, training=training)
        h = x + attn_out
        normed2 = self.norm2(h, training=training)
        ffn_out = self.ffn(normed2, training=training)
        if self.drop2 is not None:
            ffn_out = self.drop2(ffn_out, training=training)
        out = h + ffn_out
        self._cache = True
        return out

    def backward(self, grad):
        if self._cache is None:
            raise RuntimeError("TransformerBlock.backward called before forward")
        d_ffn = self.drop2.backward(grad) if self.drop2 is not None else grad
        d_norm2 = self.ffn.backward(d_ffn)
        d_h = grad + self.norm2.backward(d_norm2)
        d_attn = self.drop1.backward(d_h) if self.drop1 is not None else d_h
        d_norm1 = self.attn.backward(d_attn)
        dx = d_h + self.norm1.backward(d_norm1)
        self._cache = None
        return dx

    def get_config(self):
        return {
            "embed_dim": self.embed_dim,
            "num_heads": self.attn.num_heads,
            "mlp_dim": self.mlp_dim,
            "dropout": self.dropout,
            "activation": self.activation,
            "causal": self.causal,
        }


__all__ = ["MultiHeadAttention", "TransformerBlock"]

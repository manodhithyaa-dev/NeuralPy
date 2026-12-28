"""Mixture-of-Experts layer with sparse, dense and soft routing."""

from __future__ import annotations

import inspect

import numpy as np

from ..core.layer import Module, ModuleList
from ..utils.random import get_rng
from ..utils.validation import check_positive_int
from .balancing import load_balancing_grad, load_balancing_loss
from .dispatch import (
    dense_dispatch_backward,
    dense_dispatch_forward,
    sparse_dispatch_backward,
    sparse_dispatch_forward,
)
from .expert import Expert, _as_tuple_dims
from .metrics import expert_specialization, routing_statistics, routing_visualization_data
from .router import Router
from .routing import gate_grad_to_raw_grad, normalize_gates, soft_routing, top_k_routing


def _make_expert(factory, index: int, seed):
    """Call an expert factory accepting ``(index, seed=...)`` or just ``(index,)``."""
    try:
        params = inspect.signature(factory).parameters
    except (TypeError, ValueError):
        params = None
    if params is not None and "seed" not in params and not any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
        return factory(index)
    return factory(index, seed=seed)


class MoELayer(Module):
    """Sparse (or soft/dense) Mixture-of-Experts layer.

    A linear-gated :class:`Router` produces probabilities ``p(x)`` over
    ``num_experts`` experts.  The layer combines expert outputs as
    ``y = sum_{e in top-k(x)} g_e(x) * Expert_e(x)``.

    Parameters
    ----------
    input_dim, output_dim : int
        Feature sizes.  ``output_dim`` defaults to ``input_dim``.
    num_experts : int
        Number of experts.
    hidden_dims : int or sequence of int, optional
        Hidden widths of every expert MLP (default: one hidden layer of width
        ``max(input_dim, output_dim)``).
    top_k : int
        Number of experts activated per token (top-k routing).
    strategy : {"topk", "soft"}
        ``"topk"`` routes each token to ``top_k`` experts.  ``"soft"`` (also
        called dense MoE) evaluates all experts and weights them by the full
        router distribution.
    dispatch : {"sparse", "dense"}
        For top-k routing: ``"sparse"`` only executes experts with assigned
        tokens (skipping inactive experts), ``"dense"`` executes all experts
        on the full batch and masks outputs.
    normalize_gates : bool, optional
        Normalize selected top-k gates so they sum to one.  Defaults to
        ``True`` when ``top_k > 1`` and ``False`` for top-1 (Switch-style)
        routing.
    aux_loss_weight : float
        Weight of the Switch-style load-balancing auxiliary loss
        ``E * sum_e f_e * P_e``.  Only applied for top-k routing; dense/soft
        routing always activates every expert, so no balancing term is added.
    expert_factory : callable, optional
        ``factory(index, seed=None) -> Module`` building expert ``index``.
        Defaults to :class:`Expert` configured from the other arguments.
        Custom factories must produce expert modules that
        accept/return 2-D ``(tokens, features)`` arrays.
    expert_parallel : object, optional
        Executor implementing ``forward(x, indices, gates, experts, training)``
        and ``backward(grad, cache, experts)`` (e.g.
        :class:`~numpyforge.parallel.ExpertParallelExecutor`).  Requires
        sparse top-k dispatch.

    Notes
    -----
    *Memory*: sparse dispatch skips inactive experts computationally, but all
    expert parameters are stored in memory regardless, so MoE does **not**
    reduce parameter storage.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int | None = None,
        num_experts: int = 4,
        hidden_dims=128,
        top_k: int = 1,
        strategy: str = "topk",
        dispatch: str = "sparse",
        normalize_gates: bool | None = None,
        aux_loss_weight: float = 0.01,
        activation: str = "relu",
        dropout: float = 0.0,
        init: str = "he",
        expert_factory=None,
        expert_parallel=None,
        router_temperature: float = 1.0,
        router_bias: bool = True,
        seed=None,
    ):
        super().__init__()
        self.input_dim = check_positive_int(input_dim, "input_dim")
        self.output_dim = self.input_dim if output_dim is None else check_positive_int(output_dim, "output_dim")
        self.num_experts = check_positive_int(num_experts, "num_experts")
        self.hidden_dims = _as_tuple_dims(
            (max(self.input_dim, self.output_dim),) if hidden_dims is None else hidden_dims
        )
        strategy = str(strategy).strip().lower()
        if strategy not in ("topk", "soft"):
            raise ValueError(f"strategy must be 'topk' or 'soft', got {strategy!r}")
        self.strategy = strategy
        dispatch = str(dispatch).strip().lower()
        if dispatch not in ("sparse", "dense"):
            raise ValueError(f"dispatch must be 'sparse' or 'dense', got {dispatch!r}")
        self.dispatch = dispatch
        self.top_k = check_positive_int(top_k, "top_k")
        if self.strategy == "topk" and self.top_k > self.num_experts:
            raise ValueError(f"top_k={self.top_k} cannot exceed num_experts={self.num_experts}")
        if normalize_gates is None:
            normalize_gates = self.strategy == "topk" and self.top_k > 1
        self.normalize_gates = bool(normalize_gates)
        aux_loss_weight = float(aux_loss_weight)
        if not np.isfinite(aux_loss_weight) or aux_loss_weight < 0.0:
            raise ValueError(f"aux_loss_weight must be non-negative and finite, got {aux_loss_weight}")
        self.aux_loss_weight = aux_loss_weight
        self.activation = activation if isinstance(activation, str) else type(activation).__name__
        dropout = float(dropout)
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        self.dropout = dropout
        self.init = init
        self.router_temperature = float(router_temperature)
        self.router_bias = bool(router_bias)
        if expert_parallel is not None:
            if self.strategy != "topk" or self.dispatch != "sparse":
                raise ValueError(
                    "expert_parallel is only supported for sparse top-k routing "
                    f"(got strategy={strategy!r}, dispatch={dispatch!r})"
                )
        self.expert_parallel = expert_parallel
        self._uses_custom_factory = expert_factory is not None

        if seed is None:
            children = None
        else:
            root = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
            children = root.spawn(self.num_experts + 1)
        self.router = Router(
            self.input_dim,
            self.num_experts,
            bias=self.router_bias,
            init="xavier",
            temperature=router_temperature,
            seed=None if children is None else children[0],
        )
        if expert_factory is None:
            factory = lambda i, seed=None: Expert(  # noqa: E731
                self.input_dim,
                self.output_dim,
                hidden_dims=self.hidden_dims,
                activation=activation,
                dropout=dropout,
                init=init,
                seed=seed,
            )
        else:
            if not callable(expert_factory):
                raise TypeError("expert_factory must be callable or None")
            factory = expert_factory
        experts = []
        for i in range(self.num_experts):
            expert_seed = None if children is None else children[i + 1]
            expert = _make_expert(factory, i, expert_seed)
            if not isinstance(expert, Module):
                raise TypeError(
                    f"expert_factory must return Module instances, got {type(expert).__name__} for expert {i}"
                )
            experts.append(expert)
        self.experts = ModuleList(experts)

        self._cache = None
        self._aux_loss = 0.0
        self.last_routing = None

    # ------------------------------------------------------------------ forward
    def _route(self, probs):
        """Return routing indices and gates used for dispatch (and raw info)."""
        n = probs.shape[0]
        if self.strategy == "soft":
            indices, gates = soft_routing(probs)
            return indices, gates, None, False
        indices, raw_gates = top_k_routing(probs, self.top_k)
        gates = normalize_gates(raw_gates) if self.normalize_gates else raw_gates
        return indices, gates, raw_gates, self.normalize_gates

    def forward(self, x, training=None):
        training = self._resolve_training(training)
        arr = np.asarray(x)
        if arr.ndim == 0 or arr.shape[-1] != self.input_dim:
            raise ValueError(
                f"MoELayer expected input with last dimension {self.input_dim}, got shape {arr.shape}"
            )
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        x2d = arr.reshape(-1, self.input_dim)
        n = x2d.shape[0]
        if n == 0:
            raise ValueError("MoELayer received an empty batch")
        probs = self.router(x2d, training=training)  # (N, E)
        indices, gates, raw_gates, normalized = self._route(probs)

        mode = "soft" if self.strategy == "soft" else self.dispatch
        if mode == "soft":
            # Soft routing uses the efficient dense path over all experts.
            # ``cache["mode"]`` stays "dense" so the dense backward applies.
            out, cache = dense_dispatch_forward(x2d, indices, gates, list(self.experts), training=training)
            cache["soft_routing"] = True
        elif mode == "sparse":
            if self.expert_parallel is not None:
                out, cache = self.expert_parallel.forward(x2d, indices, gates, list(self.experts), training=training)
            else:
                out, cache = sparse_dispatch_forward(x2d, indices, gates, list(self.experts), training=training)
        else:
            out, cache = dense_dispatch_forward(x2d, indices, gates, list(self.experts), training=training)

        if out.shape[1] != self.output_dim:
            raise ValueError(
                f"experts produced outputs of width {out.shape[1]}, expected {self.output_dim}"
            )

        if self.strategy == "topk" and self.aux_loss_weight > 0.0:
            self._aux_loss = self.aux_loss_weight * load_balancing_loss(probs, indices)
        else:
            self._aux_loss = 0.0

        self._cache = {
            "cache": cache,
            "mode": mode,
            "probs": probs,
            "indices": indices,
            "gates": gates,
            "raw_gates": raw_gates,
            "normalized": normalized,
            "in_shape": arr.shape,
            "x_dtype": np.result_type(arr.dtype, np.float64),
        }
        self.last_routing = {
            "probs": probs.copy(),
            "indices": indices.copy(),
            "gates": gates.copy(),
            "raw_gates": None if raw_gates is None else raw_gates.copy(),
            "aux_loss": float(self._aux_loss),
            "num_tokens": int(n),
        }
        return out.reshape(arr.shape[:-1] + (self.output_dim,))

    # ----------------------------------------------------------------- backward
    def compute_dprobs(self, grad):
        """Return the gradient of the total loss w.r.t. router probabilities."""
        if self._cache is None:
            raise RuntimeError("MoELayer.backward called before forward")
        c = self._cache
        g = np.asarray(grad)
        if g.shape != c["in_shape"][:-1] + (self.output_dim,):
            raise ValueError(
                f"MoELayer gradient shape mismatch: expected {c['in_shape'][:-1] + (self.output_dim,)}, got {g.shape}"
            )
        g2d = g.reshape(-1, self.output_dim)
        cache = c["cache"]
        if c["mode"] == "sparse":
            if self.expert_parallel is not None:
                dx, dgates = self.expert_parallel.backward(g2d, cache, list(self.experts))
            else:
                dx, dgates = sparse_dispatch_backward(g2d, cache, list(self.experts))
        else:
            dx, dgates = dense_dispatch_backward(g2d, cache, list(self.experts))
        probs = c["probs"]
        n = probs.shape[0]
        dprobs = np.zeros_like(probs, dtype=np.result_type(dgates, probs, np.float64))
        if c["mode"] == "soft":
            # gates == probs and every expert appears exactly once per token.
            dprobs += dgates
        else:
            draw = dgates
            if c["normalized"]:
                draw = gate_grad_to_raw_grad(dgates, c["raw_gates"])
            np.add.at(dprobs, (np.arange(n)[:, None], c["indices"]), draw)
            if self.aux_loss_weight > 0.0:
                dprobs += self.aux_loss_weight * load_balancing_grad(probs, c["indices"])
        return dx, dprobs

    def backward(self, grad):
        dx, dprobs = self.compute_dprobs(grad)
        dx_router = self.router.backward(dprobs)
        dx = dx + np.asarray(dx_router)
        return dx.reshape(self._cache["in_shape"])

    # --------------------------------------------------------------- aux / info
    def auxiliary_loss(self) -> float:
        return float(self._aux_loss)

    def routing_stats(self) -> dict:
        """Statistics of the most recent forward pass (raises if not run yet)."""
        if self.last_routing is None:
            raise RuntimeError("MoELayer has not processed any input yet")
        stats = routing_statistics(
            self.last_routing["probs"],
            self.last_routing["indices"],
            self.last_routing["gates"],
            aux_loss=self.last_routing["aux_loss"],
        )
        return stats

    def specialization(self, labels) -> dict:
        """Class/expert specialisation metrics for the most recent batch."""
        if self.last_routing is None:
            raise RuntimeError("MoELayer has not processed any input yet")
        return expert_specialization(self.last_routing["probs"], labels)

    def visualization_data(self, num_bins: int = 10) -> dict:
        """Plot-ready routing data for the most recent batch."""
        if self.last_routing is None:
            raise RuntimeError("MoELayer has not processed any input yet")
        return routing_visualization_data(
            self.last_routing["probs"], self.last_routing["indices"], num_bins=num_bins
        )

    def reset_routing_stats(self) -> None:
        self.last_routing = None
        self._aux_loss = 0.0

    # ------------------------------------------------------------- config/repr
    def get_config(self):
        return {
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "num_experts": self.num_experts,
            "hidden_dims": list(self.hidden_dims),
            "top_k": self.top_k,
            "strategy": self.strategy,
            "dispatch": self.dispatch,
            "normalize_gates": self.normalize_gates,
            "aux_loss_weight": self.aux_loss_weight,
            "activation": self.activation,
            "dropout": self.dropout,
            "init": self.init,
            "router_temperature": self.router_temperature,
            "router_bias": self.router_bias,
        }

    @classmethod
    def from_config(cls, config):
        return cls(**config)

    def extra_repr(self):
        return (
            f"input_dim={self.input_dim}, output_dim={self.output_dim}, "
            f"num_experts={self.num_experts}, top_k={self.top_k}, "
            f"strategy={self.strategy!r}, dispatch={self.dispatch!r}"
        )


__all__ = ["MoELayer"]

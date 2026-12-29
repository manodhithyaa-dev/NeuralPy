"""Hierarchical mixture-of-experts: a top-level group router over nested MoE groups."""

from __future__ import annotations

import numpy as np

from ..core.initialization import resolve_init_name
from ..core.layer import ModuleList
from ..layers.dense import Dense
from ..moe.balancing import load_balancing_grad, load_balancing_loss
from ..moe.metrics import routing_statistics
from ..moe.moe import MoELayer
from ..moe.router import Router
from ..moe.routing import top_k_routing
from ..utils.random import get_rng
from ..utils.validation import check_positive_int, check_probability
from .base import Architecture, metrics_to_config, resolve_dims


class HierarchicalMoE(Architecture):
    """Two-level Mixture of Experts.

    A top-level linear-softmax :class:`~numpyforge.moe.Router` assigns every
    token to exactly one *group* (Switch-style top-1 gate) and each group is
    itself a sparse top-k :class:`~numpyforge.moe.MoELayer` with
    ``experts_per_group`` experts.  The gate value multiplies the group output:

    ``y = head( sum_g 1[g(x)=g] * p_g(x) * GroupMoE_g(x) )``

    Auxiliary losses: the top router receives a Switch-style load-balancing
    loss (weight ``aux_loss_weight``) and every active group adds its own
    MoE load-balancing loss, so ``Model.total_auxiliary_loss()`` reports the
    sum.  Groups that receive no tokens are not executed.

    Parameters
    ----------
    input_dim, output_dim : int
        Feature sizes (``output_dim`` defaults to ``input_dim``).
    num_groups : int
        Number of first-level groups.
    experts_per_group : int
        Number of experts inside each group's MoE layer.
    model_dim : int, optional
        Width of each group's output representation (default: last entry of
        ``hidden_dims`` or ``output_dim``).
    hidden_dims : sequence of int
        Hidden widths of the expert MLPs inside every group.
    aux_loss_weight : float
        Weight of the load-balancing losses (top gate and group MoEs).
    """

    default_loss = "mse"

    def __init__(
        self,
        input_dim: int,
        output_dim: int | None = None,
        num_groups: int = 2,
        experts_per_group: int = 2,
        model_dim: int | None = None,
        hidden_dims=(64,),
        aux_loss_weight: float = 0.01,
        activation: str = "relu",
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
        self.output_dim = (
            self.input_dim if output_dim is None else check_positive_int(output_dim, "output_dim")
        )
        self.num_groups = check_positive_int(num_groups, "num_groups")
        self.experts_per_group = check_positive_int(experts_per_group, "experts_per_group")
        self.hidden_dims = resolve_dims(hidden_dims, "hidden_dims", allow_empty=True)
        self.model_dim = (
            (self.hidden_dims[-1] if self.hidden_dims else self.output_dim)
            if model_dim is None
            else check_positive_int(model_dim, "model_dim")
        )
        aux_loss_weight = float(aux_loss_weight)
        if not np.isfinite(aux_loss_weight) or aux_loss_weight < 0.0:
            raise ValueError(f"aux_loss_weight must be non-negative and finite, got {aux_loss_weight}")
        self.aux_loss_weight = aux_loss_weight
        self.activation = activation if isinstance(activation, str) else type(activation).__name__
        dropout = check_probability(dropout, "dropout", allow_one=False)
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        self.dropout = dropout
        self.init = resolve_init_name(init)
        children = (
            np.random.SeedSequence(seed).spawn(self.num_groups + 2) if seed is not None else None
        )
        self.gate = Router(
            self.input_dim,
            self.num_groups,
            bias=True,
            init="xavier",
            temperature=1.0,
            seed=None if children is None else children[0],
        )
        self.groups = ModuleList(
            [
                MoELayer(
                    self.input_dim,
                    self.model_dim,
                    num_experts=self.experts_per_group,
                    hidden_dims=self.hidden_dims,
                    top_k=1,
                    strategy="topk",
                    dispatch="sparse",
                    normalize_gates=False,
                    aux_loss_weight=self.aux_loss_weight,
                    activation=activation,
                    dropout=self.dropout,
                    init=init,
                    seed=None if children is None else children[g + 1],
                )
                for g in range(self.num_groups)
            ]
        )
        rng = get_rng(seed) if seed is not None else None
        self.head = Dense(
            self.model_dim,
            self.output_dim,
            init="xavier",
            rng=rng,
            seed=None if children is None else children[-1],
        )
        self._cache = None
        self._top_aux = 0.0
        self.last_routing = None
        self._configure(loss=loss, optimizer=optimizer, lr=lr, l1=l1, l2=l2, metrics=metrics)
        self.metrics = metrics
        self._seed_rngs(self, seed)

    def forward(self, x, training=None):
        arr = self._check_training_input(x, self.input_dim, type(self).__name__)
        training = self._resolve_training(training)
        x2d = arr.reshape(-1, self.input_dim)
        n = x2d.shape[0]
        if n == 0:
            raise ValueError("HierarchicalMoE received an empty batch")
        group_probs = self.gate(x2d, training=training)  # (N, G)
        top_idx, gates = top_k_routing(group_probs, 1)  # (N, 1)
        combined = np.zeros((n, self.model_dim), dtype=np.float64)
        entries = []
        # Groups that receive no tokens in this batch are skipped; clear their
        # per-batch state so stale auxiliary losses / routing stats from an
        # earlier batch are never counted in the current objective.
        for group in self.groups:
            group.reset_routing_stats()
        for g in range(self.num_groups):
            tok = np.flatnonzero(top_idx[:, 0] == g)
            if tok.size == 0:
                continue
            g_out = self.groups[g](x2d[tok], training=training)
            combined[tok] += gates[tok] * g_out
            entries.append((g, tok, g_out))
        top_aux = (
            self.aux_loss_weight * load_balancing_loss(group_probs, top_idx)
            if self.aux_loss_weight > 0.0
            else 0.0
        )
        self._top_aux = float(top_aux)
        out = self.head(combined, training=training)
        self._cache = {
            "x_shape": arr.shape,
            "gate_probs": group_probs,
            "top_idx": top_idx,
            "gates": gates,
            "entries": entries,
            "in_shape": arr.shape,
        }
        self.last_routing = {
            "probs": group_probs.copy(),
            "indices": top_idx.copy(),
            "gates": gates.copy(),
            "aux_loss": self._top_aux,
            "num_tokens": int(n),
        }
        return out.reshape(arr.shape[:-1] + (self.output_dim,))

    def backward(self, grad):
        c = self._cache
        if c is None:
            raise RuntimeError("HierarchicalMoE.backward called before forward")
        g = np.asarray(grad)
        expected = c["in_shape"][:-1] + (self.output_dim,)
        if g.shape != expected:
            raise ValueError(f"HierarchicalMoE backward expected gradient shape {expected}, got {g.shape}")
        dpre = self.head.backward(g.reshape(-1, self.output_dim))
        n = c["gate_probs"].shape[0]
        dx = np.zeros((n, self.input_dim), dtype=np.result_type(dpre, np.float64))
        dgates = np.zeros((n, 1), dtype=np.result_type(dpre, np.float64))
        for group_idx, tok, g_out in c["entries"]:
            g_tok = c["gates"][tok]
            dgates[tok, 0] = np.sum(dpre[tok] * g_out, axis=1)
            dx_sub = self.groups[group_idx].backward(g_tok * dpre[tok])
            dx[tok] += np.asarray(dx_sub)
        probs = c["gate_probs"]
        dprobs = np.zeros_like(probs, dtype=np.result_type(dgates, probs, np.float64))
        np.add.at(dprobs, (np.arange(n)[:, None], c["top_idx"]), dgates)
        if self.aux_loss_weight > 0.0:
            dprobs += self.aux_loss_weight * load_balancing_grad(probs, c["top_idx"])
        dx += np.asarray(self.gate.backward(dprobs))
        return dx.reshape(c["x_shape"])

    def auxiliary_loss(self) -> float:
        return float(self._top_aux)

    def routing_stats(self) -> dict:
        """Load-balancing statistics of the top-level group router."""
        if self.last_routing is None:
            raise RuntimeError("HierarchicalMoE has not processed any input yet")
        return routing_statistics(
            self.last_routing["probs"],
            self.last_routing["indices"],
            self.last_routing["gates"],
            aux_loss=self.last_routing["aux_loss"],
        )

    def group_routing_stats(self) -> list:
        """Per-group routing statistics (``None`` for groups that never ran)."""
        stats = []
        for group in self.groups:
            if group.last_routing is None:
                stats.append(None)
            else:
                stats.append(group.routing_stats())
        return stats

    def get_config(self):
        return {
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "num_groups": self.num_groups,
            "experts_per_group": self.experts_per_group,
            "model_dim": self.model_dim,
            "hidden_dims": list(self.hidden_dims),
            "aux_loss_weight": self.aux_loss_weight,
            "activation": self.activation,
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


__all__ = ["HierarchicalMoE"]

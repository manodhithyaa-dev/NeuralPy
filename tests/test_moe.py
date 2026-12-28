"""Tests for the mixture-of-experts engine (router, routing, balancing, dispatch, MoELayer)."""

from __future__ import annotations

import numpy as np
import pytest

from numpyforge import Dense, ReLU, SGD, Sequential
from numpyforge.core.gradients import format_grad_check, grad_check_layer, grad_check_model
from numpyforge.core.layer import Module
from numpyforge.core.parameter import Parameter
from numpyforge.moe import (
    Expert,
    MoELayer,
    Router,
    assignment_counts,
    build_expert_factory,
    dense_dispatch_backward,
    dense_dispatch_forward,
    expert_load,
    expert_specialization,
    expert_utilization,
    group_assignments,
    load_balancing_grad,
    load_balancing_loss,
    load_imbalance,
    normalized_mutual_information,
    router_confidence,
    router_entropy,
    routing_statistics,
    routing_visualization_data,
    soft_routing,
    sparse_dispatch_backward,
    sparse_dispatch_forward,
    token_specialization_split,
    gate_grad_to_raw_grad,
    normalize_gates,
    route,
    top1_routing,
    top2_routing,
    top_k_routing,
)
from numpyforge.parallel import ExpertParallelExecutor

from conftest import max_array_diff


# --------------------------------------------------------------------- routing
class TestRoutingHelpers:
    def test_top_k_routing_and_order(self):
        probs = np.array([[0.5, 0.3, 0.2], [0.1, 0.6, 0.3]])
        idx, gates = top_k_routing(probs, 2)
        assert idx.tolist() == [[0, 1], [1, 2]]
        assert np.allclose(gates, [[0.5, 0.3], [0.6, 0.3]])
        idx1, gates1 = top1_routing(probs)
        assert idx1.shape == (2, 1) and idx1.tolist() == [[0], [1]]
        idx2, gates2 = top2_routing(probs)
        assert np.array_equal(idx2, idx) and np.allclose(gates2, gates)

        # Ties are broken by the lower expert index (stable sort).
        tie_probs = np.array([[0.4, 0.4, 0.2]])
        tie_idx, tie_gates = top_k_routing(tie_probs, 2)
        assert tie_idx.tolist() == [[0, 1]]
        assert np.allclose(tie_gates, [[0.4, 0.4]])
        # k == num_experts returns all experts
        all_idx, all_gates = top_k_routing(probs, 3)
        assert all_idx.shape == (2, 3) and np.allclose(all_gates, np.sort(probs, axis=1)[:, ::-1])

    def test_top_k_validation(self):
        probs = np.array([[0.5, 0.5]])
        with pytest.raises(ValueError):
            top_k_routing(np.ones(3), 1)
        with pytest.raises(ValueError):
            top_k_routing(np.array([[np.nan, 1.0]]), 1)
        with pytest.raises(ValueError):
            top_k_routing(np.array([[-0.1, 1.1]]), 1)
        with pytest.raises(ValueError):
            top_k_routing(np.zeros((0, 2)), 1)
        with pytest.raises(ValueError):
            top_k_routing(probs, 0)
        with pytest.raises(ValueError):
            top_k_routing(probs, 3)
        with pytest.raises(TypeError):
            top_k_routing(probs, 1.0)
        with pytest.raises(TypeError):
            top_k_routing(probs, True)
        probs2 = np.array([[0.5, 0.3, 0.2], [0.1, 0.6, 0.3]])
        with pytest.raises(ValueError):
            top2_routing(np.zeros((1, 1)) + 0.5)  # only one expert

    def test_normalize_gates_and_gradient(self):
        gates = np.array([[2.0, 1.0, 1.0], [1.0, 3.0, 4.0]])
        norm = normalize_gates(gates)
        assert np.allclose(norm.sum(axis=1), 1.0)
        assert np.allclose(norm, [[0.5, 0.25, 0.25], [0.125, 0.375, 0.5]])
        with pytest.raises(ValueError):
            normalize_gates(np.array([[0.0, 0.0], [1.0, 1.0]]))
        with pytest.raises(ValueError):
            normalize_gates(np.array([1.0, 2.0]))

        # gate_grad_to_raw_grad matches a finite-difference check of
        # L = sum(grad_gates * normalize_gates(raw_gates)).
        rng = np.random.default_rng(0)
        raw = rng.uniform(0.1, 2.0, size=(4, 3))
        grad_gates = rng.normal(size=(4, 3))
        analytic = gate_grad_to_raw_grad(grad_gates, raw)
        eps = 1e-6
        numeric = np.zeros_like(raw)
        for index in np.ndindex(raw.shape):
            plus = raw.copy()
            plus[index] += eps
            minus = raw.copy()
            minus[index] -= eps
            f_plus = np.sum(grad_gates * normalize_gates(plus))
            f_minus = np.sum(grad_gates * normalize_gates(minus))
            numeric[index] = (f_plus - f_minus) / (2 * eps)
        assert np.allclose(analytic, numeric, atol=1e-8, rtol=1e-6)
        with pytest.raises(ValueError):
            gate_grad_to_raw_grad(np.ones((2, 2)), np.zeros((2, 2)))
        with pytest.raises(ValueError):
            gate_grad_to_raw_grad(np.ones((2, 2)), np.array([[1.0, 2.0]]))

    def test_soft_routing_and_route(self):
        probs = np.array([[0.2, 0.5, 0.3], [0.1, 0.1, 0.8]])
        idx, gates = soft_routing(probs)
        assert idx.tolist() == [[0, 1, 2], [0, 1, 2]]
        assert np.allclose(gates, probs) and gates is not probs
        assert np.allclose(probs.sum(axis=1), 1.0)

        idx2, gates2 = route(probs, "topk", top_k=2, normalize=True)
        assert idx2.tolist() == [[1, 2], [2, 0]]
        assert np.allclose(gates2.sum(axis=1), 1.0)
        assert np.allclose(gates2, [[0.625, 0.375], [0.8 / 0.9, 0.1 / 0.9]])
        idx3, gates3 = route(probs, "soft")
        assert np.array_equal(idx3, idx) and np.allclose(gates3, probs)
        with pytest.raises(ValueError):
            route(probs, "unknown")


# ---------------------------------------------------------------------- router
class TestRouter:
    def test_forward_probabilities_and_temperature(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(5, 3))
        router = Router(3, 4, seed=0)
        probs = router(x)
        assert probs.shape == (5, 4)
        assert np.allclose(probs.sum(axis=1), 1.0)
        assert np.all(probs > 0) and np.all(probs < 1)

        cold = Router(3, 4, temperature=0.5, seed=0)
        hot = Router(3, 4, temperature=2.0, seed=0)
        assert np.allclose(cold.W.data, hot.W.data)
        assert cold(x).max(axis=1).mean() > hot(x).max(axis=1).mean()

        # 3-D input preserves leading dims
        x3 = rng.normal(size=(2, 3, 3))
        assert router(x3).shape == (2, 3, 4)
        assert np.allclose(router.compute_logits(x3).reshape(-1, 4), router.compute_logits(x3.reshape(-1, 3)))

    def test_bias_and_parameters(self):
        router = Router(3, 4, bias=False, seed=0)
        assert router.b is None
        assert router.W.shape == (3, 4)
        assert [name for name, _ in router.named_parameters()] == ["W"]
        assert router.W.decay is True
        with_bias = Router(3, 4, bias=True, seed=0)
        assert with_bias.b is not None and with_bias.b.shape == (4,)
        assert with_bias.b.decay is False
        assert [name for name, _ in with_bias.named_parameters()] == ["W", "b"]

    def test_router_grad_check_and_validation(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(4, 3))
        for temperature in (1.0, 0.5, 2.0):
            router = Router(3, 4, temperature=temperature, seed=1)
            report = grad_check_layer(router, x)
            assert report["passed"], format_grad_check(report)
            assert report["max_abs_error"] < 1e-5
        no_bias = Router(3, 4, bias=False, seed=1)
        assert grad_check_layer(no_bias, x)["passed"]

        with pytest.raises(ValueError):
            Router(0, 3)
        with pytest.raises(ValueError):
            Router(3, 0)
        with pytest.raises(ValueError):
            Router(3, 4, temperature=0.0)
        with pytest.raises(ValueError):
            Router(3, 4, temperature=-1.0)
        with pytest.raises(ValueError):
            Router(3, 4, temperature=np.inf)
        with pytest.raises(ValueError):
            Router(3, 4, seed=0)(np.ones((2, 2)))
        with pytest.raises(ValueError):
            Router(3, 4, seed=0)(np.ones((2, 2))[:, :1].reshape(2))
        with pytest.raises(RuntimeError):
            Router(3, 4, seed=0).backward(np.ones((2, 4)))
        router = Router(3, 4, seed=0)
        router(x)
        with pytest.raises(ValueError):
            router.backward(np.ones((5, 4)))
        assert router.get_config() == {
            "input_dim": 3,
            "num_experts": 4,
            "bias": True,
            "init": "xavier",
            "temperature": 1.0,
        }


# ------------------------------------------------------- balancing & metrics
class TestBalancingAndMetrics:
    def test_load_balancing_loss_and_grad(self):
        # Uniform router + perfectly balanced top-1 assignments -> aux = 1.0
        probs = np.full((4, 4), 0.25)
        idx = np.arange(4)[:, None]
        assert load_balancing_loss(probs, idx) == pytest.approx(1.0)
        grad = load_balancing_grad(probs, idx)
        assert grad.shape == (4, 4)
        assert np.allclose(grad, 1.0 / 4.0)  # (E/N)*f_e = (4/4)*0.25

        # All tokens assigned to experts 0 and 1 (top-2): f = [.5,.5,0,0].
        idx2 = np.tile([0, 1], (4, 1))
        assert load_balancing_loss(probs, idx2) == pytest.approx(1.0)
        grad2 = load_balancing_grad(probs, idx2)
        assert np.allclose(grad2, np.tile([0.5, 0.5, 0.0, 0.0], (4, 1)))

        # Concentrated router + all tokens to expert 0 -> aux = E
        onehot = np.zeros((4, 4))
        onehot[:, 0] = 1.0
        assert load_balancing_loss(onehot, np.zeros((4, 1), dtype=int)) == pytest.approx(4.0)
        assert np.allclose(load_balancing_grad(onehot, np.zeros((4, 1), dtype=int)), [[1.0, 0, 0, 0]] * 4)

        # Analytical gradient matches finite differences treating f as constant.
        rng = np.random.default_rng(0)
        raw = rng.dirichlet(np.ones(4), size=5)
        idx3 = top_k_routing(raw, 2)[0]
        analytic = load_balancing_grad(raw, idx3)
        eps = 1e-6
        numeric = np.zeros_like(raw)
        for index in np.ndindex(raw.shape):
            plus = raw.copy()
            plus[index] += eps
            minus = raw.copy()
            minus[index] -= eps
            numeric[index] = (
                load_balancing_loss(plus, idx3) - load_balancing_loss(minus, idx3)
            ) / (2 * eps)
        assert np.allclose(analytic, numeric, atol=1e-8)

    def test_load_balancing_validation(self):
        probs = np.full((3, 2), 0.5)
        idx = np.zeros((3, 1), dtype=int)
        with pytest.raises(ValueError):
            load_balancing_loss(np.ones(2), idx)
        with pytest.raises(ValueError):
            load_balancing_loss(probs, idx, num_experts=3)
        with pytest.raises(ValueError):
            load_balancing_loss(probs, np.zeros((0, 1), dtype=int))
        with pytest.raises(ValueError):
            load_balancing_loss(probs, np.array([[2], [0], [0]]))
        with pytest.raises(ValueError):
            load_balancing_loss(probs, np.zeros((3, 1, 1), dtype=int))
        with pytest.raises(ValueError):
            load_balancing_grad(probs, idx, num_experts=3)
        with pytest.raises(ValueError):
            assignment_counts(np.full((2, 2), 2, dtype=int), 2)
        with pytest.raises(TypeError):
            assignment_counts(np.array([[0.5]]), 2)

    def test_counts_entropy_confidence(self):
        idx = np.array([[0, 1], [1, 2], [2, 2]])
        assert np.array_equal(assignment_counts(idx, 3), [1.0, 2.0, 3.0])
        assert np.array_equal(assignment_counts(np.zeros((2, 1), dtype=int), 3), [2.0, 0.0, 0.0])

        uniform = np.full((2, 4), 0.25)
        assert router_entropy(uniform) == pytest.approx(np.log(4))
        assert router_entropy(uniform, normalize=True) == pytest.approx(1.0)
        assert router_confidence(uniform) == pytest.approx(0.25)
        peaked = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        assert router_entropy(peaked) == pytest.approx(0.0)
        assert router_entropy(peaked, normalize=True) == pytest.approx(0.0)
        assert router_confidence(peaked) == pytest.approx(1.0)
        half = np.array([[0.5, 0.5]])
        assert router_entropy(half, normalize=True) == pytest.approx(1.0)
        with pytest.raises(ValueError):
            router_entropy(np.ones(3))
        with pytest.raises(ValueError):
            router_confidence(np.ones(3))

    def test_routing_statistics_and_helpers(self):
        probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.2, 0.3, 0.5], [0.1, 0.1, 0.8]])
        idx, gates = top_k_routing(probs, 2)
        stats = routing_statistics(probs, idx, gates, aux_loss=0.42)
        assert stats["num_tokens"] == 4 and stats["num_experts"] == 3
        assert stats["aux_loss"] == pytest.approx(0.42)
        assert np.array_equal(stats["expert_counts"], assignment_counts(idx, 3).astype(int))
        assert np.allclose(stats["expert_fractions"], stats["expert_counts"] / 8.0)
        assert stats["utilization"] == pytest.approx(1.0)
        assert stats["entropy"] == pytest.approx(router_entropy(probs))
        assert stats["normalized_entropy"] == pytest.approx(router_entropy(probs) / np.log(3))
        assert stats["confidence"] == pytest.approx(router_confidence(probs))
        assert stats["imbalance"] == pytest.approx(load_imbalance(topk_indices=idx))
        assert np.array_equal(stats["indices"], idx)
        assert np.allclose(stats["gates"], gates)
        assert np.array_equal(stats["max_probability_histogram"], [1, 1, 2])
        assert stats["expert_choice_fractions"].shape == (3, 3)

        load = expert_load(probs)
        assert load["counts"].tolist() == [1, 1, 2] and load["total_assignments"] == 4
        assert np.allclose(load["fractions"], [0.25, 0.25, 0.5])
        assert expert_utilization(probs) == pytest.approx(1.0)
        assert expert_utilization(probs=np.array([[1.0, 0.0], [1.0, 0.0]])) == pytest.approx(0.5)
        assert load_imbalance(probs=np.array([[1.0, 0.0], [1.0, 0.0]])) == pytest.approx(1.0)
        assert load_imbalance(topk_indices=np.array([[0], [1]])) == pytest.approx(0.0)
        assert load_imbalance(probs=np.array([[1.0, 0.0], [0.0, 1.0]])) == pytest.approx(0.0)
        with pytest.raises(ValueError):
            expert_load()
        with pytest.raises(ValueError):
            expert_load(probs=np.ones(2))
        with pytest.raises(ValueError):
            expert_load(topk_indices=np.zeros(2, dtype=int))

        assert normalized_mutual_information([0, 0, 1, 1], [0, 0, 1, 1]) == pytest.approx(1.0)
        assert normalized_mutual_information([0, 0, 1, 1], [1, 1, 0, 0]) == pytest.approx(1.0)
        assert normalized_mutual_information([0, 0, 0], [0, 1, 2]) == pytest.approx(0.0)
        assert normalized_mutual_information([1, 1], [2, 2]) == pytest.approx(1.0)
        assert normalized_mutual_information([], []) == pytest.approx(0.0)
        with pytest.raises(ValueError):
            normalized_mutual_information([0, 1], [0])

    def test_specialization_and_visualization(self):
        probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8]])
        labels = np.array([0, 0, 1, 1])
        spec = expert_specialization(probs, labels)
        assert np.array_equal(spec["classes"], [0, 1])
        assert np.allclose(spec["expert_choice_fractions"], [[1.0, 0.0], [0.0, 1.0]])
        assert spec["nmi"] == pytest.approx(1.0)
        assert np.allclose(spec["expert_dominance"], [1.0, 1.0])
        with pytest.raises(ValueError):
            expert_specialization(probs, labels[:-1])

        split = token_specialization_split(probs)
        assert split["chunk_ownership"].shape == (2, 2)
        assert split["sorted_indices"].shape == (4,)
        assert np.allclose(split["chunk_ownership"].sum(axis=1), 1.0)
        feats = np.arange(8.0).reshape(4, 2)
        split_f = token_specialization_split(probs, features=feats)
        assert len(split_f["chunk_means"]) == 2 and split_f["chunk_means"][0].shape == (2,)
        with pytest.raises(ValueError):
            token_specialization_split(probs, features=np.zeros((3, 2)))

        viz = routing_visualization_data(probs, num_bins=4)
        assert viz["confidence"].shape == (4,)
        assert viz["top1_expert"].tolist() == [0, 0, 1, 1]
        assert viz["expert_counts"].tolist() == [2, 2]
        assert viz["hist_counts"].sum() == 4
        assert len(viz["hist_edges"]) == 5
        assert np.allclose(viz["confidence"], [0.9, 0.8, 0.9, 0.8])


# -------------------------------------------------------------------- dispatch
class _ScaleExpert(Module):
    """Tiny deterministic expert used for dispatch unit tests."""

    def __init__(self, dim_in=3, dim_out=2, seed=0):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.W = Parameter(rng.normal(size=(dim_in, dim_out)), name="W")
        self.calls = []
        self._last_x = None

    def forward(self, x, training=None):
        arr = np.asarray(x, dtype=np.float64)
        self.calls.append(arr.shape[0])
        self._last_x = arr
        return arr @ self.W.data

    def backward(self, grad):
        grad = np.asarray(grad, dtype=np.float64)
        self.W.grad += self._last_x.T @ grad
        self._last_x = None
        return grad @ self.W.data.T


def make_experts(n=3, seed=0, kind="scale"):
    if kind == "scale":
        return [_ScaleExpert(3, 2, seed=seed + i) for i in range(n)]
    return [
        Expert(3, 2, hidden_dims=(4,), activation="tanh", dropout=0.0, seed=seed + i)
        for i in range(n)
    ]


class TestDispatch:
    def test_group_assignments(self):
        idx = np.array([[2, 0], [1, 2], [0, 2], [2, 1]])
        groups = group_assignments(idx, 4)
        assert [g[0] for g in groups] == [0, 1, 2]  # expert 3 inactive
        assert groups[0][1].tolist() == [0, 2] and groups[0][2].tolist() == [1, 0]
        assert groups[1][1].tolist() == [1, 3] and groups[1][2].tolist() == [0, 1]
        assert groups[2][1].tolist() == [0, 1, 2, 3] and groups[2][2].tolist() == [0, 1, 1, 0]
        assert group_assignments(np.zeros((0, 1), dtype=int), 3) == []
        with pytest.raises(ValueError):
            group_assignments(np.zeros(3, dtype=int), 2)
        with pytest.raises(ValueError):
            group_assignments(np.array([[3]]), 3)
        with pytest.raises(ValueError):
            group_assignments(np.array([[-1]]), 3)

    def test_sparse_skips_inactive_experts_and_dense_runs_all(self):
        x = np.random.default_rng(0).normal(size=(4, 3))
        idx = np.array([[0], [0], [1], [1]])
        gates = np.array([[0.6], [0.4], [0.8], [0.2]])
        experts = make_experts(3)
        out_s, cache_s = sparse_dispatch_forward(x, idx, gates, experts, training=False)
        assert out_s.shape == (4, 2)
        assert experts[0].calls == [2] and experts[1].calls == [2] and experts[2].calls == []
        assert np.allclose(out_s[:2], gates[:2] * (x[:2] @ experts[0].W.data))
        assert np.allclose(out_s[2:], gates[2:] * (x[2:] @ experts[1].W.data))

        experts_d = make_experts(3)
        out_d, cache_d = dense_dispatch_forward(x, idx, gates, experts_d, training=False)
        assert np.allclose(out_d, out_s)
        assert [e.calls for e in experts_d] == [[4], [4], [4]]

        # Backward parity on input and parameter grads.
        grad = np.random.default_rng(1).normal(size=(4, 2))
        dx_s, dg_s = sparse_dispatch_backward(grad, cache_s, experts)
        dx_d, dg_d = dense_dispatch_backward(grad, cache_d, experts_d)
        assert np.allclose(dx_s, dx_d) and np.allclose(dg_s, dg_d)
        for es, ed in zip(experts, experts_d):
            assert max_array_diff({"W": es.W.grad}, {"W": ed.W.grad}) == 0.0
        # Expert 2 was never called in sparse mode -> zero gradient.
        assert np.all(experts[2].W.grad == 0.0)
        manual_gate0 = np.sum(grad[:2] * (x[:2] @ experts[0].W.data), axis=1)
        assert np.allclose(dg_s[:2, 0], manual_gate0)

    def test_sparse_matches_dense_with_topk2_experts(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(6, 3))
        probs = rng.dirichlet(np.ones(3), size=6)
        idx, gates = top_k_routing(probs, 2)
        gates = normalize_gates(gates)
        grad = rng.normal(size=(6, 2))

        es = make_experts(3, kind="expert", seed=10)
        out_s, cache_s = sparse_dispatch_forward(x, idx, gates, es)
        dx_s, dg_s = sparse_dispatch_backward(grad, cache_s, es)
        grads_s = [{n: p.grad.copy() for n, p in e.named_parameters()} for e in es]

        ed = make_experts(3, kind="expert", seed=10)
        out_d, cache_d = dense_dispatch_forward(x, idx, gates, ed)
        dx_d, dg_d = dense_dispatch_backward(grad, cache_d, ed)
        grads_d = [{n: p.grad.copy() for n, p in e.named_parameters()} for e in ed]

        assert np.allclose(out_s, out_d, atol=1e-12)
        assert np.allclose(dx_s, dx_d, atol=1e-12)
        assert np.allclose(dg_s, dg_d, atol=1e-12)
        for gs, gd in zip(grads_s, grads_d):
            assert max_array_diff(gs, gd) < 1e-12

    def test_dispatch_validation(self):
        x = np.ones((3, 3))
        idx = np.zeros((3, 1), dtype=int)
        gates = np.ones((3, 1))
        experts = make_experts(2)
        with pytest.raises(ValueError):
            sparse_dispatch_forward(np.ones(3), idx, gates, experts)
        with pytest.raises(ValueError):
            sparse_dispatch_forward(x, np.zeros((2, 1), dtype=int), gates, experts)
        with pytest.raises(ValueError):
            sparse_dispatch_forward(x, idx, np.ones((2, 1)), experts)
        with pytest.raises(ValueError):
            sparse_dispatch_forward(x, idx, gates, experts[:0])
        with pytest.raises(RuntimeError):
            sparse_dispatch_forward(np.zeros((0, 3)), np.zeros((0, 1), dtype=int), np.zeros((0, 1)), experts)
        with pytest.raises(ValueError):
            sparse_dispatch_backward(np.ones((3, 2)), {"mode": "dense"}, experts)

        out, cache = sparse_dispatch_forward(x, idx, gates, experts)
        with pytest.raises(ValueError):
            sparse_dispatch_backward(np.ones((2, 2)), cache, experts)
        with pytest.raises(ValueError):
            dense_dispatch_forward(np.ones(3), idx, gates, experts)
        with pytest.raises(ValueError):
            dense_dispatch_forward(x, np.zeros((2, 1), dtype=int), gates, experts)
        with pytest.raises(ValueError):
            dense_dispatch_forward(x, idx, np.ones((3, 2)), experts)
        out_d, cache_d = dense_dispatch_forward(x, idx, gates, experts)
        with pytest.raises(ValueError):
            dense_dispatch_backward(np.ones((3, 2)), cache, experts)

        # Mismatched expert output widths are rejected.
        class Width(Module):
            def __init__(self, width):
                super().__init__()
                self.width = width

            def forward(self, inp, training=None):
                return np.ones((inp.shape[0], self.width))

        with pytest.raises(ValueError, match="width"):
            sparse_dispatch_forward(x, np.array([[0], [0], [1]]), gates, [Width(2), Width(1)])
        # Expert returning the wrong number of rows.
        class Short(Module):
            def forward(self, inp, training=None):
                return np.ones((inp.shape[0] - 1, 2))

        with pytest.raises(ValueError, match="returned shape"):
            sparse_dispatch_forward(x, idx, gates, [Short(), Short()])


# ------------------------------------------------------------------- MoELayer
def make_moe(**kwargs):
    defaults = dict(
        input_dim=3,
        output_dim=2,
        num_experts=3,
        hidden_dims=(4,),
        top_k=1,
        strategy="topk",
        dispatch="sparse",
        activation="tanh",
        dropout=0.0,
        seed=7,
    )
    defaults.update(kwargs)
    return MoELayer(**defaults)


class TestMoELayer:
    def test_defaults_and_config(self):
        layer = MoELayer(3, 2, num_experts=3, hidden_dims=(4,), seed=0)
        assert layer.top_k == 1 and layer.normalize_gates is False
        assert layer.aux_loss_weight == pytest.approx(0.01)
        assert len(layer.experts) == 3
        assert isinstance(layer.router, Router)
        assert isinstance(layer.experts[0], Expert)
        top2 = MoELayer(3, 2, num_experts=4, top_k=2, hidden_dims=(4,), seed=0)
        assert top2.normalize_gates is True
        config = layer.get_config()
        assert config["input_dim"] == 3 and config["output_dim"] == 2
        assert config["num_experts"] == 3 and config["hidden_dims"] == [4]
        assert "seed" not in config and "expert_factory" not in config and "expert_parallel" not in config
        clone = MoELayer(**config)
        assert clone.get_config() == config

    def test_forward_2d_and_3d_matches_manual(self):
        layer = make_moe(top_k=2, aux_loss_weight=0.05)
        x = np.random.default_rng(0).normal(size=(5, 3))
        layer.eval()
        out = layer(x, training=False)
        assert out.shape == (5, 2)
        probs = layer.router(x, training=False)
        idx, raw = top_k_routing(probs, 2)
        gates = normalize_gates(raw)
        assert np.allclose(gates.sum(axis=1), 1.0)
        manual = np.zeros((5, 2))
        for e in range(3):
            e_out = layer.experts[e](x, training=False)
            weight = np.where(idx == e, gates, 0.0).sum(axis=1)
            manual += weight[:, None] * e_out
        assert np.allclose(out, manual, atol=1e-12)
        stats = layer.routing_stats()
        assert stats["num_tokens"] == 5 and stats["num_experts"] == 3
        assert np.array_equal(stats["indices"], idx)
        assert layer.auxiliary_loss() == pytest.approx(0.05 * load_balancing_loss(probs, idx))
        assert layer.auxiliary_loss() > 0.0

        # 3-D inputs (batch, tokens, features) and integer inputs are handled.
        x3 = x.reshape(1, 5, 3)
        out3 = layer(x3, training=False)
        assert out3.shape == (1, 5, 2)
        assert np.allclose(out3.reshape(5, 2), out, atol=1e-12)
        int_out = layer(np.random.default_rng(0).integers(0, 3, size=(4, 3)).astype(np.float64), training=False)
        assert int_out.shape == (4, 2)

    def test_gate_normalization_and_raw_top1(self):
        # top-1: gates are raw max probabilities, summing to < 1 usually.
        layer = make_moe(top_k=1, seed=3)
        x = np.random.default_rng(1).normal(size=(10, 3))
        layer(x, training=False)
        stats = layer.routing_stats()
        assert stats["gates"].shape == (10, 1)
        probs = stats["probs"]
        assert np.allclose(stats["gates"][:, 0], probs.max(axis=1))
        layer2 = make_moe(top_k=2, seed=3)
        layer2(x, training=False)
        assert np.allclose(layer2.routing_stats()["gates"].sum(axis=1), 1.0)
        layer3 = make_moe(top_k=2, normalize_gates=False, seed=3)
        layer3(x, training=False)
        stats3 = layer3.routing_stats()
        top_probs = np.sort(stats3["probs"], axis=1)[:, ::-1][:, :2]
        assert np.allclose(stats3["gates"], top_probs)

    def test_sparse_vs_dense_dispatch_parity(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(7, 3))
        grad = rng.normal(size=(7, 2))
        sparse = make_moe(top_k=2, dispatch="sparse", aux_loss_weight=0.05, seed=11)
        dense = make_moe(top_k=2, dispatch="dense", aux_loss_weight=0.05, seed=11)
        out_s = sparse(x, training=False)
        out_d = dense(x, training=False)
        assert np.allclose(out_s, out_d, atol=1e-12)
        assert sparse.auxiliary_loss() == pytest.approx(dense.auxiliary_loss())
        sparse.zero_grad()
        dense.zero_grad()
        dx_s = sparse.backward(grad)
        dx_d = dense.backward(grad)
        assert np.allclose(dx_s, dx_d, atol=1e-12)
        sd = sparse.state_dict()
        dd = dense.state_dict()
        assert sd.keys() == dd.keys()
        assert max_array_diff(sd, dd) == 0.0
        for (ns, ps), (nd, pd) in zip(sparse.named_parameters(), dense.named_parameters()):
            assert ns == nd
            assert np.allclose(ps.grad, pd.grad, atol=1e-12), ns

    def test_soft_strategy(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(6, 3))
        grad = rng.normal(size=(6, 2))
        layer = make_moe(strategy="soft", top_k=3, aux_loss_weight=0.5, seed=5)
        layer.eval()
        out = layer(x, training=False)
        assert out.shape == (6, 2)
        probs = layer.router(x, training=False)
        manual = np.zeros((6, 2))
        for e in range(3):
            manual += probs[:, e : e + 1] * layer.experts[e](x, training=False)
        assert np.allclose(out, manual, atol=1e-12)
        assert layer.auxiliary_loss() == 0.0
        assert layer.routing_stats()["aux_loss"] == 0.0
        # Soft routing ignores top_k in the sense that all experts are used.
        stats = layer.routing_stats()
        assert stats["expert_counts"].tolist() == [6, 6, 6]
        dx = layer.backward(grad)
        assert dx.shape == (6, 3)
        # Manual gradient check for the soft path.
        report = grad_check_layer(layer, x, grad_output=grad)
        assert report["passed"], format_grad_check(report)

    def test_aux_loss_weight_scaling_and_zero(self):
        x = np.random.default_rng(4).normal(size=(8, 3))
        a = make_moe(aux_loss_weight=0.01, seed=9)
        b = make_moe(aux_loss_weight=0.1, seed=9)
        c = make_moe(aux_loss_weight=0.0, seed=9)
        a(x, training=False)
        b(x, training=False)
        c(x, training=False)
        assert a.auxiliary_loss() > 0.0
        assert b.auxiliary_loss() == pytest.approx(10 * a.auxiliary_loss())
        assert c.auxiliary_loss() == 0.0
        # Default top-1 (no normalization) still applies balancing aux.
        top2_disabled = make_moe(top_k=2, aux_loss_weight=0.0, seed=9)
        top2_disabled(x, training=False)
        assert top2_disabled.auxiliary_loss() == 0.0
        top2 = make_moe(top_k=2, seed=9)
        top2(x, training=False)
        assert top2.auxiliary_loss() > 0.0

    @pytest.mark.parametrize(
        "kind,kwargs",
        [
            ("top1_sparse", dict(top_k=1, dispatch="sparse")),
            ("top2_norm_sparse", dict(top_k=2, dispatch="sparse")),
            ("top2_raw_sparse", dict(top_k=2, dispatch="sparse", normalize_gates=False)),
            ("top1_dense", dict(top_k=1, dispatch="dense")),
            ("top2_dense", dict(top_k=2, dispatch="dense")),
            ("soft", dict(strategy="soft", top_k=3)),
            ("no_aux", dict(top_k=1, aux_loss_weight=0.0)),
        ],
    )
    def test_moe_grad_check(self, kind, kwargs):
        layer = MoELayer(
            input_dim=3,
            output_dim=2,
            num_experts=3,
            hidden_dims=(3,),
            activation="tanh",
            dropout=0.0,
            aux_loss_weight=0.05 if "aux_loss_weight" not in kwargs else kwargs["aux_loss_weight"],
            seed=11,
            **{k: v for k, v in kwargs.items() if k != "aux_loss_weight"},
        )
        x = np.random.default_rng(5).normal(size=(4, 3))
        report = grad_check_layer(layer, x, eps=1e-6, rtol=1e-4, atol=1e-6)
        assert report["passed"], format_grad_check(report)
        assert report["max_abs_error"] < 1e-5

    def test_training_update_reduces_loss(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(16, 3))
        y = rng.normal(size=(16, 2))
        layer = make_moe(top_k=2, aux_loss_weight=0.02, seed=2)
        opt = SGD(lr=0.05)
        losses = []
        for _ in range(30):
            layer.zero_grad()
            layer.last_routing = None
            out = layer(x, training=True)
            diff = out - y
            loss = 0.5 * float(np.mean(diff**2)) + layer.auxiliary_loss()
            losses.append(loss)
            layer.backward(diff / diff.size)
            opt.step(layer)
        assert losses[-1] < losses[0]
        # routing stats reflect the latest forward, not an earlier batch
        assert layer.routing_stats()["num_tokens"] == 16

    def test_routing_stats_errors_and_reset(self):
        layer = make_moe(seed=0)
        with pytest.raises(RuntimeError):
            layer.routing_stats()
        with pytest.raises(RuntimeError):
            layer.specialization(np.array([0, 1]))
        with pytest.raises(RuntimeError):
            layer.visualization_data()
        x = np.random.default_rng(0).normal(size=(4, 3))
        layer(x, training=False)
        spec = layer.specialization(np.array([0, 0, 1, 1]))
        assert set(spec) == {"classes", "expert_choice_fractions", "nmi", "expert_dominance"}
        viz = layer.visualization_data(num_bins=5)
        assert viz["hist_counts"].sum() == 4
        layer.reset_routing_stats()
        assert layer.auxiliary_loss() == 0.0
        with pytest.raises(RuntimeError):
            layer.routing_stats()
        # backward still works after stats were reset because the cache is separate
        layer(x, training=False)
        layer.reset_routing_stats()
        assert layer.backward(np.ones((4, 2))).shape == (4, 3)

    def test_custom_experts_and_factory(self):
        calls = []

        def factory(index, seed=None):
            calls.append((index, seed is not None))
            return Expert(3, 2, hidden_dims=(4,), activation="tanh", dropout=0.0, seed=seed)

        layer = MoELayer(3, 2, num_experts=2, hidden_dims=(4,), expert_factory=factory, seed=3)
        assert calls == [(0, True), (1, True)]
        assert isinstance(layer.experts[0], Expert)
        x = np.random.default_rng(0).normal(size=(4, 3))
        report = grad_check_layer(layer, x)
        assert report["passed"], format_grad_check(report)

        # A factory without a ``seed`` parameter is still accepted.
        class NoSeedExpert(Module):
            def __init__(self, index):
                super().__init__()
                self.W = Parameter(np.full((3, 2), 0.1 * (index + 1)), name="W")
                self._x = None

            def forward(self, x, training=None):
                self._x = np.asarray(x, dtype=np.float64)
                return self._x @ self.W.data

            def backward(self, grad):
                self.W.grad += self._x.T @ grad
                return np.asarray(grad) @ self.W.data.T

        layer2 = MoELayer(3, 2, num_experts=2, expert_factory=NoSeedExpert)
        assert isinstance(layer2.experts[1], NoSeedExpert)
        assert np.all(layer2.experts[1].W.data == 0.2)
        assert layer2(x, training=False).shape == (4, 2)

        bf = build_expert_factory(3, 2, (4,), activation="tanh", dropout=0.0)
        assert isinstance(bf(0, seed=1), Expert)
        assert isinstance(bf(0), Expert)

    def test_validation_errors(self):
        with pytest.raises(ValueError):
            make_moe(strategy="nope")
        with pytest.raises(ValueError):
            make_moe(dispatch="nope")
        with pytest.raises(ValueError):
            make_moe(top_k=4)
        with pytest.raises(ValueError):
            make_moe(top_k=0)
        with pytest.raises(ValueError):
            make_moe(aux_loss_weight=-0.1)
        with pytest.raises(ValueError):
            make_moe(aux_loss_weight=np.nan)
        with pytest.raises(ValueError):
            make_moe(dropout=1.0)
        with pytest.raises(ValueError):
            make_moe(expert_parallel=ExpertParallelExecutor(backend="sequential"), dispatch="dense")
        with pytest.raises(ValueError):
            make_moe(expert_parallel=ExpertParallelExecutor(backend="sequential"), strategy="soft")
        with pytest.raises(TypeError):
            make_moe(expert_factory=5)
        with pytest.raises(TypeError):
            MoELayer(3, 2, num_experts=2, expert_factory=lambda i: object())
        with pytest.raises(TypeError):
            MoELayer(3, 2, num_experts=2, hidden_dims=("a",))
        with pytest.raises(ValueError):
            MoELayer(3, 2, num_experts=2, hidden_dims=(0,))
        with pytest.raises(ValueError):
            MoELayer(3, 2, seed=0)(np.ones((0, 3)))
        layer = make_moe(seed=0)
        with pytest.raises(RuntimeError):
            layer.backward(np.ones((2, 2)))
        with pytest.raises(ValueError):
            layer(np.ones((2, 4)))
        with pytest.raises(ValueError):
            layer(np.ones(4))
        # A 1-D input is treated as a single token (like other layers).
        assert layer(np.ones(3), training=False).shape == (2,)
        with pytest.raises(ValueError):
            layer.backward(np.ones((2, 2)))
        with pytest.raises(ValueError):
            layer.backward(np.ones((3,)))
        assert layer.backward(np.ones(2)).shape == (3,)
        layer(np.ones((2, 3)))
        with pytest.raises(ValueError):
            layer.backward(np.ones((3, 2)))
        with pytest.raises(ValueError):
            layer.backward(np.ones((2, 3)))

    def test_seed_accepts_seed_sequence_and_is_deterministic(self):
        x = np.random.default_rng(0).normal(size=(4, 3))
        a = MoELayer(3, 2, num_experts=2, hidden_dims=(4,), activation="tanh", seed=5)
        b = MoELayer(3, 2, num_experts=2, hidden_dims=(4,), activation="tanh", seed=5)
        c = MoELayer(3, 2, num_experts=2, hidden_dims=(4,), activation="tanh", seed=6)
        assert max_array_diff(a.state_dict(), b.state_dict()) == 0.0
        assert max_array_diff(a.state_dict(), c.state_dict()) > 0.0
        assert np.allclose(a(x, training=False), b(x, training=False))
        assert not np.allclose(a(x, training=False), c(x, training=False))
        s1 = np.random.SeedSequence(123)
        s2 = np.random.SeedSequence(123)
        d = MoELayer(3, 2, num_experts=2, hidden_dims=(4,), activation="tanh", seed=s1)
        e = MoELayer(3, 2, num_experts=2, hidden_dims=(4,), activation="tanh", seed=s2)
        assert max_array_diff(d.state_dict(), e.state_dict()) == 0.0

    def test_dropout_training_vs_eval(self):
        layer = make_moe(dropout=0.5, seed=1)
        x = np.random.default_rng(0).normal(size=(16, 3))
        layer.eval()
        e1 = layer(x, training=False)
        e2 = layer(x, training=False)
        assert np.array_equal(e1, e2)
        layer.train()
        layer.seed(0)
        t1 = layer(x, training=True)
        layer.seed(0)
        t2 = layer(x, training=True)
        assert np.array_equal(t1, t2)
        assert not np.allclose(t1, e1)

    def test_single_expert_equals_mlp_without_aux_change(self):
        # With one expert and top_k=1 the MoE output is gate (<=1) * expert(x).
        layer = MoELayer(3, 2, num_experts=1, hidden_dims=(4,), activation="tanh", seed=0)
        x = np.random.default_rng(0).normal(size=(4, 3))
        out = layer(x, training=False)
        probs = layer.router(x, training=False)
        assert np.allclose(probs, 1.0)
        manual = layer.experts[0](x, training=False)
        assert np.allclose(out, manual, atol=1e-12)
        # All tokens routed to the single expert -> aux = 1.0 * weight
        assert layer.auxiliary_loss() == pytest.approx(layer.aux_loss_weight * 1.0)


# ------------------------------------------------------- ExpertParallelExecutor
class TestExpertParallel:
    def _reference_and_layer(self, executor):
        layer = MoELayer(
            input_dim=4,
            output_dim=3,
            num_experts=3,
            hidden_dims=(4,),
            top_k=2,
            activation="tanh",
            dropout=0.0,
            aux_loss_weight=0.05,
            seed=21,
            expert_parallel=executor,
        )
        reference = MoELayer(
            input_dim=4,
            output_dim=3,
            num_experts=3,
            hidden_dims=(4,),
            top_k=2,
            activation="tanh",
            dropout=0.0,
            aux_loss_weight=0.05,
            seed=21,
        )
        return layer, reference

    @pytest.mark.parametrize("backend", ["sequential", "thread", "process"])
    def test_expert_parallel_matches_reference(self, backend):
        executor = ExpertParallelExecutor(num_workers=2, backend=backend)
        try:
            layer, reference = self._reference_and_layer(executor)
            rng = np.random.default_rng(2)
            x = rng.normal(size=(9, 4))
            grad = rng.normal(size=(9, 3))

            out = layer(x, training=False)
            ref_out = reference(x, training=False)
            assert np.allclose(out, ref_out, atol=1e-12)
            assert layer.auxiliary_loss() == pytest.approx(reference.auxiliary_loss())

            layer.zero_grad()
            reference.zero_grad()
            dx = layer.backward(grad)
            ref_dx = reference.backward(grad)
            assert np.allclose(dx, ref_dx, atol=1e-12)
            assert max_array_diff(layer.state_dict(), reference.state_dict()) == 0.0
            for (n1, p1), (n2, p2) in zip(layer.named_parameters(), reference.named_parameters()):
                assert n1 == n2
                assert np.allclose(p1.grad, p2.grad, atol=1e-12), n1
            # Gate gradient from the auxiliary loss is included.
            assert reference.router.W.grad is not None

            # Finite-difference gradient check through the executor.
            layer.zero_grad()
            report = grad_check_layer(layer, x, eps=1e-6, rtol=1e-4, atol=1e-6)
            assert report["passed"], format_grad_check(report)
            assert report["max_abs_error"] < 1e-5
        finally:
            executor.close()

    def test_expert_parallel_sparse_moe_architecture_fit(self):
        from numpyforge.architectures import SparseMoE

        for backend in ("sequential", "thread"):
            executor = ExpertParallelExecutor(num_workers=2, backend=backend)
            try:
                model = SparseMoE(
                    4,
                    2,
                    num_experts=3,
                    hidden_dims=(5,),
                    top_k=1,
                    activation="tanh",
                    lr=0.02,
                    seed=3,
                    expert_parallel=executor,
                )
                rng = np.random.default_rng(0)
                x = rng.normal(size=(16, 4))
                y = x @ rng.normal(size=(4, 2))
                before = model.evaluate(x, y)
                hist = model.fit(x, y, epochs=8, batch_size=8, verbose=0, seed=0)
                assert hist.history["loss"][-1] < before
                assert model.evaluate(x, y) < before
            finally:
                executor.close()

    def test_process_backward_called_twice_raises_and_close(self):
        executor = ExpertParallelExecutor(num_workers=2, backend="process")
        layer, _ = self._reference_and_layer(executor)
        x = np.random.default_rng(3).normal(size=(6, 4))
        layer(x, training=False)
        dx = layer.backward(np.ones((6, 3)))
        assert dx.shape == (6, 4)
        # A fresh forward allows another backward.
        layer(x, training=False)
        layer.zero_grad()
        assert layer.backward(np.ones((6, 3))).shape == (6, 4)
        executor.close()
        executor.close()  # idempotent
        with pytest.raises(RuntimeError, match="closed"):
            executor.forward(x, np.zeros((6, 1), dtype=int), np.ones((6, 1)), list(layer.experts))

        # Calling backward twice on the same cache is rejected in process mode
        # (the shipped worker state is released after the first backward).
        executor2 = ExpertParallelExecutor(num_workers=1, backend="process")
        try:
            layer2, _ = self._reference_and_layer(executor2)
            idx = np.zeros((6, 1), dtype=int)
            gates = np.ones((6, 1))
            out, cache = executor2.forward(x, idx, gates, list(layer2.experts))
            executor2.backward(np.ones((6, 3)), cache, list(layer2.experts))
            with pytest.raises(RuntimeError, match="already performed"):
                executor2.backward(np.ones((6, 3)), cache, list(layer2.experts))
        finally:
            executor2.close()

    def test_expert_parallel_validation(self):
        with pytest.raises(ValueError):
            ExpertParallelExecutor(backend="unknown")
        with pytest.raises(TypeError):
            ExpertParallelExecutor(backend=5)
        with pytest.raises(ValueError):
            ExpertParallelExecutor(num_workers=0)
        executor = ExpertParallelExecutor(backend="sequential")
        try:
            experts = [Expert(3, 2, hidden_dims=(3,), activation="tanh", seed=i) for i in range(2)]
            x = np.ones((4, 3))
            idx = np.zeros((4, 1), dtype=int)
            gates = np.ones((4, 1))
            with pytest.raises(ValueError):
                executor.forward(np.ones(3), idx, gates, experts)
            with pytest.raises(ValueError):
                executor.forward(x, idx.astype(float), gates, experts)
            with pytest.raises(ValueError):
                executor.forward(x, idx, np.ones((4, 2)), experts)
            with pytest.raises(ValueError):
                executor.forward(x, np.zeros((3, 1), dtype=int), gates, experts)
            with pytest.raises(RuntimeError):
                executor.forward(
                    np.zeros((0, 3)), np.zeros((0, 1), dtype=int), np.zeros((0, 1)), experts
                )
            out, cache = executor.forward(x, idx, gates, experts)
            with pytest.raises(ValueError):
                executor.backward(np.ones((4, 2)), {"mode": "dense"}, experts)
            with pytest.raises(ValueError):
                executor.backward(np.ones((3, 2)), cache, experts)
        finally:
            executor.close()

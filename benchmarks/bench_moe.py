"""Benchmark sparse vs dense mixture-of-experts execution and convergence.

Three experiments are reported:

1. ``dispatch`` — one :class:`~numpyforge.moe.MoELayer` with 8 MLP experts:
   sparse top-1, sparse top-2, dense top-1, dense top-2 and soft (all experts)
   routing.  Sparse and dense dispatch with the same routing must produce
   identical outputs; dense dispatch executes every expert for every token.
2. ``expert_parallel`` — the same sparse top-2 layer executed through
   :class:`~numpyforge.parallel.ExpertParallelExecutor` with sequential,
   thread and process backends, including parity checks against the plain
   single-process layer.
3. ``convergence`` — training small SparseMoE (top-1, top-2) and DenseMoE
   models with identical seeds/data on a synthetic 4-class classification
   task, reporting test accuracy, load balance and auxiliary loss.

Parameter counts and memory are reported from the actual modules; FLOP counts
are *not* reported because NumPy/OpenBLAS does not expose an exact count and
MoE load balancing adds data-dependent work.
"""

from __future__ import annotations

import time

import numpy as np

from common import classification_data, print_table, save_results

from numpyforge import MLP
from numpyforge.architectures import DenseMoE, SparseMoE
from numpyforge.moe import MoELayer
from numpyforge.parallel import ExpertParallelExecutor
from numpyforge.profiling import parameter_memory, time_function

TOKENS = 256
IN_DIM = 64
OUT_DIM = 64
NUM_EXPERTS = 8
HIDDEN = (128, 128)


def _make_layer(top_k=1, dispatch="sparse", strategy="topk", seed=0, expert_parallel=None):
    return MoELayer(
        input_dim=IN_DIM,
        output_dim=OUT_DIM,
        num_experts=NUM_EXPERTS,
        hidden_dims=HIDDEN,
        top_k=top_k,
        strategy=strategy,
        dispatch=dispatch,
        aux_loss_weight=0.01,
        activation="relu",
        dropout=0.0,
        init="he",
        seed=seed,
        expert_parallel=expert_parallel,
    )


def _forward_backward_timing(layer, x, grad, repeats=5, warmup=2):
    def step():
        layer.zero_grad()
        out = layer.forward(x, training=False)
        layer.backward(grad)
        return out

    # Clear stale routing statistics before the timing run.
    layer.reset_routing_stats()
    return time_function(step, repeats=repeats, warmup=warmup, name="forward_backward", samples=x.shape[0])


def run_dispatch_benchmark(repeats: int = 5) -> dict:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(TOKENS, IN_DIM))
    grad = rng.normal(size=(TOKENS, OUT_DIM))

    configs = [
        ("sparse_top1", 1, "sparse", "topk"),
        ("sparse_top2", 2, "sparse", "topk"),
        ("dense_top1", 1, "dense", "topk"),
        ("dense_top2", 2, "dense", "topk"),
        ("soft_dense", NUM_EXPERTS, "dense", "soft"),
    ]
    rows = []
    outputs = {}
    for label, top_k, dispatch, strategy in configs:
        layer = _make_layer(top_k=top_k, dispatch=dispatch, strategy=strategy, seed=0)
        params = int(layer.count_params(trainable_only=False))
        memory = parameter_memory(layer)["total_bytes"]
        layer.eval()
        out = layer(x, training=False)
        outputs[label] = out.copy()
        stats = layer.routing_stats()
        fwd = time_function(
            lambda: layer.forward(x, training=False), repeats=repeats, warmup=2, name="forward", samples=TOKENS
        )
        fb = _forward_backward_timing(layer, x, grad, repeats=repeats, warmup=2)
        rows.append(
            {
                "config": label,
                "top_k": top_k,
                "dispatch": dispatch,
                "strategy": strategy,
                "params": params,
                "param_memory_bytes": memory,
                "forward_ms": fwd.mean_ms,
                "forward_samples_per_s": fwd.samples_per_second,
                "forward_backward_ms": fb.mean_ms,
                "train_samples_per_s": fb.samples_per_second,
                "expert_counts": [int(c) for c in stats["expert_counts"]],
                "static_assignment_share": max(stats["expert_counts"]) / sum(stats["expert_counts"]),
                "router_aux_loss": float(layer.auxiliary_loss()),
                "output_l2": float(np.linalg.norm(out)),
            }
        )
    for key in ("sparse_top1", "sparse_top2"):
        dense_key = key.replace("sparse", "dense")
        rows_by_config = {r["config"]: r for r in rows}
        rows_by_config[key]["max_abs_diff_vs_dense"] = float(np.max(np.abs(outputs[key] - outputs[dense_key])))
    sparse1 = next(r for r in rows if r["config"] == "sparse_top1")
    sparse2 = next(r for r in rows if r["config"] == "sparse_top2")
    dense1 = next(r for r in rows if r["config"] == "dense_top1")
    dense2 = next(r for r in rows if r["config"] == "dense_top2")
    soft = next(r for r in rows if r["config"] == "soft_dense")

    print_table(
        f"MoE dispatch: {NUM_EXPERTS} experts, {IN_DIM}->128->128->{OUT_DIM}, {TOKENS} tokens, top-k routing (forward eval, forward+backward with aux loss)",
        rows,
        [
            ("config", "config", "s"),
            ("params", "params", "d"),
            ("forward_ms", "fwd_ms", ".2f"),
            ("forward_backward_ms", "fwd+bwd_ms", ".2f"),
            ("train_samples_per_s", "fwd+bwd tok/s", ".0f"),
            ("router_aux_loss", "aux_loss", ".4f"),
            ("output_l2", "|out|_2", ".2f"),
        ],
    )
    print(
        f"Speedups (mean wall time, forward+backward): sparse_top1 vs dense_top1 "
        f"{dense1['forward_backward_ms'] / sparse1['forward_backward_ms']:.2f}x, "
        f"sparse_top2 vs dense_top2 {dense2['forward_backward_ms'] / sparse2['forward_backward_ms']:.2f}x, "
        f"sparse_top1 vs soft_dense {soft['forward_backward_ms'] / sparse1['forward_backward_ms']:.2f}x"
    )
    print(
        "Router statistics after last forward: "
        + ", ".join(
            f"{r['config']}: counts={r['expert_counts']} max_share={r['static_assignment_share']:.2f}"
            for r in rows
        )
    )
    print(
        f"Sparse/dense output parity: top1 max|diff|={sparse1['max_abs_diff_vs_dense']:.2e}, "
        f"top2 max|diff|={sparse2['max_abs_diff_vs_dense']:.2e}"
    )
    return {
        "settings": {
            "tokens": TOKENS,
            "input_dim": IN_DIM,
            "output_dim": OUT_DIM,
            "num_experts": NUM_EXPERTS,
            "hidden_dims": list(HIDDEN),
            "repeats": repeats,
        },
        "runs": rows,
        "speedup_sparse_top1_vs_dense_top1": dense1["forward_backward_ms"] / sparse1["forward_backward_ms"],
        "speedup_sparse_top2_vs_dense_top2": dense2["forward_backward_ms"] / sparse2["forward_backward_ms"],
        "speedup_sparse_top1_vs_soft_dense": soft["forward_backward_ms"] / sparse1["forward_backward_ms"],
    }


def run_expert_parallel_benchmark(top_k: int = 2, repeats: int = 3, workers: int = 4) -> dict:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(TOKENS, IN_DIM))
    grad = rng.normal(size=(TOKENS, OUT_DIM))

    reference = _make_layer(top_k=top_k, dispatch="sparse", strategy="topk", seed=0)
    ref_out = reference(x, training=False).copy()
    reference.zero_grad()
    reference.backward(grad)
    ref_grads = {n: p.grad.copy() for n, p in reference.named_parameters()}

    configs = [("plain (no executor)", None)] + [
        (f"executor:{backend}", backend) for backend in ("sequential", "thread", "process")
    ]
    rows = []
    for label, backend in configs:
        executor = None
        if backend is not None:
            executor = ExpertParallelExecutor(num_workers=workers, backend=backend)
        layer = _make_layer(
            top_k=top_k, dispatch="sparse", strategy="topk", seed=0, expert_parallel=executor
        )
        try:
            setup_start = time.perf_counter()
            if backend == "process":
                layer(x[:32], training=False)
                layer.backward(grad[:32])
                layer.zero_grad()
            setup_s = time.perf_counter() - setup_start
            layer.zero_grad()
            layer.reset_routing_stats()
            out = layer(x, training=False)
            layer.backward(grad)
            out_diff = float(np.max(np.abs(out - ref_out)))
            grad_diff = max(
                float(np.max(np.abs(p.grad - ref_grads[n]))) for n, p in layer.named_parameters()
            )
            fb = _forward_backward_timing(layer, x, grad, repeats=repeats, warmup=2)
        finally:
            layer.zero_grad()
            if executor is not None:
                executor.close()
        rows.append(
            {
                "config": label,
                "backend": backend or "plain",
                "workers": workers if backend else 1,
                "setup_s": setup_s,
                "forward_backward_ms": fb.mean_ms,
                "tokens_per_s": fb.samples_per_second,
                "max_abs_diff_vs_plain": out_diff,
                "max_grad_diff_vs_plain": grad_diff,
            }
        )
    print_table(
        f"Expert-parallel MoE (top_k={top_k}, {NUM_EXPERTS} experts, {TOKENS} tokens, {HIDDEN} hidden, {repeats} timed repeats)",
        rows,
        [
            ("config", "config", "s"),
            ("setup_s", "setup_s", ".3f"),
            ("forward_backward_ms", "fwd+bwd_ms", ".2f"),
            ("tokens_per_s", "tokens/s", ".0f"),
            ("max_abs_diff_vs_plain", "max|dOut|", ".2e"),
            ("max_grad_diff_vs_plain", "max|dGrad|", ".2e"),
        ],
    )
    return {
        "settings": {
            "top_k": top_k,
            "num_experts": NUM_EXPERTS,
            "tokens": TOKENS,
            "workers": workers,
            "repeats": repeats,
        },
        "runs": rows,
    }


def _make_architecture(kind: str, seed: int = 0, aux_loss_weight: float = 0.01):
    common = dict(
        input_dim=8,
        output_dim=4,
        num_experts=3,
        hidden_dims=(32,),
        model_dim=24,
        aux_loss_weight=aux_loss_weight,
        activation="relu",
        dropout=0.0,
        loss="cross_entropy",
        optimizer="adam",
        lr=0.01,
        metrics=["accuracy"],
        seed=seed,
    )
    if kind == "sparse_top1":
        return SparseMoE(top_k=1, **common)
    if kind == "sparse_top2":
        return SparseMoE(top_k=2, **common)
    if kind == "dense_soft":
        return DenseMoE(**common)
    raise ValueError(kind)


def run_convergence_benchmark(epochs: int = 20, batch_size: int = 32) -> dict:
    data = classification_data(n_train=768, n_test=256, n_features=8, n_classes=4, seed=2024)
    X_train, y_train = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]
    rows = []
    for kind in ("sparse_top1", "sparse_top2", "dense_soft"):
        model = _make_architecture(kind, seed=0)
        start = time.perf_counter()
        history = model.fit(
            X_train, y_train, epochs=epochs, batch_size=batch_size, shuffle=True, seed=0, verbose=0
        )
        train_s = time.perf_counter() - start
        test_metrics = model.evaluate(X_test, y_test, batch_size=128, return_metrics=True)
        # Routing stats from the test-set evaluation pass.
        stats = model.routing_stats()
        rows.append(
            {
                "model": kind,
                "params": int(model.count_params(trainable_only=False)),
                "train_s": train_s,
                "ms_per_epoch": 1000.0 * train_s / epochs,
                "final_train_loss": float(history.history["loss"][-1]),
                "test_loss": float(test_metrics["loss"]),
                "test_accuracy": float(test_metrics["accuracy"]),
                "expert_counts": [int(c) for c in stats["expert_counts"]],
                "imbalance": float(stats["imbalance"]),
                "routing_aux_loss": float(model.total_auxiliary_loss()),
            }
        )
    print_table(
        f"MoE convergence: 8->24->4 on synthetic 4-class clusters (768 train / 256 test, {epochs} epochs, batch {batch_size}, identical seed/data)",
        rows,
        [
            ("model", "model", "s"),
            ("params", "params", "d"),
            ("train_s", "train_s", ".3f"),
            ("final_train_loss", "train_loss", ".4f"),
            ("test_loss", "test_loss", ".4f"),
            ("test_accuracy", "test_acc", ".4f"),
            ("imbalance", "imbalance", ".4f"),
            ("routing_aux_loss", "aux_loss", ".4f"),
        ],
    )
    print("Test-set expert assignment counts: " + ", ".join(f"{r['model']}={r['expert_counts']}" for r in rows))
    return {
        "settings": {
            "epochs": epochs,
            "batch_size": batch_size,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "input_dim": 8,
            "num_classes": 4,
            "num_experts": 3,
            "hidden_dims": [32],
            "model_dim": 24,
        },
        "runs": rows,
    }


def main() -> dict:
    print("Running MoE benchmarks ...")
    payload = {
        "dispatch": run_dispatch_benchmark(),
        "expert_parallel": run_expert_parallel_benchmark(),
        "convergence": run_convergence_benchmark(),
    }
    path = save_results("bench_moe", payload)
    print(f"\nSaved {path}")
    return payload


if __name__ == "__main__":
    main()

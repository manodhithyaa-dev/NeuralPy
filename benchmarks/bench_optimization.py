"""Reproducible benchmark harness for the NeuralPy optimization work.

Run with the repository virtualenv Python::

    .venv/bin/python benchmarks/bench_optimization.py --label baseline
    .venv/bin/python benchmarks/bench_optimization.py --label optimized

The main workload uses the representative dimensions requested for the
handwriting classifier (3072 -> (1024, 512, 256, 128) -> 117797) with short,
controlled runs.  Memory cases are executed in isolated subprocesses so their
peak measurements include fresh parameter, gradient, activation and optimizer
state allocations without being polluted by other sections.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
import tracemalloc

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from common import environment_info, save_results  # noqa: E402

import neuralpy as nf  # noqa: E402
from neuralpy import MLP  # noqa: E402
from neuralpy.moe import MoELayer, group_assignments, sparse_dispatch_backward, sparse_dispatch_forward  # noqa: E402
from neuralpy.parallel import DataParallelRunner, InferenceParallel  # noqa: E402
from neuralpy.profiling import time_function  # noqa: E402

WORKLOAD_INPUT = 3072
WORKLOAD_HIDDEN = (1024, 512, 256, 128)
WORKLOAD_OUTPUT = 117797
BATCH_SIZES = (16, 32, 64, 128)


def _workload_data(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, WORKLOAD_INPUT))
    y = rng.integers(0, WORKLOAD_OUTPUT, size=n, dtype=np.int64)
    return X, y


def _make_workload_model(lr: float = 1e-4):
    return MLP(
        input_dim=WORKLOAD_INPUT,
        output_dim=WORKLOAD_OUTPUT,
        hidden_dims=WORKLOAD_HIDDEN,
        activation="relu",
        loss="cross_entropy",
        optimizer="adam",
        lr=lr,
        seed=0,
    )


def _memory_worker(batch_size: int) -> dict:
    """Measure first-step and steady-step peak allocations in a fresh process."""
    X, y = _workload_data(batch_size, seed=1)
    model = _make_workload_model()
    gc.collect()
    base_before, _ = tracemalloc.get_traced_memory()
    tracemalloc.start()
    before, _ = tracemalloc.get_traced_memory()
    t0 = time.perf_counter()
    loss1 = model.train_step(X, y)
    first_s = time.perf_counter() - t0
    current, peak = tracemalloc.get_traced_memory()
    first_peak = peak - before
    first_current = current - before
    # Steady state: optimizer state now exists; measure a second step.
    before2, _ = tracemalloc.get_traced_memory()
    t0 = time.perf_counter()
    loss2 = model.train_step(X, y)
    second_s = time.perf_counter() - t0
    current2, peak2 = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "batch_size": batch_size,
        "first_step_s": first_s,
        "first_step_peak_mb": first_peak / (1024.0**2),
        "first_step_retained_mb": first_current / (1024.0**2),
        "steady_step_s": second_s,
        "steady_step_peak_mb": (peak2 - before2) / (1024.0**2),
        "steady_step_retained_mb": (current2 - before2) / (1024.0**2),
        "loss_first": float(loss1),
        "loss_second": float(loss2),
    }


def run_memory_benchmark() -> list[dict]:
    rows = []
    env = dict(os.environ)
    env.setdefault("PYTHONPATH", ROOT)
    for batch_size in BATCH_SIZES:
        output = subprocess.check_output(
            [sys.executable, os.path.abspath(__file__), "--memory-worker", str(batch_size)],
            text=True,
            env=env,
        )
        rows.append(json.loads(output))
    print("\nWorkload memory (fresh process, tracemalloc)")
    print("-" * 84)
    print(f"{'batch':>5}  {'first_peak_MB':>13}  {'retained_MB':>11}  {'steady_peak_MB':>14}  {'first_step_ms':>13}")
    for row in rows:
        print(
            f"{row['batch_size']:>5}  {row['first_step_peak_mb']:>13.1f}  "
            f"{row['first_step_retained_mb']:>11.1f}  {row['steady_step_peak_mb']:>14.1f}  "
            f"{row['first_step_s'] * 1000.0:>13.1f}"
        )
    return rows


def run_workload_benchmark(repeats: int = 5) -> dict:
    model = _make_workload_model()
    # Materialize optimizer state once before per-batch timing.
    X0, y0 = _workload_data(16, seed=0)
    model.train_step(X0, y0)
    rows = []
    print("\nRequested workload: 3072 -> (1024, 512, 256, 128) -> 117797, Adam")
    print("-" * 100)
    print(
        f"{'batch':>5}  {'fwd_ms':>10}  {'loss_ms':>10}  {'fwd+bwd_ms':>11}  "
        f"{'opt_ms':>10}  {'step_ms':>10}  {'samples/s':>10}"
    )
    for batch_size in BATCH_SIZES:
        X, y = _workload_data(batch_size, seed=batch_size)
        # Warm up all code paths for this shape.
        model.zero_grad()
        out = model.forward(X, training=True)
        model.compute_loss(out, y)
        model.backward(model.compute_loss(out, y)[1])
        model.optimizer.step(model)

        fwd = time_function(
            lambda: model.forward(X, training=True),
            repeats=repeats,
            warmup=1,
            name="forward",
            samples=batch_size,
        )
        out = model.forward(X, training=True)
        loss_res = time_function(
            lambda: model.compute_loss(out, y),
            repeats=repeats,
            warmup=1,
            name="loss",
            samples=batch_size,
        )
        fb = time_function(
            lambda: model.loss_and_gradients(X, y, training=True),
            repeats=repeats,
            warmup=1,
            name="forward_backward",
            samples=batch_size,
        )
        model.loss_and_gradients(X, y, training=True)
        opt = time_function(
            lambda: model.optimizer.step(model),
            repeats=repeats,
            warmup=1,
            name="optimizer_step",
            samples=batch_size,
        )
        step = time_function(
            lambda: model.train_step(X, y),
            repeats=repeats,
            warmup=1,
            name="training_step",
            samples=batch_size,
        )
        rows.append(
            {
                "batch_size": batch_size,
                "forward_ms": fwd.mean_ms,
                "loss_ms": loss_res.mean_ms,
                "forward_backward_ms": fb.mean_ms,
                "optimizer_step_ms": opt.mean_ms,
                "training_step_ms": step.mean_ms,
                "samples_per_s": step.samples_per_second,
            }
        )
        print(
            f"{batch_size:>5}  {fwd.mean_ms:>10.1f}  {loss_res.mean_ms:>10.1f}  "
            f"{fb.mean_ms:>11.1f}  {opt.mean_ms:>10.1f}  {step.mean_ms:>10.1f}  "
            f"{step.samples_per_second:>10.0f}"
        )
    return {
        "settings": {
            "input_dim": WORKLOAD_INPUT,
            "hidden_dims": list(WORKLOAD_HIDDEN),
            "output_dim": WORKLOAD_OUTPUT,
            "batch_sizes": list(BATCH_SIZES),
            "repeats": repeats,
            "params": int(model.count_params()),
        },
        "runs": rows,
    }


def run_dense_benchmark(batch_size: int = 64, repeats: int = 5) -> dict:
    shapes = [
        (WORKLOAD_INPUT, 1024),
        (1024, 512),
        (512, 256),
        (256, 128),
        (128, WORKLOAD_OUTPUT),
    ]
    rng = np.random.default_rng(3)
    rows = []
    for n_in, n_out in shapes:
        layer = nf.Dense(n_in, n_out, seed=0)
        X = rng.normal(size=(batch_size, n_in))
        grad = rng.normal(size=(batch_size, n_out))

        def fwd_bwd():
            layer.zero_grad()
            layer.forward(X, training=True)
            return layer.backward(grad)

        fwd = time_function(lambda: layer.forward(X, training=True), repeats=repeats, warmup=1, samples=batch_size)
        fb = time_function(fwd_bwd, repeats=repeats, warmup=1, samples=batch_size)
        rows.append(
            {
                "n_in": n_in,
                "n_out": n_out,
                "forward_ms": fwd.mean_ms,
                "forward_backward_ms": fb.mean_ms,
            }
        )
    print(f"\nDense layer microbenchmarks (batch {batch_size})")
    print("-" * 72)
    print(f"{'shape':>20}  {'forward_ms':>12}  {'fwd+bwd_ms':>12}")
    for row in rows:
        print(
            f"{str((row['n_in'], row['n_out'])):>20}  {row['forward_ms']:>12.3f}  "
            f"{row['forward_backward_ms']:>12.3f}"
        )
    return {"settings": {"batch_size": batch_size, "repeats": repeats}, "runs": rows}


def run_optimizer_benchmark(repeats: int = 5) -> dict:
    rng = np.random.default_rng(4)
    shape = (1024, 1024)
    grads = [rng.normal(size=shape) for _ in range(repeats)]
    configs = [
        ("sgd", nf.SGD(lr=0.01)),
        ("sgd_momentum", nf.SGD(lr=0.01, momentum=0.9)),
        ("sgd_nesterov", nf.SGD(lr=0.01, momentum=0.9, nesterov=True)),
        ("rmsprop", nf.RMSProp(lr=0.01)),
        ("rmsprop_centered_momentum", nf.RMSProp(lr=0.01, centered=True, momentum=0.9)),
        ("adam", nf.Adam(lr=1e-3)),
        ("adam_amsgrad", nf.Adam(lr=1e-3, amsgrad=True)),
        ("adamw", nf.AdamW(lr=1e-3)),
    ]
    rows = []
    print("\nOptimizer microbenchmarks (1024x1024 parameter, steady-state state arrays)")
    print("-" * 78)
    print(f"{'optimizer':<28}  {'step_ms':>10}  {'peak_MB':>10}")
    for name, opt in configs:
        p = nf.Parameter(np.zeros(shape), name="p")
        p.grad[:] = grads[0]
        opt.step(p)  # allocate state arrays outside timing
        timings = np.empty(repeats)
        peaks = []
        for i in range(repeats):
            p.grad[:] = grads[i]
            gc.collect()
            if i == 0:
                tracemalloc.start()
                before, _ = tracemalloc.get_traced_memory()
            t0 = time.perf_counter()
            opt.step(p)
            timings[i] = (time.perf_counter() - t0) * 1000.0
            if i == 0:
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                peaks.append(peak - before)
        peak_mb = max(peaks) / (1024.0**2)
        rows.append({"optimizer": name, "step_ms": float(np.median(timings)), "peak_mb": peak_mb})
        print(f"{name:<28}  {float(np.median(timings)):>10.2f}  {peak_mb:>10.1f}")
    return {"settings": {"shape": list(shape), "repeats": repeats}, "runs": rows}


def _make_training_model(seed: int = 0):
    return MLP(
        input_dim=32,
        output_dim=4,
        hidden_dims=(256, 128),
        activation="relu",
        loss="cross_entropy",
        optimizer="adam",
        lr=1e-3,
        metrics=["accuracy"],
        seed=seed,
    )


def run_training_benchmark(
    n_train: int = 2048,
    n_val: int = 512,
    epochs: int = 3,
    batch_size: int = 64,
    seed: int = 7,
) -> dict:
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=1.5, size=(4, 32))
    labels = rng.integers(0, 4, size=n_train + n_val)
    X = centers[labels] + rng.normal(scale=0.8, size=(n_train + n_val, 32))
    y = labels.astype(np.int64)
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:], y[n_train:]
    model = _make_training_model(seed=seed)
    start = time.perf_counter()
    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        val=(X_val, y_val),
        shuffle=True,
        verbose=0,
        seed=seed,
        log_every=0,
    )
    total_s = time.perf_counter() - start
    eval_metrics = model.evaluate(X_val, y_val, batch_size=256, return_metrics=True)
    # Deterministic repeated fit check (same seeds must match bit-for-bit).
    model_a = _make_training_model(seed=11)
    model_b = _make_training_model(seed=11)
    ha = model_a.fit(X_train, y_train, epochs=2, batch_size=batch_size, shuffle=True, verbose=0, seed=3)
    hb = model_b.fit(X_train, y_train, epochs=2, batch_size=batch_size, shuffle=True, verbose=0, seed=3)
    deterministic = np.array_equal(model_a.layers[0].W.data, model_b.layers[0].W.data)
    row = {
        "train_samples": n_train,
        "val_samples": n_val,
        "epochs": epochs,
        "batch_size": batch_size,
        "total_s": total_s,
        "samples_per_s": n_train * epochs / total_s,
        "first_loss": float(list(history)[0]),
        "final_loss": float(list(history)[-1]),
        "val_loss": float(eval_metrics["loss"]),
        "val_accuracy": float(eval_metrics["accuracy"]),
        "history_length": len(history),
        "deterministic_seeded_fit": bool(deterministic),
        "repeat_history_equal": bool(ha == hb),
    }
    print("\nTraining benchmark (32 -> 256 -> 128 -> 4 cross-entropy, validation)")
    print("-" * 78)
    for key, value in row.items():
        print(f"{key}: {value}")
    return {"settings": {"n_train": n_train, "n_val": n_val, "epochs": epochs, "batch_size": batch_size}, "run": row}


def run_moe_benchmark(tokens: int = 1024, repeats: int = 8) -> dict:
    rng = np.random.default_rng(5)
    layer = MoELayer(
        input_dim=64,
        output_dim=64,
        num_experts=8,
        hidden_dims=(128,),
        top_k=2,
        strategy="topk",
        dispatch="sparse",
        aux_loss_weight=0.01,
        seed=0,
    )
    X = rng.normal(size=(tokens, 64))
    grad = rng.normal(size=(tokens, 64))

    def fb():
        layer.zero_grad()
        layer.forward(X, training=False)
        return layer.backward(grad)

    layer.eval()
    fb()
    result = time_function(fb, repeats=repeats, warmup=2, samples=tokens, name="moe_fb")
    # Grouping microbenchmark (skip inactive experts is the common bottleneck).
    idx = rng.integers(0, 64, size=(4096, 2), dtype=np.int64)
    t0 = time.perf_counter()
    for _ in range(repeats):
        groups = group_assignments(idx, 64)
    group_ms = (time.perf_counter() - t0) * 1000.0 / repeats
    row = {
        "tokens": tokens,
        "experts": 8,
        "top_k": 2,
        "forward_backward_ms": result.mean_ms,
        "samples_per_s": result.samples_per_second,
        "group_assignments_4096x2_64experts_ms": group_ms,
        "num_groups": len(groups),
    }
    print("\nMoE sparse dispatch benchmark (8 experts, top-2, 1024 tokens)")
    print("-" * 78)
    for key, value in row.items():
        print(f"{key}: {value}")
    return {"settings": {"tokens": tokens, "repeats": repeats}, "run": row}


def run_parallel_benchmark() -> dict:
    rng = np.random.default_rng(6)
    X = rng.normal(size=(2048, 64))
    model = MLP(64, 10, hidden_dims=(256, 128), activation="relu", loss="cross_entropy", seed=1)
    plain = time_function(
        lambda: model.predict(X, batch_size=128),
        repeats=5,
        warmup=1,
        samples=X.shape[0],
        name="predict",
    )
    parallel_rows = []
    for workers in (2, 4):
        with InferenceParallel(model, num_workers=workers, backend="thread") as par:
            # warm up replicas/state sync
            par.predict(X[:128], batch_size=128)
            res = time_function(
                lambda: par.predict(X, batch_size=128),
                repeats=5,
                warmup=1,
                samples=X.shape[0],
                name=f"inference_thread_{workers}",
            )
        parallel_rows.append(
            {
                "workers": workers,
                "ms": res.mean_ms,
                "samples_per_s": res.samples_per_second,
            }
        )
    # Small data-parallel training run
    Xtr = rng.normal(size=(1024, 16))
    ytr = (rng.integers(0, 3, size=1024)).astype(np.int64)
    train_rows = []
    for workers in (2, 4):
        train_model = MLP(16, 3, hidden_dims=(64, 32), loss="cross_entropy", seed=2)
        with DataParallelRunner(train_model, num_workers=workers, backend="thread") as runner:
            runner.accumulate_gradients(Xtr[:64], ytr[:64], scale=0.0)
            t0 = time.perf_counter()
            runner.fit(Xtr, ytr, epochs=2, batch_size=64, shuffle=False, verbose=0)
            elapsed = time.perf_counter() - t0
        train_rows.append(
            {
                "workers": workers,
                "train_s": elapsed,
                "samples_per_s": Xtr.shape[0] * 2 / elapsed,
            }
        )
    row = {
        "single_predict_ms": plain.mean_ms,
        "single_predict_samples_per_s": plain.samples_per_second,
        "inference_thread": parallel_rows,
        "data_parallel_thread": train_rows,
    }
    print("\nParallel benchmark (NumPy/OpenBLAS, 16 CPU host)")
    print("-" * 78)
    print(f"single inference: {plain.mean_ms:.2f} ms ({plain.samples_per_second:.0f} samples/s)")
    for item in parallel_rows:
        print(f"thread inference workers={item['workers']}: {item['ms']:.2f} ms ({item['samples_per_s']:.0f} samples/s)")
    for item in train_rows:
        print(f"thread training workers={item['workers']}: {item['train_s']:.3f} s ({item['samples_per_s']:.0f} samples/s)")
    return {"run": row}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="current")
    parser.add_argument("--memory-worker", type=int, default=None)
    parser.add_argument("--skip-memory", action="store_true")
    parser.add_argument("--sections", default="workload,dense,optimizers,training,moe,parallel,memory")
    args = parser.parse_args(argv)
    if args.memory_worker is not None:
        print(json.dumps(_memory_worker(args.memory_worker)))
        return 0
    sections = [s.strip() for s in args.sections.split(",") if s.strip()]
    print("NeuralPy optimization benchmark")
    env = environment_info()
    print(f"Python {env['python']} | NumPy {env['numpy']} | CPUs: {env['cpu_count']}")
    payload = {"label": args.label, "environment": env}
    start = time.perf_counter()
    if "workload" in sections:
        payload["workload"] = run_workload_benchmark()
    if "dense" in sections:
        payload["dense"] = run_dense_benchmark()
    if "optimizers" in sections:
        payload["optimizers"] = run_optimizer_benchmark()
    if "training" in sections:
        payload["training"] = run_training_benchmark()
    if "moe" in sections:
        payload["moe"] = run_moe_benchmark()
    if "parallel" in sections:
        payload["parallel"] = run_parallel_benchmark()
    if "memory" in sections and not args.skip_memory:
        payload["memory"] = run_memory_benchmark()
    payload["elapsed_s"] = time.perf_counter() - start
    path = save_results(f"optimization_{args.label}", payload)
    print(f"\nBenchmark '{args.label}' complete in {payload['elapsed_s']:.1f}s -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

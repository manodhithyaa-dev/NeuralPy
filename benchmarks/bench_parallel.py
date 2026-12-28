"""Benchmark parallel training, parallel inference and backend overheads.

Compares sequential, thread and process backends of:

* :class:`~numpyforge.parallel.DataParallelRunner` during training of an MLP
  regression model (identical seed, data, batch order and epochs; shuffle is
  disabled so every configuration performs the exact same arithmetic and the
  final weights must match the sequential reference);
* :class:`~numpyforge.parallel.InferenceParallel` for batched prediction;
* the raw execution backends passing a trivial Python function (overhead
  measurement with no NumPy work inside the task).

This benchmark uses NumPy/OpenBLAS without pinning BLAS threads.  When BLAS is
already multi-threaded inside each worker, extra thread/process workers can
oversubscribe the CPU; the numbers below are specific to the machine recorded
in ``benchmarks/results/all_benchmarks.json`` when run through
``run_all.py`` (or ``benchmarks/results/bench_parallel.json`` when run
standalone).
"""

from __future__ import annotations

import os
import time

import numpy as np

from common import accuracy, classification_data, print_table, regression_data, save_results

from numpyforge import MLP
from numpyforge.parallel import (
    DataParallelRunner,
    InferenceParallel,
    make_backend,
)
from numpyforge.profiling import time_function


# --------------------------------------------------------------------- training
def make_training_model(seed: int = 0) -> MLP:
    return MLP(
        32,
        2,
        hidden_dims=(256, 128),
        activation="relu",
        loss="mse",
        optimizer="adam",
        lr=1e-3,
        seed=seed,
    )


def run_training_benchmark(
    epochs: int = 4,
    batch_size: int = 64,
    n_train: int = 4096,
    workers=(2, 4),
) -> dict:
    data = regression_data(n_train=n_train, n_test=512, n_features=32, n_outputs=2, seed=1234)
    X_train, y_train = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]

    configs = [("sequential", 1)] + [("thread", w) for w in workers] + [("process", w) for w in workers]
    rows = []
    reference_params = None
    reference_loss = None
    for backend, num_workers in configs:
        model = make_training_model(seed=0)
        runner = DataParallelRunner(model, num_workers=num_workers, backend=backend)
        setup_start = time.perf_counter()
        # Trigger lazy process-pool startup so it is measured separately from training.
        if backend == "process":
            runner.accumulate_gradients(X_train[:64], y_train[:64], scale=0.0)
            model.zero_grad()
        setup_s = time.perf_counter() - setup_start
        try:
            start = time.perf_counter()
            history = runner.fit(
                X_train,
                y_train,
                epochs=epochs,
                batch_size=batch_size,
                shuffle=False,
                verbose=0,
            )
            total_s = time.perf_counter() - start
            test_loss = model.evaluate(X_test, y_test, batch_size=256)
        finally:
            runner.close()
        params = {n: p.data.copy() for n, p in model.named_parameters()}
        if reference_params is None:
            reference_params = params
            reference_loss = test_loss
        max_diff = max(float(np.max(np.abs(reference_params[n] - params[n]))) for n in params)
        rows.append(
            {
                "backend": backend,
                "workers": num_workers,
                "epochs": epochs,
                "batch_size": batch_size,
                "train_samples": n_train,
                "setup_s": setup_s,
                "total_train_s": total_s,
                "mean_epoch_s": total_s / epochs,
                "train_samples_per_s": n_train * epochs / total_s,
                "final_train_loss": float(list(history)[-1]),
                "test_mse": float(test_loss),
                "max_weight_diff_vs_sequential": max_diff,
                "test_loss_matches_sequential": bool(abs(test_loss - reference_loss) <= 1e-9 * max(1.0, abs(reference_loss))),
            }
        )
    print_table(
        f"Data-parallel MLP training (32->256->128->2, {n_train} samples, batch {batch_size}, {epochs} epochs)",
        rows,
        [
            ("backend", "backend", "s"),
            ("workers", "workers", "d"),
            ("setup_s", "setup_s", ".3f"),
            ("mean_epoch_s", "epoch_s", ".3f"),
            ("train_samples_per_s", "samples/s", ".0f"),
            ("final_train_loss", "train_loss", ".5f"),
            ("test_mse", "test_mse", ".5f"),
            ("max_weight_diff_vs_sequential", "max|dW|", ".2e"),
        ],
    )
    return {"settings": {"epochs": epochs, "batch_size": batch_size, "train_samples": n_train}, "runs": rows}


# -------------------------------------------------------------------- inference
def run_inference_benchmark(
    n_samples: int = 2048,
    repeats: int = 3,
    workers=(2, 4),
) -> dict:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(n_samples, 64))
    model = MLP(64, 10, hidden_dims=(512, 256), activation="relu", loss="cross_entropy", seed=1)
    params = model.count_params()

    plain_rows = []
    for batch_size in (1, 16, 128, n_samples):
        result = time_function(
            lambda: model.predict(X, batch_size=batch_size),
            repeats=repeats,
            warmup=1,
            name="predict",
            samples=n_samples,
        )
        plain_rows.append(
            {
                "batch_size": batch_size,
                "mean_ms": result.mean_ms,
                "per_sample_ms": result.per_sample_ms,
                "samples_per_s": result.samples_per_second,
            }
        )
    print_table(
        f"Single-process inference latency (64->512->256->10, {n_samples} samples, {params:,} params, {repeats} timed repeats)",
        plain_rows,
        [
            ("batch_size", "batch", "d"),
            ("mean_ms", "total_ms", ".2f"),
            ("per_sample_ms", "per_sample_ms", ".4f"),
            ("samples_per_s", "samples/s", ".0f"),
        ],
    )

    batch_size = 128
    reference = model.predict(X, batch_size=batch_size)
    configs = [("sequential", 1)] + [("thread", w) for w in workers] + [("process", w) for w in workers]
    par_rows = []
    for backend, num_workers in configs:
        parallel = InferenceParallel(model, num_workers=num_workers, backend=backend)
        setup_start = time.perf_counter()
        if backend == "process":
            parallel.predict(X[:64], batch_size=32)  # start workers before timing
        setup_s = time.perf_counter() - setup_start
        try:
            result = time_function(
                lambda: parallel.predict(X, batch_size=batch_size),
                repeats=repeats,
                warmup=1,
                name="inference_parallel",
                samples=n_samples,
            )
            outputs = parallel.predict(X, batch_size=batch_size)
        finally:
            parallel.close()
        par_rows.append(
            {
                "backend": backend,
                "workers": num_workers,
                "setup_s": setup_s,
                "mean_ms": result.mean_ms,
                "samples_per_s": result.samples_per_second,
                "max_abs_diff": float(np.max(np.abs(outputs - reference))),
            }
        )
    print_table(
        f"Parallel inference (64->512->256->10, {n_samples} samples, batch {batch_size}, {repeats} timed repeats)",
        par_rows,
        [
            ("backend", "backend", "s"),
            ("workers", "workers", "d"),
            ("setup_s", "setup_s", ".3f"),
            ("mean_ms", "total_ms", ".2f"),
            ("samples_per_s", "samples/s", ".0f"),
            ("max_abs_diff", "max|dPred|", ".2e"),
        ],
    )
    return {
        "settings": {"samples": n_samples, "repeats": repeats, "params": params},
        "single_process": plain_rows,
        "parallel": par_rows,
        "parallel_settings": {"batch_size": batch_size, "samples": n_samples},
    }


# ----------------------------------------------------------------- raw overhead
def _noop_task(value):
    """Module-level no-op, importable by spawned workers."""
    return value + 1


def run_backend_overhead_benchmark(n_tasks: int = 500, workers=(2, 4)) -> dict:
    rows = []
    configs = [("sequential", 1)] + [("thread", w) for w in workers] + [("process", w) for w in workers]
    for backend_name, num_workers in configs:
        backend = make_backend(backend_name, num_workers=num_workers)
        backend.execute(_noop_task, list(range(8)))  # warm up pool
        try:
            result = time_function(
                lambda: backend.execute(_noop_task, list(range(n_tasks))),
                repeats=3,
                warmup=1,
                name="backend",
                samples=n_tasks,
            )
        finally:
            backend.close()
        rows.append(
            {
                "backend": backend_name,
                "workers": num_workers,
                "tasks": n_tasks,
                "mean_ms": result.mean_ms,
                "tasks_per_s": result.samples_per_second,
            }
        )
    print_table(
        f"Execution-backend overhead ({n_tasks} trivial Python tasks per call)",
        rows,
        [
            ("backend", "backend", "s"),
            ("workers", "workers", "d"),
            ("mean_ms", "mean_ms", ".2f"),
            ("tasks_per_s", "tasks/s", ".0f"),
        ],
    )
    return {"settings": {"tasks": n_tasks}, "runs": rows}


def main() -> dict:
    print("Running parallel benchmarks (this may take ~30-60 seconds) ...")
    payload = {
        "training": run_training_benchmark(),
        "inference": run_inference_benchmark(),
        "backend_overhead": run_backend_overhead_benchmark(),
    }
    path = save_results("bench_parallel", payload)
    print(f"\nSaved {path}")
    return payload


if __name__ == "__main__":
    main()

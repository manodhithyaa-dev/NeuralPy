"""Run every NumPyForge benchmark and write JSON results."""

from __future__ import annotations

import time

import bench_moe
import bench_parallel

from common import environment_info, save_results


def main() -> None:
    print("NumPyForge benchmark suite")
    env = environment_info()
    print(
        f"Python {env['python']} | NumPy {env['numpy']} | {env['platform']} | CPUs: {env['cpu_count']}"
    )
    start = time.perf_counter()
    parallel = {
        "training": bench_parallel.run_training_benchmark(),
        "inference": bench_parallel.run_inference_benchmark(),
        "backend_overhead": bench_parallel.run_backend_overhead_benchmark(),
    }
    moe = {
        "dispatch": bench_moe.run_dispatch_benchmark(),
        "expert_parallel": bench_moe.run_expert_parallel_benchmark(),
        "convergence": bench_moe.run_convergence_benchmark(),
    }
    elapsed = time.perf_counter() - start
    summary = {
        "elapsed_s": elapsed,
        "parallel": parallel,
        "moe": moe,
        "inputs": {
            "train_samples": parallel["training"]["settings"]["train_samples"],
            "inference_samples": parallel["inference"]["settings"]["samples"],
        },
    }
    path = save_results("all_benchmarks", summary)
    print(f"\nAll benchmarks finished in {elapsed:.1f}s. Saved {path}")


if __name__ == "__main__":
    main()

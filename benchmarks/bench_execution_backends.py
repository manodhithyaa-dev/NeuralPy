"""End-to-end benchmark of every NeuralPy execution backend.

Compares the NumPy reference, the native C++ CPU engine, the CUDA GPU backend,
the hybrid CPU/GPU backend and automatic selection on MLP workloads of
different sizes, batch sizes and dtypes.  It measures *end-to-end* training
and inference (not isolated kernels) and reports throughput, host RAM and GPU
VRAM usage, and the one-time backend initialisation cost.

The required reference workload is included explicitly:

    input 3072 -> hidden 1024, 512, 256, 128 -> batch 128 -> float32

Usage::

    .venv/bin/python benchmarks/bench_execution_backends.py
    .venv/bin/python benchmarks/bench_execution_backends.py --quick

Results are written to ``benchmarks/results/execution_backends.json``.  Every
number is a real measurement; unavailable backends are reported as such rather
than skipped silently.
"""

from __future__ import annotations

import argparse
import statistics
import time

import numpy as np

from common import environment_info, print_table, save_results

import neuralpy as nf
from neuralpy import Adam, Dense, ReLU, Sequential
from neuralpy.backends import (
    available_devices,
    cuda_available,
    cuda_memory_info,
    device_capabilities,
    host_memory_info,
    native_available,
)


def build_model(widths, device, dtype):
    layers = []
    for i in range(len(widths) - 1):
        layers.append(Dense(widths[i], widths[i + 1], seed=i))
        if i < len(widths) - 2:
            layers.append(ReLU())
    model = Sequential(layers, loss="mse", optimizer=Adam(lr=1e-3), device=device)
    if dtype is not None:
        model.astype(dtype)
    return model


def _time(fn, repeats, warmup):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return {
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "mean_ms": statistics.mean(samples),
        "samples_ms": samples,
    }


def _gpu_used_bytes():
    info = cuda_memory_info()
    return None if info is None else info.used_bytes


def benchmark_workload(name, widths, batch, dtype, devices, *, repeats, warmup, train_steps):
    x = np.random.default_rng(0).normal(size=(batch, widths[0])).astype(dtype)
    y = np.random.default_rng(1).normal(size=(batch, widths[-1])).astype(dtype)
    rows = []
    for device in devices:
        row = {
            "workload": name,
            "device": device,
            "batch": batch,
            "dtype": np.dtype(dtype).name,
            "params": None,
            "init_ms": None,
            "infer_ms": None,
            "infer_throughput": None,
            "train_ms": None,
            "train_throughput": None,
            "ram_delta_mb": None,
            "vram_delta_mb": None,
            "error": None,
        }
        try:
            ram_before = host_memory_info().used_bytes
            vram_before = _gpu_used_bytes()
            t0 = time.perf_counter()
            model = build_model(widths, device, dtype)
            row["init_ms"] = (time.perf_counter() - t0) * 1000.0
            row["params"] = model.count_params()
            # Warm up the executor / compile caches.
            model.predict(x)
            infer = _time(lambda: model.predict(x), repeats=repeats, warmup=warmup)
            row["infer_ms"] = infer["median_ms"]
            row["infer_throughput"] = batch / (infer["median_ms"] / 1000.0)
            train = _time(
                lambda: model.fit(x, y, epochs=1, batch_size=batch, verbose=0, shuffle=False),
                repeats=max(1, repeats // 2),
                warmup=1,
            )
            row["train_ms"] = train["median_ms"]
            row["train_throughput"] = batch / (train["median_ms"] / 1000.0)
            ram_after = host_memory_info().used_bytes
            vram_after = _gpu_used_bytes()
            if ram_before is not None and ram_after is not None:
                row["ram_delta_mb"] = (ram_after - ram_before) / (1024 * 1024)
            if vram_before is not None and vram_after is not None:
                row["vram_delta_mb"] = (vram_after - vram_before) / (1024 * 1024)
        except Exception as exc:  # pragma: no cover - depends on hardware
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="fewer repeats for a fast smoke run")
    parser.add_argument("--repeats", type=int, default=None)
    args = parser.parse_args(argv)

    repeats = args.repeats if args.repeats is not None else (3 if args.quick else 7)
    warmup = 1 if args.quick else 2

    devices = ["numpy"]
    if native_available():
        devices.append("cpu")
    if cuda_available():
        devices.extend(["cuda", "hybrid"])
    devices.append("auto")

    workloads = [
        ("small", [64, 32, 16], 32, np.float32),
        ("medium", [512, 256, 128], 128, np.float32),
        ("required", [3072, 1024, 512, 256, 128], 128, np.float32),
        ("large", [3072, 1024, 512, 256, 128], 512, np.float32),
        ("required_f64", [3072, 1024, 512, 256, 128], 128, np.float64),
    ]

    all_rows = []
    for name, widths, batch, dtype in workloads:
        print(f"\nRunning workload '{name}': widths={widths} batch={batch} dtype={np.dtype(dtype).name}")
        rows = benchmark_workload(
            name, widths, batch, dtype, devices,
            repeats=repeats, warmup=warmup, train_steps=1,
        )
        all_rows.extend(rows)

    columns = [
        ("workload", "workload", "s"),
        ("device", "device", "s"),
        ("batch", "batch", "d"),
        ("dtype", "dtype", "s"),
        ("params", "params", "d"),
        ("init_ms", "init ms", ".2f"),
        ("infer_ms", "infer ms", ".2f"),
        ("infer_throughput", "infer smp/s", ".0f"),
        ("train_ms", "train ms", ".2f"),
        ("train_throughput", "train smp/s", ".0f"),
        ("ram_delta_mb", "RAM dMB", ".1f"),
        ("vram_delta_mb", "VRAM dMB", ".1f"),
    ]
    print_table("Execution backend benchmark", all_rows, columns)

    payload = {
        "devices": devices,
        "available_devices": available_devices(),
        "capabilities": device_capabilities(),
        "repeats": repeats,
        "warmup": warmup,
        "rows": all_rows,
        "environment": environment_info(),
    }
    path = save_results("execution_backends", payload)
    print(f"\nSaved results to {path}")

    # Honest summary: report speedups only where both backends produced numbers.
    print("\nSummary (median end-to-end training time, lower is better):")
    for name, widths, batch, dtype in workloads:
        subset = [r for r in all_rows if r["workload"] == name and r["train_ms"]]
        if not subset:
            continue
        base = next((r for r in subset if r["device"] == "numpy"), None)
        line = [f"  {name:12s}"]
        for r in subset:
            tag = r["device"]
            if base and base["train_ms"]:
                line.append(f"{tag}={r['train_ms']:.1f}ms ({base['train_ms']/r['train_ms']:.2f}x)")
            else:
                line.append(f"{tag}={r['train_ms']:.1f}ms")
        print(" ".join(line))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Verify and benchmark the handwriting architecture across every backend.

Uses the exact handwriting-recognition architecture

    3072 -> 1024 -> 512 -> 256 -> 128 -> <classes>

with batch size 128.  The real handwriting dataset is not bundled with the
repository, so this script uses reproducible synthetic data of the same shape;
substitute the real arrays to reproduce the production run.

Two things are measured:

1. **Numerical parity** between NumPy and CUDA from identical initial weights:
   forward output, gradients, one optimizer step, optimizer state and final
   parameters after several steps (guards against the uninitialised-VRAM bug).
2. **End-to-end training** for NumPy, native CPU, CUDA, hybrid and auto:
   median step time, throughput, process CPU utilisation, GPU utilisation and
   VRAM use.

Usage::

    .venv/bin/python benchmarks/bench_handwriting_backends.py
"""

from __future__ import annotations

import argparse
import statistics
import subprocess
import threading
import time

import numpy as np

from common import environment_info, print_table, save_results

from neuralpy import MLP
from neuralpy.backends import (
    available_devices,
    cuda_available,
    cuda_memory_info,
    native_available,
)

INPUT_DIM = 32 * 32 * 3
HIDDEN = (1024, 512, 256, 128)
CLASSES = 10
BATCH = 128


def _make_data(n=256, seed=0):
    X = np.random.default_rng(seed).normal(size=(n, INPUT_DIM)).astype(np.float32)
    y = np.random.default_rng(seed + 1).integers(0, CLASSES, size=n).astype(np.int64)
    return X, y


def _build(device=None, seed=0):
    return MLP(
        input_dim=INPUT_DIM,
        output_dim=CLASSES,
        hidden_dims=HIDDEN,
        activation="relu",
        loss="cross_entropy",
        optimizer="adam",
        lr=1e-3,
        metrics=["accuracy"],
        seed=seed,
        device=device,
    )


def _copy_weights(src, dst):
    for (_, p1), (_, p2) in zip(src.named_parameters(), dst.named_parameters()):
        p2.data[...] = p1.data


def _max_diff(a, b):
    return float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))


# --------------------------------------------------------------------- parity
def parity_report(steps=5):
    if not cuda_available():
        return {"cuda_available": False}
    X, y = _make_data(256)
    ref = _build("numpy")
    cu = _build("cuda")
    _copy_weights(ref, cu)

    # forward
    out_ref = ref.forward(X)
    out_cu = cu.forward(X)
    forward_diff = _max_diff(out_ref, out_cu)

    # gradients
    ref.zero_grad()
    cu.zero_grad()
    _, g = ref.compute_loss(ref.forward(X), y)
    ref.backward(g)
    _, g2 = cu.compute_loss(cu.forward(X), y)
    cu.backward(g2)
    grad_diff = max(
        _max_diff(p1.grad, p2.grad)
        for (_, p1), (_, p2) in zip(ref.named_parameters(), cu.named_parameters())
    )

    # one optimizer step from identical gradients
    for (_, p1), (_, p2) in zip(ref.named_parameters(), cu.named_parameters()):
        gg = np.random.default_rng(7).normal(size=p1.shape).astype(np.float32)
        p1.grad[...] = gg
        p2.grad[...] = gg
    ref.optimizer.step(ref)
    cu.optimizer.step(cu)
    step_diff = max(
        _max_diff(p1.data, p2.data)
        for (_, p1), (_, p2) in zip(ref.named_parameters(), cu.named_parameters())
    )

    # multiple steps + optimizer state
    ref2 = _build("numpy")
    cu2 = _build("cuda")
    _copy_weights(ref2, cu2)
    for _ in range(steps):
        ref2.train_step(X, y)
        cu2.train_step(X, y)
    final_diff = max(
        _max_diff(p1.data, p2.data)
        for (_, p1), (_, p2) in zip(ref2.named_parameters(), cu2.named_parameters())
    )
    sd_ref = ref2.optimizer.state_dict()["state"]
    sd_cu = cu2.optimizer.state_dict()["state"]
    name = "layers.0.W"
    state_diff = max(
        _max_diff(sd_ref[name][f], sd_cu[name][f]) for f in ("exp_avg", "exp_avg_sq")
    )
    step_counter_match = sd_ref[name]["step"] == sd_cu[name]["step"]
    finite = all(np.isfinite(p.data).all() for _, p in cu2.named_parameters())

    return {
        "cuda_available": True,
        "forward_max_diff": forward_diff,
        "gradient_max_diff": grad_diff,
        "optimizer_step_max_diff": step_diff,
        "final_param_max_diff": final_diff,
        "optimizer_state_max_diff": state_diff,
        "step_counter_match": step_counter_match,
        "all_finite": finite,
        "steps": steps,
    }


# ------------------------------------------------------------------ benchmark
def _cpu_time():
    import resource

    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def _gpu_sampler(stop, samples):
    while not stop.is_set():
        try:
            out = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            util, mem = out.stdout.strip().splitlines()[0].split(",")
            samples.append((float(util), float(mem)))
        except Exception:
            pass
        time.sleep(0.05)


def benchmark(device, steps=30, warmup=5):
    X, y = _make_data(BATCH)
    model = _build(device)
    if device not in ("numpy",):
        model.astype(np.float32)

    for _ in range(warmup):
        model.train_step(X, y)

    gpu_samples = []
    stop = threading.Event()
    sampler = None
    if cuda_available() and device in ("cuda", "hybrid", "auto"):
        sampler = threading.Thread(target=_gpu_sampler, args=(stop, gpu_samples), daemon=True)
        sampler.start()

    cpu0 = _cpu_time()
    t0 = time.perf_counter()
    for _ in range(steps):
        model.train_step(X, y)
    wall = time.perf_counter() - t0
    cpu = _cpu_time() - cpu0

    if sampler is not None:
        stop.set()
        sampler.join(timeout=2)

    per_step_ms = wall / steps * 1000.0
    throughput = BATCH * steps / wall
    gpu_util = statistics.mean(s[0] for s in gpu_samples) if gpu_samples else None
    vram = max((s[1] for s in gpu_samples), default=None)
    mem = cuda_memory_info()
    return {
        "device": device,
        "backend": model.execution_summary()["backend"],
        "dtype": str(model.parameters()[0].data.dtype),
        "step_ms": per_step_ms,
        "throughput_samples_s": throughput,
        "cpu_percent": cpu / wall * 100.0,
        "gpu_util_percent": gpu_util,
        "vram_used_mb": vram,
        "vram_total_mb": None if mem is None else mem.total_bytes / (1024 * 1024),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args(argv)

    print("Parity (NumPy vs CUDA, identical initial weights):")
    parity = parity_report()
    for key, value in parity.items():
        print(f"  {key}: {value}")

    devices = ["numpy"]
    if native_available():
        devices.append("cpu")
    if cuda_available():
        devices.extend(["cuda", "hybrid", "auto"])

    rows = []
    for device in devices:
        print(f"\nBenchmarking {device} ...")
        rows.append(benchmark(device, steps=args.steps, warmup=args.warmup))

    columns = [
        ("device", "device", "s"),
        ("backend", "backend", "s"),
        ("dtype", "dtype", "s"),
        ("step_ms", "step ms", ".2f"),
        ("throughput_samples_s", "samples/s", ".0f"),
        ("cpu_percent", "CPU %", ".0f"),
        ("gpu_util_percent", "GPU %", ".0f"),
        ("vram_used_mb", "VRAM MB", ".0f"),
    ]
    print_table("Handwriting architecture (3072->1024->512->256->128, batch 128)", rows, columns)

    payload = {
        "architecture": {"input": INPUT_DIM, "hidden": list(HIDDEN), "classes": CLASSES, "batch": BATCH},
        "parity": parity,
        "benchmarks": rows,
        "available_devices": available_devices(),
        "environment": environment_info(),
    }
    path = save_results("handwriting_backends", payload)
    print(f"\nSaved results to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

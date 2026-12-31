"""Benchmark the optional native C++ CPU backend against the NumPy reference.

The script measures the same public backend calls on both
:class:`~neuralpy.backends.NumPyBackend` and
:class:`~neuralpy.backends.NativeCPUBackend`, then verifies numerical parity
before recording real wall-clock timings in
``benchmarks/results/native_backend.json``.

If the optional extension has not been built, the script records an explicit
``native_available: false`` result and exits without inventing numbers.

Usage::

    .venv/bin/python benchmarks/bench_backends.py
"""

from __future__ import annotations

import statistics
import time

import numpy as np

from common import print_table, regression_data, save_results

from neuralpy import Adam, Dense, MSE, Parameter, ReLU, Sequential
from neuralpy.backends import NativeCPUBackend, NumPyBackend, native_available


def _time_ms(fn, *, repeats: int = 7, warmup: int = 2) -> dict:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return {
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.mean(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "samples_ms": samples,
    }


def _max_abs_diff(a, b) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return float("inf")
    if a.size == 0:
        return 0.0
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def _add_row(
    rows,
    *,
    name: str,
    category: str,
    numpy_fn,
    native_fn,
    parity_fn=None,
    repeats: int = 7,
    warmup: int = 2,
):
    numpy_result = numpy_fn() if parity_fn is not None else None
    native_result = native_fn() if parity_fn is not None else None
    max_diff = None
    if parity_fn is not None:
        max_diff = float(parity_fn(numpy_result, native_result))
        if not np.isfinite(max_diff):
            raise AssertionError(f"non-finite parity difference in {name}: {max_diff}")

    numpy_timing = _time_ms(numpy_fn, repeats=repeats, warmup=warmup)
    native_timing = _time_ms(native_fn, repeats=repeats, warmup=warmup)
    speedup = numpy_timing["median_ms"] / native_timing["median_ms"]
    rows.append(
        {
            "name": name,
            "category": category,
            "numpy_ms": numpy_timing["median_ms"],
            "native_ms": native_timing["median_ms"],
            "speedup_numpy_over_native": speedup,
            "max_abs_diff": max_diff,
            "numpy_timing": numpy_timing,
            "native_timing": native_timing,
        }
    )


def run_kernel_benchmarks() -> list[dict]:
    reference = NumPyBackend()
    native = NativeCPUBackend()
    rows: list[dict] = []
    rng = np.random.default_rng(20261231)

    # Dense: realistic medium-large matmul plus a small shape that exposes
    # Python/wrapper overhead where the native path may not win.
    for m, k, n in ((64, 64, 32), (256, 1024, 1024)):
        x = rng.normal(size=(m, k))
        w = rng.normal(size=(k, n))
        b = rng.normal(size=(n,))
        g = rng.normal(size=(m, n))

        _add_row(
            rows,
            name=f"dense_forward {m}x{k}->{n}",
            category="dense",
            numpy_fn=lambda x=x, w=w, b=b: reference.dense_forward(x, w, b),
            native_fn=lambda x=x, w=w, b=b: native.dense_forward(x, w, b),
            parity_fn=lambda a, b: _max_abs_diff(a, b),
            repeats=5,
            warmup=2,
        )

        # Verify all three backward outputs (dx, weight grad, bias grad) on
        # fresh zero buffers before timing the accumulation path.
        wg_ref_parity = np.zeros_like(w)
        bg_ref_parity = np.zeros_like(b)
        wg_nat_parity = np.zeros_like(w)
        bg_nat_parity = np.zeros_like(b)
        dx_ref_parity = reference.dense_backward(
            g, x, w, wg_ref_parity, bg_ref_parity, True
        )
        dx_nat_parity = native.dense_backward(
            g, x, w, wg_nat_parity, bg_nat_parity, True
        )
        dx_parity_diff = _max_abs_diff(dx_ref_parity, dx_nat_parity)
        wg_parity_diff = _max_abs_diff(wg_ref_parity, wg_nat_parity)
        bg_parity_diff = _max_abs_diff(bg_ref_parity, bg_nat_parity)
        max_grad_diff = max(dx_parity_diff, wg_parity_diff, bg_parity_diff)
        if not np.isfinite(max_grad_diff):
            raise AssertionError(f"non-finite dense backward parity for {(m, k, n)}")

        wg_ref = np.zeros_like(w)
        bg_ref = np.zeros_like(b)
        wg_nat = np.zeros_like(w)
        bg_nat = np.zeros_like(b)
        _add_row(
            rows,
            name=f"dense_backward {m}x{k}->{n}",
            category="dense",
            numpy_fn=lambda g=g, x=x, w=w, wg=wg_ref, bg=bg_ref: reference.dense_backward(
                g, x, w, wg, bg, False
            ),
            native_fn=lambda g=g, x=x, w=w, wg=wg_nat, bg=bg_nat: native.dense_backward(
                g, x, w, wg, bg, False
            ),
            parity_fn=lambda a, b: _max_abs_diff(a, b),
            repeats=5,
            warmup=2,
        )
        rows[-1]["max_abs_diff"] = max(rows[-1]["max_abs_diff"], max_grad_diff)
        rows[-1]["dx_max_abs_diff"] = dx_parity_diff
        rows[-1]["weight_grad_max_abs_diff"] = wg_parity_diff
        rows[-1]["bias_grad_max_abs_diff"] = bg_parity_diff

    # Elementwise activation and GELU kernels on a 1M-element array.
    x = rng.normal(size=1_000_000)
    g = rng.normal(size=1_000_000)
    _add_row(
        rows,
        name="relu_forward 1M",
        category="activation",
        numpy_fn=lambda: reference.relu_forward(x),
        native_fn=lambda: native.relu_forward(x),
        parity_fn=lambda a, b: max(_max_abs_diff(a[0], b[0]), _max_abs_diff(a[1], b[1])),
        repeats=7,
    )
    ref_out, ref_mask = reference.relu_forward(x)
    nat_out, nat_mask = native.relu_forward(x)
    _add_row(
        rows,
        name="relu_backward 1M",
        category="activation",
        numpy_fn=lambda: reference.relu_backward(g, ref_mask),
        native_fn=lambda: native.relu_backward(g, nat_mask),
        parity_fn=lambda a, b: _max_abs_diff(a, b),
        repeats=7,
    )
    _add_row(
        rows,
        name="gelu_forward 1M",
        category="activation",
        numpy_fn=lambda: reference.gelu_forward(x),
        native_fn=lambda: native.gelu_forward(x),
        parity_fn=lambda a, b: max(_max_abs_diff(a[0], b[0]), _max_abs_diff(a[1], b[1])),
        repeats=7,
    )
    ref_out, ref_tanh = reference.gelu_forward(x)
    nat_out, nat_tanh = native.gelu_forward(x)
    _add_row(
        rows,
        name="gelu_backward 1M",
        category="activation",
        numpy_fn=lambda: reference.gelu_backward(g, x, ref_tanh),
        native_fn=lambda: native.gelu_backward(g, x, nat_tanh),
        parity_fn=lambda a, b: _max_abs_diff(a, b),
        repeats=7,
    )
    _add_row(
        rows,
        name="sigmoid_forward 1M",
        category="activation",
        numpy_fn=lambda: reference.sigmoid_forward(x),
        native_fn=lambda: native.sigmoid_forward(x),
        parity_fn=lambda a, b: _max_abs_diff(a, b),
        repeats=7,
    )
    softmax_input = rng.normal(size=(4096, 256))
    _add_row(
        rows,
        name="softmax_forward 4096x256",
        category="activation",
        numpy_fn=lambda: reference.softmax_forward(softmax_input),
        native_fn=lambda: native.softmax_forward(softmax_input),
        parity_fn=lambda a, b: _max_abs_diff(a, b),
        repeats=5,
    )

    # Losses.
    pred = rng.normal(size=1_000_000)
    target = rng.normal(size=1_000_000)
    _add_row(
        rows,
        name="mse_loss 1M",
        category="loss",
        numpy_fn=lambda: reference.mse_loss(pred, target),
        native_fn=lambda: native.mse_loss(pred, target),
        parity_fn=lambda a, b: max(abs(a[0] - b[0]), _max_abs_diff(a[1], b[1])),
        repeats=7,
    )
    logits = rng.normal(size=(2048, 512))
    labels = rng.integers(0, 512, size=2048, dtype=np.int64)
    _add_row(
        rows,
        name="cross_entropy 2048x512",
        category="loss",
        numpy_fn=lambda: reference.cross_entropy_loss(logits, labels, label_smoothing=0.05),
        native_fn=lambda: native.cross_entropy_loss(logits, labels, label_smoothing=0.05),
        parity_fn=lambda a, b: max(abs(a[0] - b[0]), _max_abs_diff(a[1], b[1])),
        repeats=5,
    )
    probs = rng.random(1_000_000)
    _add_row(
        rows,
        name="binary_cross_entropy 1M",
        category="loss",
        numpy_fn=lambda: reference.binary_cross_entropy_loss(pred, probs),
        native_fn=lambda: native.binary_cross_entropy_loss(pred, probs),
        parity_fn=lambda a, b: max(abs(a[0] - b[0]), _max_abs_diff(a[1], b[1])),
        repeats=7,
    )

    # Optimizer kernel: a persistent Adam state stepped repeatedly on 1M
    # parameters, matching training rather than cold-start allocation.
    n_params = 1_000_000
    base_data = rng.normal(size=n_params)
    base_grad = rng.normal(size=n_params)
    ref_param = Parameter(base_data.copy(), name="W")
    nat_param = Parameter(base_data.copy(), name="W")
    ref_param.grad = base_grad.copy()
    nat_param.grad = base_grad.copy()
    ref_opt = Adam(lr=1e-3)
    nat_opt = Adam(lr=1e-3)
    ref_opt.step(ref_param, backend=reference)
    nat_opt.step(nat_param, backend=native)
    parity_param_diff = _max_abs_diff(ref_param.data, nat_param.data)

    def run_opt(opt, param, backend):
        opt.step(param, backend=backend)

    ref_timing = _time_ms(
        lambda: run_opt(ref_opt, ref_param, reference), repeats=7, warmup=2
    )
    nat_timing = _time_ms(
        lambda: run_opt(nat_opt, nat_param, native), repeats=7, warmup=2
    )
    rows.append(
        {
            "name": "adam_step 1M parameters",
            "category": "optimizer",
            "numpy_ms": ref_timing["median_ms"],
            "native_ms": nat_timing["median_ms"],
            "speedup_numpy_over_native": ref_timing["median_ms"] / nat_timing["median_ms"],
            "max_abs_diff": parity_param_diff,
            "numpy_timing": ref_timing,
            "native_timing": nat_timing,
        }
    )
    return rows


def run_training_benchmark(
    *,
    epochs: int = 2,
    batch_size: int = 64,
    n_train: int = 2048,
    repeats: int = 3,
) -> dict:
    data = regression_data(
        n_train=n_train, n_test=512, n_features=32, n_outputs=2, seed=1234
    )
    X_train, y_train = data["X_train"], data["y_train"]
    X_test = data["X_test"]

    def build(device: str) -> Sequential:
        return Sequential(
            [
                Dense(32, 128, seed=0),
                ReLU(),
                Dense(128, 64, seed=1),
                ReLU(),
                Dense(64, 2, seed=2),
            ],
            loss="mse",
            optimizer=Adam(lr=1e-3),
            device=device,
        )

    def run_once(device: str):
        model = build(device)
        start = time.perf_counter()
        history = model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            shuffle=False,
            verbose=0,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return model, history, elapsed_ms

    # Parity check and warm-up (warm-up runs are not recorded).
    run_once("numpy")
    run_once("cpu")
    numpy_runs = [run_once("numpy") for _ in range(repeats)]
    native_runs = [run_once("cpu") for _ in range(repeats)]
    numpy_model, numpy_history, _ = numpy_runs[0]
    native_model, native_history, _ = native_runs[0]
    pred_diff = _max_abs_diff(numpy_model.predict(X_test), native_model.predict(X_test))
    param_diff = max(
        _max_abs_diff(p.data, q.data)
        for (_, p), (_, q) in zip(
            numpy_model.named_parameters(), native_model.named_parameters()
        )
    )
    numpy_ms = statistics.median(run[2] for run in numpy_runs)
    native_ms = statistics.median(run[2] for run in native_runs)
    if not np.isfinite(pred_diff) or not np.isfinite(param_diff):
        raise AssertionError("non-finite training parity difference")
    return {
        "settings": {
            "epochs": epochs,
            "batch_size": batch_size,
            "train_samples": n_train,
            "repeats": repeats,
            "model": "32->128->64->2 ReLU, MSE, Adam(lr=1e-3)",
        },
        "numpy_ms": numpy_ms,
        "native_ms": native_ms,
        "speedup_numpy_over_native": numpy_ms / native_ms,
        "numpy_final_train_loss": float(list(numpy_history)[-1]),
        "native_final_train_loss": float(list(native_history)[-1]),
        "max_abs_prediction_diff": pred_diff,
        "max_abs_parameter_diff": param_diff,
        "numpy_runs_ms": [run[2] for run in numpy_runs],
        "native_runs_ms": [run[2] for run in native_runs],
    }


def main() -> None:
    payload: dict = {
        "native_available": bool(native_available()),
    }
    if not payload["native_available"]:
        print(
            "Native C++ CPU extension is not built; no NumPy vs C++ comparison "
            "was measured. Build with: python scripts/build_native.py"
        )
        path = save_results("native_backend", payload)
        print(f"Saved {path}")
        return

    native = NativeCPUBackend()
    caps = native.capabilities()
    payload["native_capabilities"] = {
        key: caps.get(key)
        for key in (
            "name",
            "version",
            "compiler",
            "openmp",
            "active_threads",
            "blas_threads",
            "blas",
            "blas_available",
            "blas_symbol",
            "dense_backend",
            "dtypes",
        )
    }
    payload["notes"] = [
        "Timings are wall-clock medians on this machine; raw samples are included.",
        "NumPy and the native engine use the same runtime OpenBLAS dgemm where available.",
        "Native OpenMP and BLAS worker pools are both configured to active_threads; NumPy uses BLAS only.",
        "Run-to-run variation is expected on a shared desktop machine; inspect raw samples.",
        "speedup_numpy_over_native > 1 means the native backend was faster.",
    ]

    print("Native C++ backend benchmark")
    print(
        f"Native threads: {payload['native_capabilities']['active_threads']} | "
        f"BLAS threads: {payload['native_capabilities']['blas_threads']} | "
        f"BLAS: {payload['native_capabilities']['blas']}"
    )
    rows = run_kernel_benchmarks()
    payload["kernels"] = rows
    table_rows = [
        {
            "category": row["category"],
            "name": row["name"],
            "numpy_ms": row["numpy_ms"],
            "native_ms": row["native_ms"],
            "speedup": row["speedup_numpy_over_native"],
            "max_diff": row["max_abs_diff"] if row["max_abs_diff"] is not None else 0.0,
        }
        for row in rows
    ]
    print_table(
        "Kernel benchmarks (median wall-clock ms)",
        table_rows,
        [
            ("category", "category", "s"),
            ("name", "operation", "s"),
            ("numpy_ms", "numpy_ms", ".3f"),
            ("native_ms", "native_ms", ".3f"),
            ("speedup", "numpy/native", ".2f"),
            ("max_diff", "max_diff", ".2e"),
        ],
    )

    training = run_training_benchmark()
    payload["training"] = training
    print(
        "\nEnd-to-end training (2 epochs, 2048 samples, batch 64, "
        f"{training['settings']['repeats']} repeats): "
        f"NumPy {training['numpy_ms']:.2f} ms vs Native {training['native_ms']:.2f} ms "
        f"({training['speedup_numpy_over_native']:.2f}x), "
        f"max pred diff {training['max_abs_prediction_diff']:.2e}"
    )
    path = save_results("native_backend", payload)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()

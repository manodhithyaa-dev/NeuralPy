"""Demonstrate magnitude pruning, fake quantization and profiling reports."""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from numpyforge import MLP, Sequential, Dense, ReLU, load_model, save_model
from numpyforge.profiling import Profiler, benchmark_model, format_layer_profiles
from numpyforge.utils import estimate_quantized_size, quantize_model


def make_data(n=500, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 12))
    W = rng.normal(scale=0.5, size=(12, 2))
    y = X @ W + 0.1 * rng.normal(size=(n, 2))
    return X, y


def main() -> None:
    X, y = make_data()
    X_train, y_train = X[:400], y[:400]
    X_test, y_test = X[400:], y[400:]

    model = MLP(
        input_dim=12,
        output_dim=2,
        hidden_dims=(64, 32),
        activation="relu",
        loss="mse",
        optimizer="adam",
        lr=0.005,
        seed=0,
    )
    model.fit(X_train, y_train, epochs=12, batch_size=32, shuffle=False, verbose=0)
    baseline_loss = model.evaluate(X_test, y_test)
    baseline_params = model.count_params()
    print(f"Baseline: params={baseline_params} test_mse={baseline_loss:.5f}")

    # ------------------------------------------------------------- pruning
    prune_stats = model.prune(0.5)
    pruned_loss = model.evaluate(X_test, y_test)
    print(
        f"After 50% magnitude pruning: masked parameters={prune_stats['masked_parameters']} "
        f"mask sparsity={prune_stats['mask_sparsity']:.3f} "
        f"overall zero fraction={prune_stats['parameter_sparsity']:.3f} "
        f"test_mse={pruned_loss:.5f}"
    )
    print("Pruned tensors:", prune_stats["pruned_parameters"])

    # Pruning masks survive saving/loading and keep pruned entries at zero during training.
    with tempfile.TemporaryDirectory() as tmp:
        pruned_path = os.path.join(tmp, "pruned.npz")
        save_model(model, str(pruned_path))
        reloaded = load_model(str(pruned_path))
        assert np.allclose(reloaded.predict(X_test[:8]), model.predict(X_test[:8]))
        masks = {n: p.mask.copy() for n, p in reloaded.named_parameters() if p.mask is not None}
        reloaded.fit(X_train, y_train, epochs=2, batch_size=32, verbose=0, seed=1)
        for name, mask in masks.items():
            param = dict(reloaded.named_parameters())[name]
            assert np.array_equal(param.mask, mask)
            assert np.all(param.data[~mask] == 0.0)
        print(f"Reloaded pruned model retains {len(masks)} masks after training.")

    # -------------------------------------------------------- quantization (fake)
    estimate = estimate_quantized_size(model, bits=8, per_channel=True, symmetric=False)
    print(
        "Estimated 8-bit packed size: "
        f"{estimate['estimated_total_bytes']} bytes "
        f"(float weights {estimate['float_bytes']} bytes, "
        f"ratio {estimate['estimated_compression_ratio']:.2f}x) -- estimate only"
    )
    quant_model = MLP(
        input_dim=12,
        output_dim=2,
        hidden_dims=(64, 32),
        activation="relu",
        loss="mse",
        optimizer="adam",
        lr=0.005,
        seed=0,
    )
    quant_model.fit(X_train, y_train, epochs=12, batch_size=32, shuffle=False, verbose=0)
    q_report = quantize_model(quant_model, bits=8, per_channel=True, symmetric=False)
    quant_loss = quant_model.evaluate(X_test, y_test)
    print(
        f"Fake-quantized model: tensors={q_report['quantized_parameters']} "
        f"max_abs_error={q_report['max_abs_error']:.5f} rmse={q_report['rmse']:.5f} "
        f"estimated_compression={q_report['estimated_compression_ratio']:.2f}x "
        f"test_mse={quant_loss:.5f} (baseline {baseline_loss:.5f})"
    )
    print("Note:", q_report["note"])

    # ------------------------------------------------------------ profiling
    bench = benchmark_model(quant_model, X_test, y_test, repeats=3, warmup=1, batch_size=64)
    print(
        f"Benchmark: forward {bench['forward']['mean_ms']:.3f} ms, "
        f"forward+backward {bench['forward_backward']['mean_ms']:.3f} ms, "
        f"training_step {bench['training_step']['mean_ms']:.3f} ms"
    )

    seq = Sequential(
        [Dense(12, 64, seed=0), ReLU(), Dense(64, 32, seed=1), ReLU(), Dense(32, 2, seed=2)],
        loss="mse",
        optimizer="adam",
    )
    profiler = Profiler(seq)
    report = profiler.report(X_test, y_test, repeats=2, warmup=1, batch_size=64, include_layers=True)
    print(
        f"Report: model={report['model']} params={report['params']} "
        f"param_bytes={report['parameter_memory']['total_bytes']} "
        f"est_training_bytes={report['estimated_training_memory']['total_bytes']} "
        f"optimizer_state_source={report['estimated_training_memory']['optimizer_bytes_source']}"
    )
    print(format_layer_profiles(profiler.profile_layers(X_test[:16], repeats=2, warmup=1)))


if __name__ == "__main__":
    main()

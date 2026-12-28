"""Optional external PyTorch baseline (only runs when PyTorch is installed).

NumPyForge itself never imports PyTorch.  This standalone script builds the
same MLP as ``bench_parallel.make_training_model`` in PyTorch and trains it on
the same deterministic data for the same number of epochs, purely as an
external reference point.  If PyTorch is not installed it prints a skip
message and exits with status 0.
"""

from __future__ import annotations

import time

import numpy as np

from common import print_table, regression_data, save_results

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - depends on the environment
    torch = None
    nn = None


def main() -> None:
    if torch is None:
        print("PyTorch is not installed in this environment; baseline skipped (no results written).")
        return
    data = regression_data(n_train=4096, n_test=512, n_features=32, n_outputs=2, seed=1234)
    X_train = torch.tensor(data["X_train"], dtype=torch.float64)
    y_train = torch.tensor(data["y_train"], dtype=torch.float64)
    X_test = torch.tensor(data["X_test"], dtype=torch.float64)
    y_test = torch.tensor(data["y_test"], dtype=torch.float64)

    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(32, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 2)
    ).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    epochs, batch_size = 4, 64
    n = X_train.shape[0]
    start = time.perf_counter()
    for _ in range(epochs):
        for b in range(0, n, batch_size):
            xb, yb = X_train[b : b + batch_size], y_train[b : b + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
    total_s = time.perf_counter() - start
    with torch.no_grad():
        test_mse = float(loss_fn(model(X_test), y_test))
    row = {
        "framework": f"pytorch {torch.__version__}",
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "total_train_s": total_s,
        "train_samples_per_s": n * epochs / total_s,
        "test_mse": test_mse,
        "params": int(sum(p.numel() for p in model.parameters())),
    }
    print_table(
        "Optional PyTorch baseline (32->256->128->2, 4096 samples, batch 64, 4 epochs, float64, CPU)",
        [row],
        [
            ("framework", "framework", "s"),
            ("threads", "torch threads", "d"),
            ("total_train_s", "total_s", ".3f"),
            ("train_samples_per_s", "samples/s", ".0f"),
            ("test_mse", "test_mse", ".5f"),
        ],
    )
    print(f"Saved {save_results('pytorch_baseline', {'run': row})}")


if __name__ == "__main__":
    main()

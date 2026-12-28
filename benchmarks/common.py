"""Shared helpers for the NumPyForge benchmark scripts.

Run benchmark scripts from the repository root with the virtualenv Python::

    .venv/bin/python benchmarks/run_all.py
    .venv/bin/python benchmarks/bench_parallel.py
    .venv/bin/python benchmarks/bench_moe.py

Every script writes a JSON report under ``benchmarks/results/`` and prints a
readable summary table.
"""

from __future__ import annotations

import json
import os
import platform
import sys
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def environment_info() -> dict:
    """Describe the interpreter, NumPy build and machine used for a run."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_count": os.cpu_count(),
    }


def save_results(name: str, payload: dict) -> str:
    """Attach environment/timestamp metadata and write ``results/<name>.json``."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    document = {
        "benchmark": name,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": environment_info(),
        **payload,
    }
    path = os.path.join(RESULTS_DIR, f"{name}.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, sort_keys=False)
    return path


def print_table(title: str, rows: list[dict], columns: list[tuple[str, str, str]]) -> None:
    """Print ``rows`` as a plain-text table.

    ``columns`` is a list of ``(key, header, format_spec)`` tuples.  Missing
    keys render as ``"-"``.
    """
    print(f"\n{title}")
    print("-" * len(title))
    headers = [header for _, header, _ in columns]
    formatted = []
    for row in rows:
        line = []
        for key, _, spec in columns:
            value = row.get(key, None)
            if value is None:
                line.append("-")
            else:
                line.append(format(value, spec))
        formatted.append(line)
    widths = [len(h) for h in headers]
    for line in formatted:
        for i, cell in enumerate(line):
            widths[i] = max(widths[i], len(cell))
    header_line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    print(header_line)
    print("  ".join("-" * w for w in widths))
    for line in formatted:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(line)))


def regression_data(
    n_train: int = 4096,
    n_test: int = 512,
    n_features: int = 32,
    n_outputs: int = 2,
    noise: float = 0.1,
    seed: int = 1234,
) -> dict:
    """Deterministic linear-regression dataset with additive Gaussian noise."""
    children = np.random.SeedSequence(seed).spawn(3)
    rng_w, rng_train, rng_test = (np.random.default_rng(child) for child in children)
    W = rng_w.normal(scale=1.0 / np.sqrt(n_features), size=(n_features, n_outputs))
    X_train = rng_train.normal(size=(n_train, n_features))
    X_test = rng_test.normal(size=(n_test, n_features))
    y_train = X_train @ W + noise * rng_train.normal(size=(n_train, n_outputs))
    y_test = X_test @ W + noise * rng_test.normal(size=(n_test, n_outputs))
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "W": W,
    }


def classification_data(
    n_train: int = 768,
    n_test: int = 256,
    n_features: int = 8,
    n_classes: int = 4,
    cluster_std: float = 0.7,
    center_scale: float = 2.0,
    seed: int = 1234,
) -> dict:
    """Deterministic Gaussian-cluster classification dataset."""
    children = np.random.SeedSequence(seed).spawn(3)
    rng_c, rng_train, rng_test = (np.random.default_rng(child) for child in children)
    centers = rng_c.normal(scale=center_scale, size=(n_classes, n_features))

    def sample(rng, n):
        labels = rng.integers(0, n_classes, size=n)
        X = centers[labels] + rng.normal(scale=cluster_std, size=(n, n_features))
        order = rng.permutation(n)
        return X[order], labels[order]

    X_train, y_train = sample(rng_train, n_train)
    X_test, y_test = sample(rng_test, n_test)
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "centers": centers,
    }


def accuracy(labels, logits) -> float:
    """Top-1 accuracy for integer labels and a ``(N, C)`` score matrix."""
    pred = np.argmax(np.asarray(logits), axis=-1)
    return float(np.mean(pred == np.asarray(labels)))


__all__ = [
    "ROOT",
    "RESULTS_DIR",
    "environment_info",
    "save_results",
    "print_table",
    "regression_data",
    "classification_data",
    "accuracy",
]

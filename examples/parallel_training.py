"""Data-parallel training and parallel inference with parity checks."""

from __future__ import annotations

import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from numpyforge import MLP
from numpyforge.parallel import DataParallelRunner, InferenceParallel


def make_model(seed=0):
    return MLP(
        input_dim=16,
        output_dim=3,
        hidden_dims=(48, 24),
        activation="relu",
        loss="mse",
        optimizer="adam",
        lr=0.005,
        seed=seed,
    )


def make_data(n=480, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 16))
    W = rng.normal(scale=0.5, size=(16, 3))
    y = X @ W + 0.05 * rng.normal(size=(n, 3))
    return X, y


def main() -> None:
    X, y = make_data()
    X_train, y_train = X[:400], y[:400]
    X_test, y_test = X[400:], y[400:]

    # Single-process reference trained for 3 epochs with deterministic order.
    reference = make_model(seed=0)
    ref_history = reference.fit(
        X_train, y_train, epochs=3, batch_size=40, shuffle=False, verbose=0
    )
    ref_weights = {n: p.data.copy() for n, p in reference.named_parameters()}
    ref_loss = reference.evaluate(X_test, y_test)

    for backend in ("sequential", "thread", "process"):
        model = make_model(seed=0)
        runner = DataParallelRunner(model, num_workers=2, backend=backend)
        start = time.perf_counter()
        try:
            history = runner.fit(
                X_train,
                y_train,
                epochs=3,
                batch_size=40,
                shuffle=False,
                verbose=0,
            )
        finally:
            runner.close()
        elapsed = time.perf_counter() - start
        max_diff = max(
            float(np.max(np.abs(p.data - ref_weights[n]))) for n, p in model.named_parameters()
        )
        loss = model.evaluate(X_test, y_test)
        print(
            f"backend={backend:10s} train_time={elapsed:.3f}s "
            f"final_batch_loss={history.history['loss'][-1]:.6f} "
            f"test_loss={loss:.6f} max|dW|={max_diff:.2e}"
        )
        assert max_diff < 1e-10, f"{backend} diverged from sequential reference"
        assert abs(loss - ref_loss) < 1e-10

    # Parallel inference on a trained model: outputs must match plain predict.
    model = reference
    expected = model.predict(X_test, batch_size=16)
    for backend in ("sequential", "thread", "process"):
        with InferenceParallel(model, num_workers=2, backend=backend) as parallel:
            got = parallel.predict(X_test, batch_size=16)
        diff = float(np.max(np.abs(got - expected)))
        print(f"inference backend={backend:10s} max|dPred|={diff:.2e}")
        assert np.array_equal(got, expected)

    print("All parallel runs matched the single-process reference.")


if __name__ == "__main__":
    main()

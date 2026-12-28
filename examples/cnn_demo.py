"""Train a small CNN classifier on a synthetic image task (channels-last inputs)."""

from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from numpyforge import CNNClassifier


def make_images(n=256, size=8, seed=0):
    """Brightness-pattern classification: class 0 = horizontal gradient, 1 = vertical."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, size, size, 1))
    y = np.zeros(n, dtype=np.int64)
    for i in range(n):
        cls = int(rng.integers(0, 2))
        pattern = np.linspace(0.0, 1.0, size)
        if cls == 0:
            img = np.tile(pattern, (size, 1))
        else:
            img = np.tile(pattern[:, None], (1, size))
        img = (img if rng.random() < 0.5 else 1.0 - img) + 0.15 * rng.normal(size=img.shape)
        X[i, :, :, 0] = img
        y[i] = cls
    return X, y


def main() -> None:
    X, y = make_images()
    X_train, y_train = X[:200], y[:200]
    X_test, y_test = X[200:], y[200:]

    model = CNNClassifier(
        input_shape=(8, 8, 1),
        num_classes=2,
        conv_channels=(8, 16),
        kernel_size=3,
        pool_size=2,
        hidden_dims=(16,),
        activation="relu",
        dropout=0.0,
        use_batchnorm=False,
        loss="cross_entropy",
        optimizer="adam",
        lr=0.01,
        seed=0,
    )
    print(model.summary())
    history = model.fit(
        X_train,
        y_train,
        epochs=8,
        batch_size=16,
        val=(X_test, y_test),
        log_every=2,
        seed=1,
        verbose=1,
    )
    metrics = model.evaluate(X_test, y_test, return_metrics=True)
    print("Test metrics:", {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()})
    print(f"Final training loss: {history.history['loss'][-1]:.4f}")


if __name__ == "__main__":
    main()

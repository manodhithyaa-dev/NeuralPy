"""Dense classifier with BatchNorm, Dropout, callbacks and evaluation metrics."""

from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from numpyforge import (
    BatchNorm,
    CrossEntropy,
    Dense,
    Dropout,
    ReLU,
    Sequential,
    confusion_matrix,
    precision_recall_f1,
)
from numpyforge.layers import Softmax


def make_clusters(n=750, features=8, classes=3, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=2.0, size=(classes, features))
    labels = rng.integers(0, classes, size=n)
    X = centers[labels] + rng.normal(scale=1.0, size=(n, features))
    return X, labels


def main() -> None:
    X, y = make_clusters()
    # Stratified split: 70% train / 15% validation / 15% test.
    from numpyforge.data import train_test_split

    X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.3, stratify=y, seed=3)
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, seed=3)

    model = Sequential(
        [
            Dense(8, 32),
            BatchNorm(32),
            ReLU(),
            Dropout(0.1),
            Dense(32, 16),
            ReLU(),
            Dense(16, 3),
        ]
    )
    model.compile(
        optimizer="adam",
        loss=CrossEntropy(),
        metrics=["accuracy"],
        l2=1e-4,
    )
    # Learning-rate schedule: step decay every 8 epochs.
    from numpyforge.training import StepLR

    history = model.fit(
        X_train,
        y_train,
        epochs=20,
        batch_size=32,
        val=(X_val, y_val),
        scheduler=StepLR(model.optimizer, step_size=8, gamma=0.5),
        log_every=5,
        seed=0,
        verbose=1,
    )
    print("History keys:", sorted(history.history))

    metrics = model.evaluate(X_test, y_test, batch_size=64, return_metrics=True)
    print("Test metrics:", {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()})
    logits = model.predict(X_test)
    probabilities = Softmax()(logits, training=False)
    print("Predicted probability row sums (first 3):", np.round(probabilities[:3].sum(axis=1), 6).tolist())
    predictions = logits.argmax(axis=1)
    print("Confusion matrix:\n", confusion_matrix(y_test, predictions, num_classes=3))
    precision, recall, f1 = precision_recall_f1(y_test, predictions, average="macro")
    print(f"Macro precision/recall/F1: {precision:.4f} / {recall:.4f} / {f1:.4f}")
    print("Model summary:\n" + model.summary())


if __name__ == "__main__":
    main()

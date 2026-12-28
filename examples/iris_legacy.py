"""Load the legacy SavedModel artefacts with NumPyForge and compare predictions.

The original ``legacy/main.py`` trained ``legacy/neural_network.py`` on the
Iris dataset and saved raw weight arrays to ``legacy/iris_model.npz`` plus
feature standardisation statistics to ``legacy/iris_preprocessing.npz``.  This
example builds the matching NumPyForge model, loads those files and verifies
that NumPyForge reproduces the legacy implementation's logits exactly on a few
representative inputs.

The raw Iris dataset itself is not shipped with the repository (the legacy
``legacy/main.py`` downloads it through HuggingFace ``datasets``), so this
script uses representative flower measurements to exercise the checkpoint.
Replace them with real Iris rows to classify actual flowers.
"""

from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEGACY_DIR = os.path.join(ROOT, "legacy")
for _path in (ROOT, LEGACY_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from numpyforge import Adam, CrossEntropy, Dense, Dropout, NeuralNetwork, ReLU

import neural_network as legacy_nn  # noqa: E402  (original single-file implementation)


def main() -> None:
    preprocessing = np.load(os.path.join(LEGACY_DIR, "iris_preprocessing.npz"))
    mean = preprocessing["mean"]
    std = preprocessing["std"]
    class_names = preprocessing["class_names"]
    print("Saved class names:", list(class_names))

    # Same architecture as the original training script in legacy/main.py.
    model = NeuralNetwork(
        [
            Dense(4, 32),
            ReLU(),
            Dense(32, 64),
            ReLU(),
            Dropout(0.1),
            Dense(64, 32),
            ReLU(),
            Dense(32, 3, init="xavier"),
        ],
        loss=CrossEntropy(),
        optimizer=Adam(lr=0.005, weight_decay=1e-4),
    )
    model.load(os.path.join(LEGACY_DIR, "iris_model.npz"))

    # Rebuild the legacy implementation and load the same checkpoint.
    legacy = legacy_nn.NeuralNetwork(
        layers=[
            legacy_nn.Dense(4, 32),
            legacy_nn.ReLU(),
            legacy_nn.Dense(32, 64),
            legacy_nn.ReLU(),
            legacy_nn.Dropout(0.1),
            legacy_nn.Dense(64, 32),
            legacy_nn.ReLU(),
            legacy_nn.Dense(32, 3, init="xavier"),
        ],
        loss=legacy_nn.CrossEntropy(),
        optimizer=legacy_nn.Adam(lr=0.005, weight_decay=1e-4),
    )
    legacy.load(os.path.join(LEGACY_DIR, "iris_model.npz"))

    # Representative Iris measurements (sepal length/width, petal length/width).
    raw_features = np.array(
        [
            [5.1, 3.5, 1.4, 0.2],  # Iris-setosa
            [5.9, 3.0, 4.2, 1.5],  # Iris-versicolor
            [6.3, 3.3, 6.0, 2.5],  # Iris-virginica
            [7.3, 2.9, 6.3, 1.8],
        ],
        dtype=np.float64,
    )
    X = (raw_features - mean) / std

    logits = model.predict(X)
    legacy_logits = legacy.predict(X)
    diff = float(np.max(np.abs(logits - legacy_logits)))
    predictions = np.argmax(logits, axis=1)
    print(f"Max |numpyforge - legacy| logits: {diff:.3e}")
    assert np.allclose(logits, legacy_logits, atol=1e-12), "legacy compatibility mismatch"
    for row, pred, scores in zip(raw_features, predictions, logits):
        print(
            f"features={row.tolist()} -> {str(class_names[pred]):15s} "
            f"logits={np.round(scores, 4).tolist()}"
        )


if __name__ == "__main__":
    main()

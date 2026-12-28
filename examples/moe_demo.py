"""Train a SparseMoE classifier and inspect routing statistics."""

from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from numpyforge import Dense, MLP, SparseMoE
from numpyforge.moe import MoELayer


def make_clusters(n=600, features=8, classes=4, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=2.0, size=(classes, features))
    labels = rng.integers(0, classes, size=n)
    X = centers[labels] + rng.normal(scale=0.8, size=(n, features))
    return X, labels


def main() -> None:
    X, y = make_clusters()
    X_train, y_train = X[:480], y[:480]
    X_test, y_test = X[480:], y[480:]

    model = SparseMoE(
        input_dim=8,
        output_dim=4,
        num_experts=4,
        hidden_dims=(32,),
        top_k=2,
        model_dim=16,
        aux_loss_weight=0.01,
        activation="relu",
        dropout=0.0,
        loss="cross_entropy",
        optimizer="adam",
        lr=0.01,
        metrics=["accuracy"],
        seed=0,
    )
    print(model.summary())
    history = model.fit(
        X_train,
        y_train,
        epochs=15,
        batch_size=32,
        val=(X_test, y_test),
        log_every=5,
        seed=1,
        verbose=1,
    )
    metrics = model.evaluate(X_test, y_test, return_metrics=True)
    print("Test metrics:", {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()})

    # After a forward pass, the MoE layer exposes detailed routing statistics.
    _ = model.predict(X_test)
    stats = model.routing_stats()
    print("Expert token counts:", stats["expert_counts"])
    print("Expert fractions:", [round(x, 3) for x in stats["expert_fractions"]])
    print("Load imbalance:", round(stats["imbalance"], 4))
    print("Mean confidence:", round(stats["confidence"], 4), "Router entropy:", round(stats["entropy"], 4))
    print("Routing auxiliary loss (last forward):", round(stats["aux_loss"], 5))
    print("Training auxiliary loss total:", round(model.total_auxiliary_loss(), 5))

    viz = model.moe.visualization_data(num_bins=5)
    print("Top-1 expert per token (first 12):", viz["top1_expert"][:12].tolist())

    # A standalone MoE layer can be combined with any head.
    layer = MoELayer(input_dim=8, output_dim=8, num_experts=3, hidden_dims=(16,), top_k=1, seed=3)
    out = layer(X_test, training=False)
    print("Standalone MoELayer output shape:", out.shape)
    print("Standalone routing counts:", layer.routing_stats()["expert_counts"])


if __name__ == "__main__":
    main()

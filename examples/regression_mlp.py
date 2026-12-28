"""Train an MLP regressor with validation, early stopping, scheduling and CSV logging."""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from numpyforge import MLP, CSVLogger, EarlyStopping, StepLR, save_model, load_model


def main() -> None:
    rng = np.random.default_rng(0)
    n, features = 600, 6
    W = rng.normal(scale=0.7, size=(features, 1))
    X = rng.normal(size=(n, features))
    y = X @ W + 0.1 * X[:, :1] * X[:, 1:2] + 0.05 * rng.normal(size=(n, 1))

    X_train, y_train = X[:480], y[:480]
    X_val, y_val = X[480:], y[480:]

    model = MLP(
        input_dim=features,
        output_dim=1,
        hidden_dims=(32, 16),
        activation="relu",
        loss="mse",
        optimizer="adam",
        lr=0.01,
        l2=1e-4,
        seed=0,
    )

    with tempfile.TemporaryDirectory() as tmp:
        csv_path = os.path.join(tmp, "history.csv")
        callbacks = [CSVLogger(csv_path)]
        scheduler = StepLR(model.optimizer, step_size=10, gamma=0.5)
        history = model.fit(
            X_train,
            y_train,
            epochs=25,
            batch_size=32,
            val=(X_val, y_val),
            callbacks=callbacks,
            scheduler=scheduler,
            early_stopping=EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
            log_every=5,
            seed=1,
            verbose=1,
        )
        print("History keys:", sorted(history.history))
        print(f"Epochs run: {len(history)}  best epoch: {history.best_epoch}")

        # Save, reload and compare predictions.
        path = os.path.join(tmp, "regressor.npz")
        save_model(model, path)
        restored = load_model(path)
        pred = model.predict(X_val[:5])
        restored_pred = restored.predict(X_val[:5])
        assert np.allclose(pred, restored_pred)
        print(f"Reloaded model predictions match (max diff {np.max(np.abs(pred - restored_pred)):.1e})")

        pred_full = model.predict(X_val)
        rmse = float(np.sqrt(np.mean((pred_full - y_val) ** 2)))
        print(f"Validation RMSE: {rmse:.4f}")
        print("Validation metrics:", model.evaluate(X_val, y_val, return_metrics=True))
        print("\nFirst 5 CSV history rows:")
        with open(csv_path, encoding="utf-8") as handle:
            for _ in range(6):
                print("  " + handle.readline().rstrip())


if __name__ == "__main__":
    main()

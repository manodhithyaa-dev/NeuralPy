
import numpy as np
from datasets import load_dataset

from neural_network import (
    NeuralNetwork,
    Dense,
    ReLU,
    Dropout,
    CrossEntropy,
    Adam
)


# --------------------------------------------------
# 1. Download dataset from Hugging Face
# --------------------------------------------------

print("Downloading Iris dataset...")

dataset = load_dataset("scikit-learn/iris", split="train")

feature_columns = [
    "SepalLengthCm",
    "SepalWidthCm",
    "PetalLengthCm",
    "PetalWidthCm"
]

X = np.column_stack([
    np.asarray(dataset[column], dtype=np.float64)
    for column in feature_columns
])

labels = np.asarray(dataset["Species"])

class_names = sorted(np.unique(labels).tolist())

label_map = {
    name: index
    for index, name in enumerate(class_names)
}

y = np.array([label_map[label] for label in labels])

print("Dataset downloaded successfully!")
print("Features:", X.shape)
print("Labels:", y.shape)
print("Classes:", class_names)


# --------------------------------------------------
# 2. Stratified train/validation/test split
# --------------------------------------------------

rng = np.random.default_rng(42)

train_indices = []
val_indices = []
test_indices = []

for class_id in np.unique(y):

    indices = np.where(y == class_id)[0]
    rng.shuffle(indices)

    train_end = int(len(indices) * 0.70)
    val_end = int(len(indices) * 0.85)

    train_indices.extend(indices[:train_end])
    val_indices.extend(indices[train_end:val_end])
    test_indices.extend(indices[val_end:])

train_indices = np.array(train_indices)
val_indices = np.array(val_indices)
test_indices = np.array(test_indices)

rng.shuffle(train_indices)
rng.shuffle(val_indices)
rng.shuffle(test_indices)

X_train, y_train = X[train_indices], y[train_indices]
X_val, y_val = X[val_indices], y[val_indices]
X_test, y_test = X[test_indices], y[test_indices]


# --------------------------------------------------
# 3. Normalize features
# --------------------------------------------------

mean = X_train.mean(axis=0)
std = X_train.std(axis=0)

std[std == 0] = 1.0

X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std


# --------------------------------------------------
# 4. Build neural network
# --------------------------------------------------

model = NeuralNetwork(

    layers=[
        Dense(4, 32),
        ReLU(),

        Dense(32, 64),
        ReLU(),
        Dropout(0.1),

        Dense(64, 32),
        ReLU(),

        Dense(32, 3, init="xavier")
    ],

    loss=CrossEntropy(),

    optimizer=Adam(
        lr=0.005,
        weight_decay=1e-4
    )
)


# --------------------------------------------------
# 5. Train model
# --------------------------------------------------

print("\nStarting training...\n")

history = model.fit(
    X_train,
    y_train,
    epochs=300,
    batch_size=16,
    val=(X_val, y_val),
    log_every=25
)


# --------------------------------------------------
# 6. Evaluate model
# --------------------------------------------------

logits = model.predict(X_test)

predictions = np.argmax(logits, axis=1)

accuracy = np.mean(predictions == y_test)

test_loss = model.evaluate(X_test, y_test)

print("\n" + "=" * 45)
print("           FINAL EVALUATION")
print("=" * 45)

print(f"Test Loss     : {test_loss:.6f}")
print(f"Test Accuracy : {accuracy * 100:.2f}%")

print("\nPredictions:")

for i in range(len(y_test)):

    actual = class_names[y_test[i]]
    predicted = class_names[predictions[i]]

    status = "CORRECT" if actual == predicted else "WRONG"

    print(
        f"Actual: {actual:15s} "
        f"Predicted: {predicted:15s} "
        f"[{status}]"
    )


# --------------------------------------------------
# 7. Confusion matrix
# --------------------------------------------------

num_classes = len(class_names)

confusion = np.zeros(
    (num_classes, num_classes),
    dtype=int
)

for actual, predicted in zip(y_test, predictions):
    confusion[actual, predicted] += 1

print("\nConfusion Matrix:")
print(confusion)


# --------------------------------------------------
# 8. Save trained model
# --------------------------------------------------

model.save("iris_model.npz")

np.savez(
    "iris_preprocessing.npz",
    mean=mean,
    std=std,
    class_names=np.array(class_names)
)

print("\nModel saved successfully!")
print("Weights: iris_model.npz")
print("Preprocessing: iris_preprocessing.npz")

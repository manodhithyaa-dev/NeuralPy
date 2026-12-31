"""Handwriting recognition training script (NeuralPy 2.x, GPU-aware).

Dataset loading, image preprocessing, label encoding, shuffle logic, model
architecture, evaluation and reporting are unchanged from the original script.
The only change is backend execution:

* parameters and inputs are explicitly ``float32`` (required by the CUDA and
  hybrid kernels),
* CUDA availability is detected with :func:`neuralpy.backends.cuda_available`,
* ``model.to("cuda")`` is used when a GPU is present and training runs through
  ``model.fit`` directly (the GPU is the parallel unit; an 8-worker
  ``DataParallelRunner`` on one GPU would serialise on the device and multiply
  VRAM use),
* the CPU fallback keeps ``DataParallelRunner(num_workers=8, backend="thread")``.

Run with::

    python handwriting_recognition.py
"""

from neuralpy import MLP
from neuralpy.parallel import DataParallelRunner
from neuralpy.backends import cuda_available, cuda_status

from PIL import Image
import numpy as np
from pathlib import Path
import csv


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"

IMAGE_SIZE = (32, 32)

SPLIT_DIRS = {
    "train": DATASET_DIR / "train_v2" / "train",
    "test": DATASET_DIR / "test_v2" / "test",
    "validation": DATASET_DIR / "validation_v2" / "validation"
}


def _load_dataset_array(split_name):
    """Load dataset into a preallocated float32 array."""

    split_dir = SPLIT_DIRS[split_name]
    csv_path = DATASET_DIR / f"written_name_{split_name}_v2.csv"

    if not split_dir.exists():
        raise FileNotFoundError(
            f"Image directory not found: {split_dir}"
        )

    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV file not found: {csv_path}"
        )

    total_rows = 0
    capacity = 0

    # First pass: count valid records.
    with open(csv_path, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            total_rows += 1
            label = row["IDENTITY"].strip()

            if label and label != "0":
                capacity += 1

    print(f"\nLoading {split_name}: {total_rows} CSV records")

    feature_dim = IMAGE_SIZE[0] * IMAGE_SIZE[1] * 3

    x_buf = np.empty(
        (capacity, feature_dim),
        dtype=np.float32
    )

    y_buf = [None] * capacity
    loaded = 0

    # Second pass: load images.
    with open(csv_path, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:

            filename = row["FILENAME"].strip()
            label = row["IDENTITY"].strip()

            if not label or label == "0":
                continue

            image_path = split_dir / filename

            try:
                with Image.open(image_path) as img:
                    image = img.convert("RGB")
                    image = image.resize(IMAGE_SIZE)

                    array = np.asarray(
                        image,
                        dtype=np.float32
                    )

                row_view = x_buf[loaded].reshape(
                    IMAGE_SIZE[0],
                    IMAGE_SIZE[1],
                    3
                )

                np.divide(
                    array,
                    255.0,
                    out=row_view
                )

                y_buf[loaded] = label
                loaded += 1

            except Exception as e:
                print(f"Skipping {image_path}: {e}")

    print(f"Successfully loaded: {loaded} images")

    return x_buf[:loaded], y_buf[:loaded]


def load_dataset(split_name):
    """Backwards-compatible public loader."""

    x, y = _load_dataset_array(split_name)

    return list(x), y


def shuffle_dataset_inplace(x_train, y_train, seed=43):
    """Shuffle training data without allocating a second full matrix."""

    rng = np.random.default_rng(seed)

    indices = rng.permutation(len(x_train))

    visited = np.zeros(
        len(indices),
        dtype=bool
    )

    for start in range(len(indices)):

        if visited[start]:
            continue

        carry = x_train[start].copy()
        carry_y = int(y_train[start])

        dst = start

        while True:

            src = int(indices[dst])

            visited[dst] = True

            if src == start:

                x_train[dst] = carry
                y_train[dst] = carry_y

                break

            x_train[dst] = x_train[src]
            y_train[dst] = y_train[src]

            dst = src


def main():

    # ==========================================
    # DATASET LOADING
    # ==========================================

    x_train, y_train = _load_dataset_array("train")

    x_test, y_test = _load_dataset_array("test")

    x_val, y_val = _load_dataset_array("validation")


    # ==========================================
    # VALIDATE DATASETS
    # ==========================================

    if len(x_train) == 0:
        raise ValueError("Training dataset is empty.")

    if len(x_test) == 0:
        raise ValueError("Testing dataset is empty.")

    if len(x_val) == 0:
        raise ValueError("Validation dataset is empty.")


    # ==========================================
    # LABEL ENCODING
    # ==========================================

    classes = sorted(
        set(y_train) |
        set(y_test) |
        set(y_val)
    )

    class_to_label = {
        name: index
        for index, name in enumerate(classes)
    }

    y_train = np.array(
        [class_to_label[label] for label in y_train],
        dtype=np.int64
    )

    y_test = np.array(
        [class_to_label[label] for label in y_test],
        dtype=np.int64
    )

    y_val = np.array(
        [class_to_label[label] for label in y_val],
        dtype=np.int64
    )


    # ==========================================
    # SHUFFLE TRAINING DATA
    # ==========================================

    shuffle_dataset_inplace(
        x_train,
        y_train,
        seed=43
    )


    # ==========================================
    # DATASET SUMMARY
    # ==========================================

    print("\n========== DATASET SUMMARY ==========")

    print("Training:", x_train.shape)
    print("Testing:", x_test.shape)
    print("Validation:", x_val.shape)

    print("Classes:", len(classes))


    # ==========================================
    # MODEL INITIALIZATION
    # ==========================================

    model = MLP(
        input_dim=32 * 32 * 3,
        output_dim=len(classes),
        hidden_dims=(1024, 512, 256, 128),
        activation="relu",
        loss="cross_entropy",
        optimizer="adam",
        lr=0.01,
        metrics=["accuracy"],
        seed=43
    )

    # CUDA/hybrid kernels are float32-only: use float32 parameters and inputs
    # so the device-resident executor can run.
    model.astype(np.float32)


    # ==========================================
    # DEVICE SELECTION
    # ==========================================

    use_cuda = cuda_available()

    if use_cuda:
        model.to("cuda")
    else:
        model.to("cpu")

    summary = model.execution_summary()

    print("\n========== EXECUTION DEVICE ==========")

    print("CUDA available:", use_cuda)

    if use_cuda:
        info = cuda_status().get("info", {})
        print("GPU:", info.get("device_name"))
        print("Compute capability:", info.get("compute_capability"))

    print("Requested device:", model.device)
    print("Resolved backend:", summary["backend"])
    print("Parameter dtype:", model.parameters()[0].data.dtype)


    # ==========================================
    # TRAINING CONFIGURATION
    # ==========================================

    NUM_WORKERS = 8
    BATCH_SIZE = 128
    EPOCHS = 10

    print("\n========== TRAINING ==========")

    if use_cuda:
        # The GPU parallelises internally; an 8-worker DataParallelRunner on a
        # single GPU would serialise on the device and multiply VRAM use.
        print("Mode: direct model.fit (GPU)")
    else:
        print("Mode: DataParallelRunner (CPU fallback)")
        print("Backend: Thread")
        print("Workers:", NUM_WORKERS)

    print("Batch size:", BATCH_SIZE)
    print("Epochs:", EPOCHS)


    # ==========================================
    # TRAINING
    # ==========================================

    if use_cuda:

        history = model.fit(
            x_train,
            y_train,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            verbose=1,
            log_every=1,
            seed=43
        )

    else:

        with DataParallelRunner(
            model=model,
            num_workers=NUM_WORKERS,
            backend="thread"
        ) as runner:

            history = runner.fit(
                x_train,
                y_train,
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                verbose=1,
                log_every=1,
                seed=43
            )


    # ==========================================
    # TEST EVALUATION
    # ==========================================

    print("\n========== TEST EVALUATION ==========")

    test_metrics = model.evaluate(
        x_test,
        y_test,
        batch_size=BATCH_SIZE,
        return_metrics=True
    )

    print("\nTest Metrics:")
    print(test_metrics)


    # ==========================================
    # VALIDATION EVALUATION
    # ==========================================

    print("\n========== VALIDATION EVALUATION ==========")

    val_metrics = model.evaluate(
        x_val,
        y_val,
        batch_size=BATCH_SIZE,
        return_metrics=True
    )

    print("\nValidation Metrics:")
    print(val_metrics)


    # ==========================================
    # TRAINING SUMMARY
    # ==========================================

    print("\n========== TRAINING SUMMARY ==========")

    print("Completed epochs:", len(history))

    if hasattr(history, "history"):
        print(
            "Training accuracy:",
            history.history.get("accuracy", [])
        )

        print(
            "Training loss:",
            history.history.get("loss", [])
        )

    print("\nTraining completed successfully.")


if __name__ == "__main__":
    main()

# Data Pipeline

`numpyforge.data` provides map-style datasets, a mini-batch `DataLoader`,
preprocessing transformers, splitting utilities and image augmentations. All
of it operates on in-memory NumPy arrays.

```python
import numpy as np
import numpyforge as nf
from numpyforge.data import (
    ArrayDataset, Subset, CSVDataset, load_csv, DataLoader,
    StandardScaler, MinMaxScaler, Normalizer, LabelEncoder, OneHotEncoder,
    train_test_split, compute_class_weights,
    random_horizontal_flip, random_translate, gaussian_noise, mixup, augment_batch,
)
```

## Datasets

```python
ds = ArrayDataset(X, y)              # y optional; X, y share the first axis
len(ds)                              # number of samples
ds[0]                                # (x0, y0) or x0
ds[np.array([0, 2, 5])]              # fancy-indexed batch
```

`ArrayDataset.split(test_size=0.2, val_size=None, shuffle=True, stratify=None,
seed=None)` returns `[train, test]` or `[train, val, test]` `ArrayDataset`s
(`stratify=True` uses `y`).

```python
sub = Subset(ds, indices)            # view restricted to integer indices or a bool mask
```

`load_csv(path, target_column=-1, feature_columns=None, delimiter=",",
has_header=True, categorical_target=None, dtype=np.float64)` returns
`(X, y, feature_names, target_classes)`:

- `X` is `(n, d)` float64; `y` is int64 (categorical) or float64 (numeric).
- `categorical_target=None` (default) auto-detects: non-numeric targets become
  integer class labels sorted alphabetically; numeric targets stay floats.
  `True` always label-encodes; `False` requires numeric.
- `target_column`/`feature_columns` accept negative indices or header names.

`CSVDataset(path, target_column=-1, feature_columns=None, delimiter=",",
has_header=True, categorical_target=None)` wraps `load_csv` in an
`ArrayDataset`, exposing `feature_names`, `target_classes` and `path`.

## `DataLoader`

```python
loader = DataLoader(ds, batch_size=32, shuffle=True, drop_last=False,
                    seed=0, collate_fn=None)
for xb, yb in loader:
    ...
```

- Accepts a `Dataset`, an `(X, y)` tuple, or an ndarray (wrapped in
  `ArrayDataset`).
- `shuffle=True` reshuffles at the start of every epoch using a loader-owned
  RNG (seeded via `seed`).
- `drop_last=True` drops the final incomplete batch.
- `collate_fn` receives the list of samples and returns the batch; otherwise
  `ArrayDataset` batches are gathered directly and generic datasets are stacked.

Note: `Model.fit` takes arrays directly and does its own batching, so
`DataLoader` is for manual iteration loops.

## Splitting

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, val_size=None, shuffle=True, stratify=None, seed=0,
)
```

`train_test_split(*arrays, test_size=0.2, val_size=None, shuffle=True,
stratify=None, seed=None)` splits one or more arrays and returns them in the
order `[train, (val,) test]` per array. `test_size`/`val_size` may be fractions
in `(0, 1)` or absolute counts; `stratify` accepts class labels to preserve
class proportions (largest-remainder allocation). With two arrays you get
`[X_train, X_test, y_train, y_test]` (and analogously with validation).

## Preprocessing

```python
scaler = StandardScaler(with_mean=True, with_std=True).fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)
X_orig = scaler.inverse_transform(X_train_s)
```

- `StandardScaler` — zero mean / unit variance; zero-variance features use
  scale 1. Has `state_dict()`/`load_state_dict()`.
- `MinMaxScaler(feature_range=(0.0, 1.0))` — per-feature min/max scaling.
- `Normalizer(norm="l2")` — row-wise normalization (`"l1"`, `"l2"` or `"max"`).
- `LabelEncoder()` — maps labels to integer codes in sorted order.
- `OneHotEncoder(num_classes=None)` — one-hot encodes integer labels.
- `compute_class_weights(y, num_classes=None, normalize=True)` — balanced
  weights `n_samples / (n_classes * class_count)` for `CrossEntropy`.

All scalers/encoders implement `fit`, `transform`, `fit_transform` and (where
meaningful) `inverse_transform`; they validate shapes and raise clear errors
before mutating state.

## Augmentations (NHWC images)

```python
rng = np.random.default_rng(0)
imgs, labels = augment_batch(
    images, labels, horizontal_flip=0.5, max_shift=2, noise_std=0.05, rng=rng,
)
```

- `random_horizontal_flip(images, labels=None, p=0.5, rng=None)` — flips each
  image independently with probability `p`.
- `random_translate(images, labels=None, max_shift=2, rng=None)` — random
  integer shift in `[-max_shift, max_shift]` with zero fill.
- `gaussian_noise(images, labels=None, std=0.01, rng=None)` — additive
  zero-mean Gaussian noise.
- `mixup(x, y, alpha=0.2, num_classes=None, rng=None)` — returns
  `(mixed_x, mixed_y)` with soft targets; integer labels are one-hot encoded.
- `augment_batch(images, labels=None, horizontal_flip=0.0, max_shift=0,
  noise_std=0.0, rng=None)` — applies flip, translate and noise in sequence.

All helpers accept an explicit `rng` for reproducibility; when omitted they use
the process-wide NumPyForge generator (`nf.get_global_rng()`).

## See also

- [Training Guide](TRAINING_GUIDE.md)
- [CNN Guide](CNN_GUIDE.md)
- [Checkpoints and Serialization](CHECKPOINTS_AND_SERIALIZATION.md)
- [User guides](guides.md)

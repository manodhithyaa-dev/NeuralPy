# CNN Guide

Convolutional layers and architectures in NumPyForge use a **channels-last
(NHWC)** layout: inputs are `(N, H, W, C)`. Convolution is implemented with
`im2col`, which materializes patches and is memory-heavy for large feature maps
but simple and exact.

See also: [Layers](LAYERS.md), [Data Pipeline](DATA_PIPELINE.md),
[Training Guide](TRAINING_GUIDE.md), [VAE Guide](VAE_GUIDE.md),
[Backpropagation](BACKPROPAGATION.md), [Optimization](OPTIMIZERS.md).

## `Conv2D`

```python
Conv2D(in_channels, out_channels, kernel_size=3, stride=1, padding=0,
       dilation=1, groups=1, use_bias=True, init="he", rng=None, seed=None)
```

- Input must be 4-D `(N, H, W, C)` with `C == in_channels`; non-floating inputs
  are cast to float64.
- `kernel_size` accepts an int or a pair `(kh, kw)`; `stride`, `padding` and
  `dilation` are **single square ints**.
- Weight shape is `(kh, kw, in_channels // groups, out_channels)`; bias shape
  is `(out_channels,)` when `use_bias=True`.
- `groups` must divide both `in_channels` and `out_channels`.
- Output spatial size is
  `(size + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1` per axis
  (see `conv_output_size`); a kernel that does not fit raises `ValueError`.
- `forward(x, training=None)` ignores `training` for the convolution itself;
  `backward(grad)` accumulates into `W.grad`/`b.grad` and returns `dx`.
- `get_config()` stores `kernel_size` as a two-element list.

```python
import numpy as np
import numpyforge as nf

x = np.random.default_rng(0).normal(size=(2, 8, 8, 3))
conv = nf.Conv2D(3, 8, kernel_size=3, padding=1, seed=0)
y = conv(x)
print(y.shape)          # (2, 8, 8, 8)
print(conv.W.data.shape)  # (3, 3, 3, 8)
```

### Padding and "same" output size

`Conv2D.padding` is an integer amount added on **both** sides of each spatial
axis. There is no string `"same"` argument. The built-in CNN architectures
obtain `"same"` padding for odd kernels by passing `padding=kernel_size // 2`:

- `BasicCNN`, `DeepCNN`, `CNNClassifier` require an **odd** `kernel_size`
  (even values raise `ValueError`) and use `padding=kernel_size // 2` with
  stride 1, so spatial size changes only through pooling.
- `ResidualConvBlock` and `ResNetCNN` likewise use `kernel_size // 2` padding
  with odd kernels.

## Pooling and flattening

```python
MaxPool2D(pool_size=2, stride=None, padding=0)
AvgPool2D(pool_size=2, stride=None, padding=0)
GlobalAveragePooling2D()
Flatten(start_dim=1)
```

- `pool_size`, `stride` and `padding` accept an int or a pair. `stride`
  defaults to `pool_size`.
- Output spatial size is `(size + 2 * padding - pool) // stride + 1` per axis;
  a non-positive result raises `ValueError`.
- `MaxPool2D` pads with `-inf`; ties send the gradient to the first maximum.
- `AvgPool2D` excludes padded positions from the average (it counts only valid
  positions).
- `GlobalAveragePooling2D` averages spatial axes: `(N, H, W, C) -> (N, C)`.
- `Flatten(start_dim=1)` flattens all axes from `start_dim` onward while keeping
  the batch axis.

## High-level CNN architectures

| Class | Defaults (selection) | Notes |
| --- | --- | --- |
| `BasicCNN` | `input_shape=(28, 28, 1)`, `num_classes=10`, `conv_channels=(16, 32)`, `kernel_size=3`, `pool_size=2`, `hidden_dims=(64,)`, `activation="relu"`, `dropout=0.0`, `use_batchnorm=False`, `init="he"` | Default loss is `"mse"`. Trunk: repeated `Conv2D -> [BatchNorm] -> activation -> MaxPool2D`, then `Flatten`, dense hidden layers, linear output logits. |
| `DeepCNN` | `conv_channels=(32, 64, 128)`, `hidden_dims=(128,)`, `dropout=0.2`, `use_batchnorm=True` | Subclass of `BasicCNN`. |
| `CNNClassifier` | same shape defaults as `BasicCNN`, `use_batchnorm=True`, default loss `"cross_entropy"` | Adds `predict_classes(x, batch_size=None)` (argmax of logits). |
| `ResNetCNN` | `channels=(16, 16, 32, 32)`, `blocks_per_stage=1`, `kernel_size=3`, `downsample=True`, `use_batchnorm=True`, `hidden_dims=(64,)` | Stem `Conv(pad) -> [BN] -> activation`, residual stages of `ResidualConvBlock`, `Flatten`, dense head; default loss `"mse"`. |
| `ResidualConvBlock` | `in_channels, out_channels, kernel_size=3, stride=1, activation="relu", use_batchnorm=True` | Main path `Conv -> [BN] -> activation -> Conv -> [BN]`; output is `relu(main(x) + shortcut(x))`; 1x1 projection shortcut (`[+ BN]`) when shape or stride changes. |

All of `BasicCNN`, `DeepCNN`, `CNNClassifier` and `ResNetCNN` accept
`loss`, `optimizer`, `lr=1e-3`, `l1`, `l2`, `metrics`, `seed`, `name` and
compile themselves with `Adam(lr=lr)` and their `default_loss` when loss is
omitted. They validate that every batch has exactly `input_shape` (the
per-sample `(H, W, C)` shape); pass `loss="cross_entropy"` (or use
`CNNClassifier`) for classification labels. In the conv trunk, `use_batchnorm`
sets `Conv2D(use_bias=False)` and inserts `BatchNorm(out_channels)` before the
activation. Pooling reduces `H` and `W` by integer division by `pool_size`.
`ResNetCNN` uses stride 2 between stages when the channel width changes and
`downsample=True`.

```python
import numpy as np
import numpyforge as nf

rng = np.random.default_rng(0)
X = rng.normal(size=(32, 8, 8, 1))
y = rng.integers(0, 3, size=32)

model = nf.CNNClassifier(
    input_shape=(8, 8, 1), num_classes=3,
    conv_channels=(8, 16), kernel_size=3, pool_size=2,
    hidden_dims=(16,), lr=1e-2, seed=0,
)
history = model.fit(X, y, epochs=3, batch_size=8, verbose=0, seed=1)
preds = model.predict_classes(X[:4])
print(preds.shape)      # (4,)
```

## Image augmentation

`numpyforge.data` provides channels-last NHWC helpers for 4-D float batches:
`random_horizontal_flip`, `random_translate`, `gaussian_noise`, `mixup` and
`augment_batch` (flip then translate then noise). They accept an optional
`rng=np.random.default_rng(seed)`; see [Data Pipeline](DATA_PIPELINE.md).

## Limitations

- Channels-last only; NCHW tensors are rejected.
- `Conv2D` supports square `stride`, `padding` and `dilation` only.
- `im2col` copies patches: activation memory grows with
  `N * out_H * out_W * kh * kw * C`; large images/batches can consume
  significant memory.
- `MaxPool2D`/`AvgPool2D`/`Conv2D` cache forward state on `self`, so layer
  instances are not safe for concurrent use from multiple threads.
- `BasicCNN`/`DeepCNN`/`ResNetCNN` default to MSE loss; classification
  accuracy is only tracked automatically for cross-entropy losses.
- `CNNMoE` combines the CNN trunk with a sparse `MoELayer`; see
  [MoE Guide](MOE_GUIDE.md).

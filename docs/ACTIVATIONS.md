# Activations

Activations are element-wise `Layer` objects (except `Softmax`, which reduces
over an axis). Each stores whatever it needs during `forward` and applies the
matching derivative in `backward`. They are also selectable by name through
`get_activation(spec)`.

See also: [Layers](LAYERS.md), [Mathematical Foundations](MATHEMATICAL_FOUNDATIONS.md),
[Backpropagation](BACKPROPAGATION.md), [Loss Functions](LOSS_FUNCTIONS.md).

## ReLU

```python
ReLU()
```

$$ f(z) = \max(0, z), \qquad f'(z) = \mathbb{1}[z > 0]. $$

`forward` stores the boolean mask `z > 0`; `backward` returns `grad * mask`.
The derivative is undefined at exactly `z = 0`; NeuralPy treats it as `0`
(the mask is strict `>`).

```python
import numpy as np, neuralpy as nf
relu = nf.ReLU()
out = relu(np.array([-1.0, 0.0, 2.0]))
print(out)   # [0. 0. 2.]
```

## LeakyReLU

```python
LeakyReLU(alpha=0.01)
```

$$ f(z) = \begin{cases} z & z > 0 \\ \alpha z & z \le 0 \end{cases}, \qquad
   f'(z) = \begin{cases} 1 & z > 0 \\ \alpha & z \le 0 \end{cases}. $$

`alpha` must be finite. `forward` stores the slope array used by `backward`.

## Sigmoid

```python
Sigmoid()
```

$$ \sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \sigma'(z) = \sigma(z)\,(1 - \sigma(z)). $$

The forward uses the overflow-safe `sigmoid` helper from
`neuralpy/core/operations.py`, which splits at `z = 0`. `backward` reads
the cached output: `grad * out * (1 - out)`.

Use `Sigmoid` for binary outputs **without** `BinaryCrossEntropy`, which
already applies the sigmoid internally from logits.

## Tanh

```python
Tanh()
```

$$ f(z) = \tanh(z), \qquad f'(z) = 1 - \tanh^2(z). $$

`backward` uses the cached output: `grad * (1 - out ** 2)`.

## Softmax

```python
Softmax(axis=-1)
```

$$ \text{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}. $$

Reduces over `axis` (default the last). The forward calls the numerically
stable `softmax` helper (subtract the row max; all-`-inf` rows become zeros,
while rows containing `NaN` or `+inf` yield `NaN`). Floating-point dtype is
preserved (`float32`/`float64`); extreme finite spreads saturate to `0`
without overflow warnings.
The backward is the softmax Jacobian–vector product:

$$ \frac{\partial L}{\partial z} = p \odot \left( g - \sum_j g_j p_j \right). $$

> **Important:** `CrossEntropy` expects **raw logits** and computes the
> softmax itself. Do not place a `Softmax` layer before it.

## GELU

```python
GELU()
```

Gaussian Error Linear Unit, using the tanh approximation:

$$ f(z) = \tfrac12 z \left(1 + \tanh\!\big(u(z)\big)\right), \qquad
   u(z) = \sqrt{\tfrac{2}{\pi}}\left(z + 0.044715\,z^3\right). $$

The constants `_C = sqrt(2/pi)` and `_A = 0.044715` are class attributes.
The backward implements the exact derivative of this approximation:

$$ f'(z) = \tfrac12(1 + \tanh u) + \tfrac12 z\,(1 - \tanh^2 u)\,\frac{du}{dz}, \qquad
   \frac{du}{dz} = \sqrt{\tfrac{2}{\pi}}\,(1 + 3\cdot 0.044715\,z^2). $$

## Identity

```python
Identity()
```

No-op activation (linear output). `forward` returns the float input,
`backward` returns the gradient unchanged. Useful as a linear output
activation.

## Selecting activations by name

```python
get_activation(spec)
```

Resolves `None`/`"linear"`/`"none"` to `None`, a string to a layer instance,
or passes through an already-constructed `Layer`. Recognized names:

| Name | Layer |
| --- | --- |
| `"relu"` | `ReLU()` |
| `"leaky_relu"` | `LeakyReLU(0.01)` |
| `"sigmoid"` | `Sigmoid()` |
| `"tanh"` | `Tanh()` |
| `"softmax"` | `Softmax()` |
| `"gelu"` | `GELU()` |
| `"linear"`, `"identity"` | `Identity()` |
| `"none"` | `None` |

Names are normalized (lower-cased, `-`/spaces become `_`). Unknown names
raise `ValueError`.

```python
import numpy as np, neuralpy as nf
act = nf.get_activation("gelu")
print(act(np.array([0.0, 1.0, -1.0])).round(3))
```

## Notes

- All activations cast integer input to `float64`; object dtype is rejected.
- `ReLU`, `Sigmoid`, `Tanh`, `GELU`, `Identity` take no constructor
  arguments; `LeakyReLU` takes `alpha`; `Softmax` takes `axis`.
- Because there is no autograd, each activation's derivative is written out
  by hand and checked numerically (see [Backpropagation](BACKPROPAGATION.md)).

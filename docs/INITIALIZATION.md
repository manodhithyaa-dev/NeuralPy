# Weight Initialization

Weight initialization determines the starting point of training. NumPyForge
provides the standard schemes in `numpyforge/core/initialization.py`. Every
function accepts an optional `numpy.random.Generator` so initialization is
deterministic and independent of NumPy's global state; `initialize_weights`
is the single entry point used by layers.

See also: [Layers](LAYERS.md), [Neural Networks](NEURAL_NETWORKS.md),
[Regularization](REGULARIZATION.md), [Mathematical Foundations](MATHEMATICAL_FOUNDATIONS.md).

## Fan computation

```python
compute_fans(shape, fan_in=None, fan_out=None) -> (fan_in, fan_out)
```

- 1-D shape `(n,)` -> `(n, n)`.
- 2-D shape `(rows, cols)` -> `(rows, cols)` (dense kernel `(fan_in, fan_out)`).
- Conv shape `(ndim >= 3)`, channels-last `(kh, kw, in/groups, out)`:
  `fan_in = prod(shape[:-1])` and
  `fan_out = fan_in * out_channels / in_channels_per_group`.

Explicit `fan_in`/`fan_out` override the inference. `Conv2D` passes
`fan_in = kh*kw*cpg` and `fan_out = kh*kw*opg`.

## Initializers

Let `gain` be a scalar multiplier (default `1.0`).

| Function | Distribution | Scale |
| --- | --- | --- |
| `xavier_normal` / `glorot` | Normal | $\text{std} = g\sqrt{2/(f_{in}+f_{out})}$ |
| `xavier_uniform` | Uniform | $\text{limit} = g\sqrt{6/(f_{in}+f_{out})}$ |
| `he_normal` / `kaiming` | Normal | $\text{std} = g\sqrt{2/f_{in}}$ |
| `he_uniform` | Uniform | $\text{limit} = g\sqrt{6/f_{in}}$ |
| `lecun_normal` | Normal | $\text{std} = g\sqrt{1/f_{in}}$ |
| `lecun_uniform` | Uniform | $\text{limit} = g\sqrt{3/f_{in}}$ |
| `orthogonal` | QR of a Gaussian matrix | scaled by `gain` |
| `zeros` | constant `0` | — |
| `ones` | constant `1` | — |
| `constant` | constant `value` (default `0.0`) | — |
| `normal` | Normal | `mean=0.0`, `std=0.01*gain` |
| `uniform` | Uniform | `limit=0.05*gain` |

Signatures:

```python
xavier_normal(shape, rng=None, fan_in=None, fan_out=None, gain=1.0)
xavier_uniform(shape, rng=None, fan_in=None, fan_out=None, gain=1.0)
he_normal(shape, rng=None, fan_in=None, fan_out=None, gain=1.0)
he_uniform(shape, rng=None, fan_in=None, fan_out=None, gain=1.0)
lecun_normal(shape, rng=None, fan_in=None, fan_out=None, gain=1.0)
lecun_uniform(shape, rng=None, fan_in=None, fan_out=None, gain=1.0)
orthogonal(shape, rng=None, gain=1.0, fan_in=None, fan_out=None)
zeros(shape, rng=None, fan_in=None, fan_out=None, gain=1.0)
ones(shape, rng=None, fan_in=None, fan_out=None, gain=1.0)
constant(shape, value=0.0, rng=None, fan_in=None, fan_out=None, gain=1.0)
normal(shape, rng=None, std=0.01, mean=0.0, gain=1.0, fan_in=None, fan_out=None)
uniform(shape, rng=None, limit=0.05, gain=1.0, fan_in=None, fan_out=None)
```

### Orthogonal

`orthogonal` treats the first axis as the "neuron" axis and flattens the
rest. It draws a Gaussian matrix, transposes if `rows < cols`, computes a QR
decomposition, and fixes the sign of each column using the diagonal of `R`
(Saxe et al., 2014). Requires at least 2 dimensions.

## The entry point

```python
initialize_weights(shape, init="he", rng=None, fan_in=None, fan_out=None,
                   gain=1.0, scale=None, value=None)
```

- `init` is resolved through `resolve_init_name` (case-insensitive, `-` and
  spaces become `_`).
- `scale` sets the standard deviation for `normal` (default `0.01`) or the
  half-width for `uniform` (default `0.05`).
- `value` sets the fill value for `constant` (default `0.0`).

```python
import numpy as np, numpyforge as nf
rng = np.random.default_rng(0)
w = nf.initialize_weights((4, 3), init="he", rng=rng)
print(w.shape, round(float(w.std()), 4))
```

## Aliases and names

`resolve_init_name(init)` maps accepted spellings to canonical names.
`KNOWN_INITS` lists every accepted string. Common aliases:

| Alias | Canonical |
| --- | --- |
| `he`, `kaiming`, `kaiming_normal` | `he_normal` |
| `kaiming_uniform` | `he_uniform` |
| `xavier`, `glorot`, `glorot_normal` | `xavier_normal` |
| `glorot_uniform` | `xavier_uniform` |
| `lecun` | `lecun_normal` |
| `zero` | `zeros` |
| `one` | `ones` |
| `const` | `constant` |
| `gaussian` | `normal` |

Unknown names raise `ValueError` listing the supported options.

## Using initializers in layers

`Dense`, `Conv2D`, `Embedding` and `ResidualMLPBlock` accept an `init`
argument and forward `gain`, `init_scale`/`scale` and `init_value`/`value`:

```python
import numpyforge as nf
d = nf.Dense(8, 4, init="xavier", gain=1.0)
e = nf.Embedding(100, 16, init="normal", init_scale=0.02)
```

`Dense` defaults to `init="he"`; `Embedding` defaults to `init="normal"` with
`init_scale=0.01`; `MultiHeadAttention` projections use `init="xavier"`.

## Reproducibility

Pass `rng=` (a `numpy.random.Generator`) or `seed=` (an int) to a layer, or
call `numpyforge.set_seed(seed)` before building a model. `Module.seed(seed)`
seeds a module and all its submodules deterministically. See
[Neural Networks](NEURAL_NETWORKS.md).

## Honest limitations

- `zeros`/`ones`/`constant` produce symmetric weights; they are intended for
  biases and special cases, not hidden layers (symmetry cannot be broken by
  gradient descent alone).
- `normal`/`uniform` use fixed default scales (`0.01`/`0.05`) that are not
  adapted to layer size; prefer `he`/`xavier`/`lecun` for hidden layers.
- Initialization is a one-time operation at construction; NumPyForge does not
  re-initialize layers later.

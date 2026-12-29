# Numerical Stability

NeuralPy is a pure-NumPy framework with hand-written forward and backward
passes. This document describes the numerical-stability measures that are
actually implemented in the source and the limits of those guarantees. Every
claim below is grounded in code under `neuralpy/`.

## 1. Activations and probability transforms

### `sigmoid` — overflow-safe
`neuralpy/core/operations.py` implements the logistic function in two
branches:

* `x >= 0` → `1 / (1 + exp(-x))`
* `x < 0`  → `exp(x) / (1 + exp(x))`

`exp` is never evaluated on a large positive argument, so `sigmoid(±1000)` is
finite and does not overflow.

### `softmax` — max-shifted, all-`-inf` safe, NaN-propagating
`softmax(x, axis)` subtracts the row maximum before exponentiating. The shift
is guarded:

```python
poison = np.any(np.isnan(x) | np.isposinf(x), axis=axis, keepdims=True)
safe_x = np.where(poison, np.zeros_like(x), x)
row_max = np.max(safe_x, axis=axis, keepdims=True)
safe_max = np.where(np.isfinite(row_max), row_max, np.zeros_like(row_max))
with np.errstate(over="ignore"):
    shifted = safe_x - safe_max
e = np.exp(shifted)
denom = np.sum(e, axis=axis, keepdims=True)
out = np.divide(e, denom, out=np.zeros_like(e), where=denom > 0)
return np.where(poison, np.array(np.nan, dtype=out.dtype), out)
```

A row whose maximum is `-inf` (every entry is `-inf`) uses a shift of `0`, so
`exp(-inf) == 0`, the denominator is `0`, and the `where=` guard returns an
all-zero row instead of `NaN`. This is the fix for **BUG-005** in
`audit/BUG_AUDIT_REPORT.md`. A row containing `NaN` or `+inf` propagates
`NaN` to the whole row (without emitting a `RuntimeWarning`), consistent with
the framework-wide NaN-propagation contract. Floating-point inputs preserve
their dtype (`float32` stays `float32`, `float64` stays `float64`);
non-floating inputs are cast to `float64`. Extremely wide finite rows (for
example `[[3e38, -3e38, 0]]` in `float32` or `[[1e308, -1e308, 0]]` in
`float64`) saturate the overflowed shift to `-inf` (probability `0`) without
emitting an overflow `RuntimeWarning`.

### `log_softmax` — all-`-inf` returns `-inf`
The same guarded shift is used; `np.where(denom > 0, out, -np.inf)` returns
`-inf` (not `NaN`) for a fully masked row, while rows containing `NaN` or
`+inf` propagate `NaN` to the whole row. Dtype and extreme-value behaviour
match `softmax`; a shifted difference larger than the dtype range saturates
to `-inf` without a warning.

## 2. Losses

### `CrossEntropy`
`neuralpy/losses/classification.py` computes `log_p = log_softmax(z, axis=1)`
and `per_sample = -sum(targets * log_p)`. Working in log space avoids
overflow/underflow for extreme logits. The gradient is
`(probs - targets) * weights / denom`. Class weights, label smoothing and
`ignore_index` are validated; an ignored label outside `[0, num_classes)` is
masked before it is used to index `class_weights`.

### `BinaryCrossEntropy`
Uses the stable form `np.logaddexp(0.0, z) - t * z`, equivalent to
`-t·log σ(z) - (1-t)·log(1-σ(z))` but without evaluating `log(0)`. Gradient
`(sigmoid(z) - t) / z.size`.

## 3. Normalization

### `BatchNorm`
`std = np.sqrt(var + self.eps)` with default `eps = 1e-5`. Running statistics
use the biased batch variance (`ddof=0`). A single-sample batch yields variance
`0` and remains finite through `eps`. `neuralpy/layers/batchnorm.py`.

### `LayerNorm`
`inv_std = 1.0 / np.sqrt(var + self.eps)` with default `eps = 1e-5`.
`neuralpy/layers/layernorm.py`.

## 4. Quantization

`neuralpy/utils/quantization.py` uses affine ranges:

* **Symmetric**: `amax = max|data|`, `scale = amax / qmax` (or `1.0` when
  `amax == 0`), `zero_point = 0`.
* **Asymmetric**: the range always includes zero
  (`vmin = min(min(data), 0)`, `vmax = max(max(data), 0)`),
  `scale = spread / qmax`, and `zero_point` is clipped to `[0, qmax]`.

Degenerate (all-zero) slices get `scale = 1.0` and `zero_point = 0` rather than
dividing by zero. Quantization is *fake* (see
[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)).

## 5. Other input guards

* `one_hot` validates that labels are integers in `[0, num_classes)`.
* `conv_output_size` raises a clear error when the kernel does not fit.
* `MoELayer.forward` rejects empty batches.
* `BatchNorm` / `LayerNorm` reject empty inputs.
* `CrossEntropy` / `BinaryCrossEntropy` reject empty batches.

## 6. What is NOT guaranteed

* **NaN propagates.** NaN inputs flow through the framework (including
  `softmax`/`log_softmax`, which propagate NaN across the affected row) and
  yield NaN outputs rather than being silently repaired; this is covered by
  `test_nan_input_propagates_without_crashing` in
  `tests/test_integration_remediation.py`.
* **No mixed precision.** Parameter arrays are stored as `float64` and
  `sigmoid` computes in at least `float64`, so parameterised layers promote
  `float32` activations to `float64`. Parameter-free transforms such as
  `ReLU`, `Tanh`, `softmax` and `log_softmax` preserve the input floating
  dtype (`float32` or `float64`); non-floating inputs are cast to `float64`.
* **All-`-inf` softmax is a convention**, not a probability distribution: it
  returns zeros (and `-inf` log-probabilities), which callers must interpret.
* **Extreme logits** through `softmax`/`log_softmax` (including the widest
  finite `float32`/`float64` rows) and `CrossEntropy`/`BinaryCrossEntropy`
  (`±1e6` and wider) are covered by `tests/test_final_remediation.py`; values
  outside the dtype range saturate to `0`/`-inf` as described above.

## 7. Evidence

* `audit/BUG_AUDIT_REPORT.md` — BUG-005 documents the original `NaN` defect and
  its resolution.
* `audit/evidence/gradient_verification.txt` — 49/49 finite-difference checks
  pass (max abs error ≤ ~9e-9) across every loss, layer and architecture.

## See also

* [GRADIENT_VALIDATION.md](GRADIENT_VALIDATION.md)
* [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)
* [REPRODUCIBILITY.md](REPRODUCIBILITY.md)
* [TEST_COVERAGE.md](TEST_COVERAGE.md)
* [COMPATIBILITY.md](COMPATIBILITY.md)
* [architecture.md](architecture.md) · [api_reference.md](api_reference.md)

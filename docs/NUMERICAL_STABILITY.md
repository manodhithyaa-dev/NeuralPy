# Numerical Stability

NumPyForge is a pure-NumPy framework with hand-written forward and backward
passes. This document describes the numerical-stability measures that are
actually implemented in the source and the limits of those guarantees. Every
claim below is grounded in code under `numpyforge/`.

## 1. Activations and probability transforms

### `sigmoid` — overflow-safe
`numpyforge/core/operations.py` implements the logistic function in two
branches:

* `x >= 0` → `1 / (1 + exp(-x))`
* `x < 0`  → `exp(x) / (1 + exp(x))`

`exp` is never evaluated on a large positive argument, so `sigmoid(±1000)` is
finite and does not overflow.

### `softmax` — max-shifted, all-`-inf` safe
`softmax(x, axis)` subtracts the row maximum before exponentiating. The shift
is guarded:

```python
row_max = np.max(x, axis=axis, keepdims=True)
safe_max = np.where(np.isfinite(row_max), row_max, np.zeros_like(row_max))
e = np.exp(x - safe_max)
denom = np.sum(e, axis=axis, keepdims=True)
return np.divide(e, denom, out=np.zeros_like(e), where=denom > 0)
```

A row whose maximum is `-inf` (every entry is `-inf`) uses a shift of `0`, so
`exp(-inf) == 0`, the denominator is `0`, and the `where=` guard returns an
all-zero row instead of `NaN`. This is the fix for **BUG-005** in
`audit/BUG_AUDIT_REPORT.md`.

### `log_softmax` — all-`-inf` returns `-inf`
The same guarded shift is used; `np.where(denom > 0, out, -np.inf)` returns
`-inf` (not `NaN`) for a fully masked row.

## 2. Losses

### `CrossEntropy`
`numpyforge/losses/classification.py` computes `log_p = log_softmax(z, axis=1)`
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
`0` and remains finite through `eps`. `numpyforge/layers/batchnorm.py`.

### `LayerNorm`
`inv_std = 1.0 / np.sqrt(var + self.eps)` with default `eps = 1e-5`.
`numpyforge/layers/layernorm.py`.

## 4. Quantization

`numpyforge/utils/quantization.py` uses affine ranges:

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

* **NaN propagates.** NaN inputs flow through the framework and yield NaN
  outputs rather than being silently repaired; this is covered by
  `test_nan_input_propagates_without_crashing` in
  `tests/test_integration_remediation.py`.
* **float32 is promoted to float64** in the compute paths (parameters are
  floating arrays, and most layers cast non-floating inputs to `float64`). The
  audit verified `float32` promotion; the suite does not specifically assert
  it. The framework does not do mixed precision.
* **All-`-inf` softmax is a convention**, not a probability distribution: it
  returns zeros (and `-inf` log-probabilities), which callers must interpret.
* **Extreme logits** (`±1e6`) through `CrossEntropy`/`BinaryCrossEntropy` were
  verified finite but not exhaustively.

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

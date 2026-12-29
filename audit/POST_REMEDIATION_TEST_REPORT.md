# NumPyForge — Post-Remediation Test Report

Date: 2026-12-29
Environment: Linux x86_64, 16 logical CPUs, OpenBLAS;
`.venv/bin/python` = **Python 3.14.4**, NumPy **2.5.5**, pytest **9.2.0**
(no other Python interpreter installed; PyTorch not installed).
Repository HEAD: `0b6085f` plus the preserved working-tree changes and this
remediation.

## 1. Summary

| Check | Result |
| --- | --- |
| Full test-suite | **787 passed, 0 failed** (~6 s) |
| Remediation regression tests | **47 passed** (pre-fix: 20 failed, 27 passed) |
| Integration/robustness tests | **20 passed** |
| `python -m compileall -q numpyforge` | OK |
| Example scripts | **8 / 8 exit 0** |
| Documentation links/fences | OK (see `DOCUMENTATION_REPORT.md`) |
| Wheel + sdist build | OK |
| Clean-venv wheel install / import / smoke test | OK |
| Benchmarks (`run_all.py`) | OK (in scratch copy) |
| PyTorch baseline | Skipped gracefully (PyTorch absent) |
| Python 3.9–3.13 runtime verification | **Not performed** (interpreter unavailable) |

## 2. Test suites

### Full suite

```bash
.venv/bin/python -m pytest -q
# 787 passed in 6.02s
```

Collection confirms 787 tests. This is the original 720 tests plus 47 new
remediation regression tests and 20 new integration tests.

### Remediation regression suite

```bash
.venv/bin/python -m pytest tests/test_remediation_regressions.py -q
# 47 passed in 0.14s
```

Coverage by defect (class → tests):

| Class | Bug | Tests |
| --- | --- | ---: |
| `TestBug001ExpertRngPropagation` | BUG-001 | 5 |
| `TestBug002ActivationAliasing` | BUG-002 | 4 |
| `TestBug003ResidualMLPBlockSerialization` | BUG-003 | 3 |
| `TestBug004HistoryAndCallbacks` | BUG-004 | 8 (parametrized) |
| `TestBug005SoftmaxAllNegInf` | BUG-005 | 4 |
| `TestBug006EvaluateIncludesRegularization` | BUG-006 | 3 |
| `TestBug007GradientCheckKink` | BUG-007 | 4 |
| `TestBug008SummarySharedParameters` | BUG-008 | 2 |
| `TestBug009OptimizerMemory` | BUG-009 | 7 (parametrized) |

### Pre-fix failure evidence

The remediation fixes were reverted in a scratch copy
(`/tmp/opencode/prerefix/numpyforge`) and the same regression suite was run
with the repository editable finder disabled (`python -S`, explicit `sys.path`
putting the pre-fix copy first):

```
20 failed, 27 passed, 1 warning in 0.25s
```

Failures occurred in **every one of the nine defect areas** (BUG-001: 4,
BUG-002: 3, BUG-003: 3, BUG-004: 3, BUG-005: 3, BUG-006: 1, BUG-007: 1,
BUG-008: 1, BUG-009: 1). The remaining 27 tests guard non-regression behaviour
or alternative configurations and pass in both states. The warning was the
pre-fix `RuntimeWarning: invalid value encountered in subtract` from
`softmax` on an all-`-inf` row (BUG-005).

### Integration / robustness suite

```bash
.venv/bin/python -m pytest tests/test_integration_remediation.py -q
# 20 passed in 0.30s
```

Covers: end-to-end sparse MoE training/backward reproducibility with dropout;
`validation_freq ∈ {1,2,4}` with `ModelCheckpoint`/`EarlyStopping`/`CSVLogger`;
save/load training continuation and pruned-model round-trip; concurrent
independent `MoELayer` instances; documented single-instance concurrency
limitation; thread-backend order preservation; process-pool worker exception
propagation; idempotent pool shutdown; `DataParallelRunner` worker error
propagation; NaN input propagation; extreme logits; empty-batch predict;
inference parallelism parity with extreme values.

### Existing test updates

Two tests in `tests/test_training.py` encoded the old ragged-history behaviour
(asserting `len(history["val_loss"]) == 2` for 4 epochs with
`validation_freq=2`, and counting keys directly). They were updated to assert
the corrected contract: all lists length 4 with `NaN` at skipped epochs, and
finite-entry counts for "actual validation epochs". See
`REMEDIATION_REPORT.md` BUG-004 for the rationale; no assertion was weakened.

## 3. Static / example checks

```bash
.venv/bin/python -m compileall -q numpyforge   # exit 0
for f in examples/*.py; do .venv/bin/python "$f"; done
```

All eight example scripts exited 0:
`autoencoder_vae.py`, `classification_mlp.py`, `cnn_demo.py`,
`iris_legacy.py`, `moe_demo.py`, `parallel_training.py`,
`pruning_quantization_profiling.py`, `regression_mlp.py`.

## 4. Packaging and installation

Final tree build:

```bash
.venv/bin/python -m build --outdir /tmp/opencode/dist_final
# Successfully built numpyforge-1.0.0.tar.gz and numpyforge-1.0.0-py3-none-any.whl
```

- Wheel: pure Python `py3-none-any`; 78 `numpyforge/*.py` files;
  `numpyforge/py.typed` present; `licenses/LICENSE` present; METADATA shows
  Name `numpyforge`, Version `1.0.0`, License-Expression `MIT`.
- Sdist: contains 39 `docs/*.md` files and 15 `tests/*.py` files in addition to
  the package, examples, benchmarks, legacy files, LICENSE, README,
  DEVELOPMENT_STATUS and pyproject.toml.
- Clean-venv install of the wheel (fresh venv, no editable finder, NumPy
  supplied offline from the repository venv):
  - `numpyforge.__version__ == "1.0.0"`,
  - imported from `cleanenv2/lib/python3.14/site-packages/numpyforge`,
  - `sys.meta_path` has no editable finder,
  - `py.typed` present,
  - trained a small `MLP` (`fit`/`predict`/`evaluate`/`summary`) successfully.

## 5. Benchmarks

`benchmarks/run_all.py` was executed from a scratch copy
(`/tmp/opencode/bench`) so the repository's recorded
`benchmarks/results/all_benchmarks.json` was not overwritten. It completed
successfully and wrote local results there. Sample observations:

- Parallel dispatch (`ThreadBackend`/`MultiprocessingBackend`) executed all
  configurations; process backends show per-task overhead at small task sizes.
- MoE dispatch benchmark (8 experts, 64→128→128→64, 256 tokens) reported
  sparse top-1 forward+backward ≈ 1.84 ms vs dense top-1 ≈ 7.69 ms and soft
  dense ≈ 7.53 ms.

`benchmarks/bench_pytorch_baseline.py` printed:

```
PyTorch is not installed in this environment; baseline skipped (no results written).
```

and exited 0. No PyTorch comparisons were fabricated; the repository's
existing PyTorch baseline results are unchanged historical data.

## 6. Compatibility matrix status

| Python | Locally executed | CI workflow defined |
| --- | --- | --- |
| 3.9 | No (not installed) | Yes (`.github/workflows/ci.yml`) |
| 3.10 | No | Yes |
| 3.11 | No | Yes |
| 3.12 | No | Yes |
| 3.13 | No | Yes |
| 3.14 | **Yes — 3.14.4** | Yes |

The package declares `requires-python = ">=3.9"` and NumPy `>=1.24` (tested
locally with 2.5.5). Claims about other versions are explicitly unverified.

## 7. Commands reproduced

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m pytest tests/test_remediation_regressions.py -q
.venv/bin/python -m pytest tests/test_integration_remediation.py -q
.venv/bin/python -m compileall -q numpyforge
.venv/bin/python -m build --outdir /tmp/opencode/dist_final
.venv/bin/python benchmarks/run_all.py          # optional, scratch copy used
.venv/bin/python benchmarks/bench_pytorch_baseline.py
.venv/bin/python /tmp/opencode/validate_docs.py
```

# NeuralPy (Pre-Rename NumPyForge) — Baseline Report

Date: 2026-12-29
Repository state: `main` at `1795753` (plus untracked
`audit/GITHUB_INITIALIZATION_REPORT.md`), **before any rebranding edit**.
Environment: Linux x86_64 (16 logical CPUs), Python **3.14.4**, NumPy
**2.5.5**, pytest **9.2.0**, build **1.6.1**; no PyTorch; only this Python
interpreter available.

All baseline artifacts were written outside the repository under
`/tmp/opencode/neuralpy_baseline/`.

---

## 1. Summary

| Check | Result |
| --- | --- |
| Full test suite | **787 passed, 0 failed, 0 skipped, 0 xfailed, 0 errors** |
| Full-suite wall time | 6.15 s pytest (`wall_seconds=6.50`) |
| Test files | 15 (`tests/conftest.py` + 14 test modules) |
| Public import check | OK — `import numpyforge`, `__version__ == "1.0.0"` |
| Public API exports | 249 names, all importable; all 11 subpackage exports present at top level |
| `compileall numpyforge` | exit 0 |
| Examples | **8 / 8 exit 0** |
| Benchmark suite (`run_all.py`, scratch copy) | exit 0, 10.18 s |
| PyTorch baseline | exit 0, skipped gracefully (PyTorch not installed) |
| Deterministic behavioural probe | OK (training, gradients, MoE, serialization, parallel, memory) |
| Existing failures | **None** |

No pre-existing test failures were observed.

---

## 2. Test suite baseline

Command:

```bash
.venv/bin/python -m pytest -q --junitxml=/tmp/opencode/neuralpy_baseline/pytest.xml
```

Result: `787 passed in 6.15s`, exit 0. JUnit XML reports `tests=787,
failures=0, errors=0, skipped=0, time=6.149`; all 787 cases passed.

Per-file breakdown (`pytest <file> -q`):

| Test file | Result | Time |
| --- | --- | ---: |
| `tests/test_architectures.py` | 96 passed | 1.78 s |
| `tests/test_audit_regressions.py` | 233 passed | 0.17 s |
| `tests/test_core.py` | 65 passed | 0.43 s |
| `tests/test_data.py` | 22 passed | 0.05 s |
| `tests/test_integration_remediation.py` | 20 passed | 0.28 s |
| `tests/test_layers.py` | 72 passed | 0.07 s |
| `tests/test_losses_optimizers.py` | 30 passed | 0.05 s |
| `tests/test_moe.py` | 42 passed | 1.18 s |
| `tests/test_packaging.py` | 23 passed | 0.06 s |
| `tests/test_parallel.py` | 37 passed | 1.86 s |
| `tests/test_profiling.py` | 17 passed | 0.05 s |
| `tests/test_remediation_regressions.py` | 47 passed | 0.12 s |
| `tests/test_training.py` | 40 passed | 0.11 s |
| `tests/test_utils.py` | 43 passed | 0.09 s |

Required coverage areas are all executed in this 787-test suite:

- serialization/deserialization: `test_core.py`, `test_training.py`,
  `test_packaging.py`, `test_audit_regressions.py`,
  `test_integration_remediation.py`;
- numerical correctness/gradients/losses/optimizers/schedulers:
  `test_core.py`, `test_layers.py`, `test_losses_optimizers.py`,
  `test_utils.py`, `test_training.py`, `test_audit_regressions.py`;
- training/inference/callbacks/checkpointing: `test_training.py`,
  `test_audit_regressions.py`, `test_integration_remediation.py`;
- MoE: `test_moe.py`, `test_architectures.py`,
  `test_integration_remediation.py`;
- parallel processing: `test_parallel.py`,
  `test_integration_remediation.py`;
- data pipeline: `test_data.py`;
- profiling/utilities: `test_profiling.py`, `test_utils.py`;
- architectures (MLP/CNN/ResNet/autoencoder/VAE/MoE): `test_architectures.py`;
- packaging/public API: `test_packaging.py`.

---

## 3. Compilation and public import checks

```bash
.venv/bin/python -m compileall -q numpyforge   # exit 0
```

Public import output:

```
import numpyforge OK 1.0.0
all count 249
core OK 42 all top-level: True
layers OK 23 all top-level: True
losses OK 15 all top-level: True
optimizers OK 12 all top-level: True
architectures OK 26 all top-level: True
moe OK 29 all top-level: True
training OK 31 all top-level: True
data OK 18 all top-level: True
parallel OK 10 all top-level: True
profiling OK 18 all top-level: True
utils OK 24 all top-level: True
top-level missing: []
```

---

## 4. Example execution baseline

All scripts executed with `.venv/bin/python examples/<name>.py`:

| Script | Exit | Representative final output |
| --- | ---: | --- |
| `autoencoder_vae.py` | 0 | VAE test ELBO loss `0.17337`, samples shape `(4, 8)` |
| `classification_mlp.py` | 0 | Total/trainable params `931`, accuracy on test split |
| `cnn_demo.py` | 0 | Test metrics `loss=0.0001, accuracy=1.0` |
| `iris_legacy.py` | 0 | Logits match legacy `max |numpyforge - legacy| = 0.000e+00` |
| `moe_demo.py` | 0 | Standalone MoE output shape `(120, 8)`, routing counts `[19 40 61]` |
| `parallel_training.py` | 0 | All parallel runs matched reference, `max|dPred|=0.00e+00` |
| `pruning_quantization_profiling.py` | 0 | Profiling table / pruned/quantized model report |
| `regression_mlp.py` | 0 | 5-epoch regression history written/summarised |

---

## 5. Deterministic numerical / functional probe baseline

Script: `/tmp/opencode/neuralpy_probe.py --package numpyforge` (identical
script is reused post-rename with `--package neuralpy`). Seeds and inputs are
fixed.

### Core metrics

| Metric | Baseline value |
| --- | --- |
| Model initial prediction MSE loss (`loss_before`) | `4.113968510548666` |
| After 5 epochs (Adam, lr=0.01, seed=42) (`loss_after`) | `2.2578957456114046` |
| Training loss history | `[3.994682711821237, 3.574690629448313, 3.152757205786945, 2.815046270266743, 2.444455957268951]` |
| Epochs | `[1, 2, 3, 4, 5]` |
| Gradient check (`grad_check_model`, ReLU MLP) | passed `True`, 26 checked, max abs `6.6798e-10`, max rel `2.3222e-08`, non-smooth `0` |
| StepLR lr sequence (initial 0.2, step 2, gamma 0.5) | `[0.2, 0.2, 0.1, 0.1, 0.05, 0.05]` |
| MoE seeded dropout reproducibility | `True` (two identically seeded layers produce exact equal outputs) |
| MoE auxiliary loss | `0.009933543556291424` |
| DataLoader batches (`batch_size=10`, 32 samples) | `4` |
| Serialization metadata formats | model `"numpyforge"`, checkpoint `"numpyforge.checkpoint"` |
| Checkpoint restore epoch / extra | `3` / `{"probe": true}` |
| Memory estimate (`estimate_training_memory`) | total `1856` bytes: params `464`, grads `464`, optimizer `928`, buffers `0`, source `"actual"` |
| Parallel backends (`Sequential`, `Thread`, 2 workers) | `[1, 4, 9, 16]`; empty `[]`; closed backend raises `RuntimeError` |

Arrays saved for exact pre/post comparison in
`/tmp/opencode/neuralpy_baseline/probe/arrays.npz`: predictions before/after
training, full trained model state, SGD state, MoE outputs/routing counts,
scaler/split/loader outputs, restored-model and checkpoint-restored
predictions, performance probe prediction.

### Performance probe baseline

Workload: `Sequential(Dense(8,16), ReLU, Dense(16,2))`, Adam lr 0.005,
256 samples, 120 epochs, batch 16, seed 7 (5 repetitions); inference 2048×8
samples, 100 repetitions after warm-up, median/average on the same machine.

| Metric | Baseline |
| --- | ---: |
| Fit 120 epochs times (s) | `[0.1819, 0.1765, 0.1353, 0.1520, 0.1317]` |
| Fit median | `0.15204 s` |
| Training throughput | `202,047 samples/s` |
| Inference 2048 samples avg | `0.0001754 s` |
| Inference throughput | `11,675,841 samples/s` |

Timings are single-machine wall-clock measurements with OS noise; post-rename
comparison will be reported as observed without claiming improvement from a
rename.

---

## 6. Benchmark script baseline

Copied `benchmarks/` to `/tmp/opencode/neuralpy_baseline/bench` so the
repository's recorded `benchmarks/results/all_benchmarks.json` was not
overwritten, then ran:

```bash
.venv/bin/python run_all.py          # exit 0, 10.2 s
.venv/bin/python bench_pytorch_baseline.py  # exit 0
```

- Environment reported by JSON: Python 3.14.4, NumPy 2.5.5, Linux x86_64,
  16 CPUs.
- `all_benchmarks.json` written to the scratch copy
  (`elapsed_s = 10.183848`).
- Parallel training/inference/backend overhead benchmarks completed; MoE
  dispatch (`sparse_top1 vs dense_top1 4.30x`), expert-parallel parity
  (`max|dOut|=0`, `max|dGrad|=0`), and convergence benchmarks completed.
- PyTorch baseline printed:
  `PyTorch is not installed in this environment; baseline skipped (no results written).`
  and exited 0.

---

## 7. Notes

- No existing failures, skips, or xfails need to be excluded from regression
  accounting.
- Only Python 3.14.4 is installed; 3.9–3.13 remains the declared CI matrix
  target and is still not locally executable.
- PyPI lookup (read-only): `https://pypi.org/pypi/neuralpy/json` returned
  HTTP 200 for an unrelated `neuralpy` 1.3.0 package; `numpyforge` returned
  404. No publication occurs in this task.

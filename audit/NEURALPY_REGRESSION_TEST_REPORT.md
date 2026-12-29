# NeuralPy Rename — Regression Test Report

Date: 2026-12-29
Repository: `/home/manodhithyaa/Downloads/neural_networks`
Pre-rename baseline commit: `1795753`
Rename commit: `d64053c`
Environment: Linux x86_64 (16 logical CPUs), Python 3.14.4, NumPy 2.5.5,
pytest 9.2.0, build 1.6.1, twine installed for metadata validation only.
Only Python 3.14.4 is installed locally; the 3.9–3.13 CI matrix entries were
not locally executable.

Baseline artifacts are under `/tmp/opencode/neuralpy_baseline/`; post-rename
artifacts are under `/tmp/opencode/neuralpy_post/`, `/tmp/opencode/neuralpy_dist/`
and `/tmp/opencode/neuralpy_cleanenv/`. No tests were deleted, skipped, xfailed
or weakened.

---

## 1. Summary

| Check | Pre-rename baseline | Post-rename |
| --- | --- | --- |
| Full pytest suite | 787 passed, 0 failed, 0 skipped, 0 errors | **792 passed, 0 failed, 0 skipped, 0 errors** |
| Pytest report time | 6.15 s (wall 6.50 s) | 6.10 s (wall 6.44 s) |
| `compileall` | exit 0 | exit 0 |
| Public exports | 249 | 249 |
| API signature differences | — | 0 |
| Deterministic numerical probe | 22 arrays / reference metrics | **22 / 22 arrays bit-identical**, max abs diff `0.0` |
| Examples | 8 / 8 exit 0 | **8 / 8 exit 0** |
| Benchmark `run_all.py` | exit 0, 10.1838 s | exit 0, 10.3147 s |
| PyTorch baseline | graceful skip, exit 0 | graceful skip, exit 0 |
| Packaging build | — | wheel + sdist built |
| `twine check` | — | **PASSED** (wheel and sdist) |
| Clean-venv wheel install | — | passed |
| Documentation validation | — | all Markdown files valid |
| PyPI `neuralpy` availability | HTTP 200 (existing unrelated package) | unchanged; **not published** |

The 792 post-rename tests are the original 787 tests plus 5 new regression
tests in `tests/test_rebranding.py`. All 787 original tests remain present and
pass after their namespace/brand-specific assertions were updated.

---

## 2. Test-suite details

Full-suite commands:

- baseline: `.venv/bin/python -m pytest -q --junitxml=/tmp/opencode/neuralpy_baseline/pytest.xml`
- post-rename: `.venv/bin/python -m pytest -q --junitxml=/tmp/opencode/neuralpy_post_tests.xml`

JUnit summary: baseline `tests=787, failures=0, errors=0, skipped=0`; post-rename
`tests=792, failures=0, errors=0, skipped=0`.

Per-file post-rename results (all pass):

| Test file | Tests | Time |
| --- | ---: | ---: |
| `tests/test_architectures.py` | 96 | 1.80 s |
| `tests/test_audit_regressions.py` | 233 | 0.17 s |
| `tests/test_core.py` | 65 | 0.43 s |
| `tests/test_data.py` | 22 | 0.05 s |
| `tests/test_integration_remediation.py` | 20 | 0.29 s |
| `tests/test_layers.py` | 72 | 0.07 s |
| `tests/test_losses_optimizers.py` | 30 | 0.05 s |
| `tests/test_moe.py` | 42 | 1.16 s |
| `tests/test_packaging.py` | 23 | 0.06 s |
| `tests/test_parallel.py` | 37 | 1.82 s |
| `tests/test_profiling.py` | 17 | 0.05 s |
| `tests/test_rebranding.py` (new) | 5 | 0.04 s |
| `tests/test_remediation_regressions.py` | 47 | 0.12 s |
| `tests/test_training.py` | 40 | 0.11 s |
| `tests/test_utils.py` | 43 | 0.09 s |

Required functional areas exercised by the suite: training/evaluation/
prediction, serialization and checkpoint restore, numerical gradients/losses/
optimizers/schedulers, callbacks/history/validation, MoE routing/training and
deterministic dropout, data preprocessing/loading/augmentation, parallel
backends/worker cleanup, profiling/memory, legacy Iris compatibility, packaging
and metadata. Existing regression suites cover malformed/empty inputs, shape
and hyperparameter validation, non-finite inputs, worker failure propagation,
zero/empty batches, atomic failed loads and repeated training/reuse.

### New rebranding regression tests

`tests/test_rebranding.py` adds five tests:

1. public import namespace and package-directory checks: `import neuralpy` works,
   objects live under `neuralpy.*`, and no `numpyforge/` source directory remains;
2. logger root/child names and `ThreadBackend` thread-name prefix use `neuralpy`;
3. `save_model` writes metadata `"format": "neuralpy"` and an archive rewritten
   with historical `"format": "numpyforge"` loads with identical predictions and
   state;
4. `save_training_checkpoint` writes `"format": "neuralpy.checkpoint"` and a
   checkpoint rewritten to historical `"format": "numpyforge.checkpoint"` loads
   with optimizer state, epoch, history and predictions intact;
5. an invalid checkpoint format is still rejected with a NeuralPy-specific
   `ValueError`.

Existing tests updated only where they assert brand-specific metadata/exports/
logger names; all 787 baseline test cases still execute and pass.

---

## 3. Public API and numerical equivalence

The deterministic probe script (same seeds, inputs and code) was run twice:

- baseline: `.venv/bin/python /tmp/opencode/neuralpy_probe.py --package numpyforge ...`
- post-rename: `.venv/bin/python /tmp/opencode/neuralpy_probe.py --package neuralpy ...`

API snapshot comparison:

- version `1.0.0` unchanged;
- top-level `__all__` identical (249 names);
- all 11 subpackage `__all__` lists identical;
- `inspect.signature` strings for every top-level export: **0 differences**;
- all 249 exports importable after rename.

Numerical/state comparison (`arrays.npz` from both runs):

- 22 keys identical;
- **22 exact matches**, 0 non-exact, max absolute difference `0.0`;
- covered: initial predictions, trained predictions, all model state arrays,
  SGD state, seed-reproducible MoE outputs/routing statistics, scaler/split/
  loader arrays, restored-model and checkpoint-restored predictions, inference
  probe prediction.

Metrics identical to baseline:

| Metric | Value (both runs) |
| --- | --- |
| Initial loss | `4.113968510548666` |
| Post-training loss | `2.2578957456114046` |
| Loss history | `[3.994682711821237, 3.574690629448313, 3.152757205786945, 2.815046270266743, 2.444455957268951]` |
| Gradient check | passed, 26 checked, max abs `6.6798e-10`, max rel `2.3222e-08`, 0 non-smooth |
| StepLR sequence | `[0.2, 0.2, 0.1, 0.1, 0.05, 0.05]` |
| MoE seeded dropout reproducibility | `True` |
| MoE auxiliary loss | `0.009933543556291424` |
| DataLoader batches | `4` |
| Checkpoint epoch / extra | `3` / `{"probe": true}` |
| Parallel results | `[1, 4, 9, 16]`, empty `[]`, closed backend raises `RuntimeError` |
| Memory estimate | total `1856` bytes (params `464`, grads `464`, optimizer `928`, buffers `0`, source `"actual"`) |

Expected intentional metadata changes (not numerical changes):

- model archive `format`: `"numpyforge"` → `"neuralpy"`;
- checkpoint `format`: `"numpyforge.checkpoint"` → `"neuralpy.checkpoint"`.

---

## 4. Examples and compilation

`compileall -q neuralpy` exited 0 post-rename.

All 8 example scripts exited 0 post-rename with the same representative results
as baseline: `autoencoder_vae`, `classification_mlp`, `cnn_demo`,
`iris_legacy`, `moe_demo`, `parallel_training`,
`pruning_quantization_profiling`, `regression_mlp`. In particular the legacy
Iris example still matches the standalone legacy implementation.

---

## 5. Performance and benchmark comparison

Timings are single-machine wall-clock measurements and include OS scheduling/
cache noise. The rename changed only package names, logger/thread prefixes and
serialization metadata values; it did not change numerical kernels. Differences
below are reported as observed, not claimed as speedups or regressions.

Deterministic probe timings:

| Metric | Baseline | Post-rename | Observed change |
| --- | ---: | ---: | ---: |
| Fit 120 epochs, median of 5 (s) | `0.152043` | `0.147430` | −3.0% time |
| Training throughput (samples/s) | `202,047` | `208,370` | +3.1% |
| Inference 2048×8, avg of 100 (s) | `0.0001754` | `0.0000783` | noisy run; see note |

The inference timing showed a large single-run difference despite identical
code paths (pure namespace rename), which indicates environment/timing noise
rather than a real algorithmic change. No performance improvement is claimed.

Benchmark suite (`run_all.py` in scratch copies so tracked recorded JSON was not
overwritten):

- baseline: exit 0, `elapsed_s = 10.183848`; post-rename: exit 0,
  `elapsed_s = 10.314670`;
- PyTorch baseline script exited 0 and skipped gracefully because PyTorch is
  not installed;
- Sparse/dense MoE output parity remained exact (`max|diff| = 0.00e+00` for
  top-1/top-2), expert-parallel parity remained `max|dOut| = 0`,
  `max|dGrad| = 0`;
- MoE convergence deterministic metrics (losses, accuracy, expert counts,
  imbalance, aux loss) were unchanged; only wall-time fields varied;
- reported MoE dispatch speedups varied as expected with timing noise:
  baseline `4.30x / 2.35x / 4.11x`; post-rename `4.12x / 2.27x / 4.07x`
  (sparse top-1 vs dense top-1, sparse top-2 vs dense top-2, sparse top-1 vs
  soft dense).

---

## 6. Packaging, clean install and PyPI check

Built from the post-rename tree:

- `.venv/bin/python -m build --no-isolation --outdir /tmp/opencode/neuralpy_dist .`
  exited 0 and produced `neuralpy-1.0.0-py3-none-any.whl` and
  `neuralpy-1.0.0.tar.gz`;
- `.venv/bin/twine check /tmp/opencode/neuralpy_dist/*`: **PASSED** for both;
- wheel: 84 entries, contains `neuralpy/__init__.py`, `neuralpy/py.typed`, MIT
  `LICENSE` under dist-info, and metadata `Name: neuralpy`, `Version: 1.0.0`,
  `Author: NeuralPy Contributors`, `Requires-Python: >=3.9`,
  `Requires-Dist: numpy>=1.24`, project URLs; **no `numpyforge` paths**;
- sdist: 184 entries, includes `neuralpy/`, `py.typed`, `LICENSE`, `README.md`,
  `pyproject.toml`, `MANIFEST.in`, docs, examples, benchmarks, tests and
  `legacy/neural_network.py`; **no `numpyforge` paths**;
- clean virtual environment created at `/tmp/opencode/neuralpy_cleanenv`, wheel
  installed, import resolved to
  `/tmp/opencode/neuralpy_cleanenv/lib/python3.14/site-packages/neuralpy/__init__.py`;
  version `1.0.0`, 249 exports, `py.typed` visible, `find_spec("numpyforge")`
  returned `None`, tiny training/save/load check matched predictions exactly.

Read-only PyPI check on 2026-12-29 (no upload/publication performed):
`https://pypi.org/pypi/neuralpy/json` returned HTTP 200 for an existing unrelated
package (`neuralpy` 1.3.0, author Jonathan N. Lee); `numpyforge` returned HTTP
404. The distribution name `neuralpy` is therefore **not currently available**
on PyPI despite the local project rename; this is recorded in the compatibility,
release and rebranding reports.

---

## 7. Documentation validation

Relative-link and code-fence validation was run on all root/docs/audit Markdown
files, including these reports, using `/tmp/opencode/validate_docs.py`:
69 Markdown files, 386 relative links, 730 code-fence markers, **0 errors**.
A separate same-file heading-anchor check over root and `docs/` Markdown found
0 broken anchors. All 8 executable examples remain valid, and the packaging test
regression checks example/benchmark syntax and required README phrases.

---

## 8. Known limitations

- Only Python 3.14.4 is available locally; Python 3.9–3.13 support is declared
  in `pyproject.toml`/CI but not independently executed in this environment.
- Performance timings are noisy single-machine observations; no speedup claim is
  made from the rename.
- No PyPI upload, GitHub tag or GitHub release was created.

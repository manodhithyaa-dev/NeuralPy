# NumPyForge — Audit Execution Log

Find-and-report audit. No source, test or configuration file was modified.
Reproduction scripts live in `/tmp/opencode/audit/`; reports in `audit/`.

---

## 0. Repository state

```
$ git log --oneline -4
0b6085f Document comprehensive NumPyForge usage guide
69528ca Move legacy implementation and compatibility fixtures into legacy/
cf96628 chore: clean repository, packaging and docs for production readiness
4236bd2 chore: baseline snapshot before repository cleanup audit

$ git status --short | wc -l
48          # 47 modified numpyforge/*.py + untracked audit/ and tests/test_audit_regressions.py
```

The working tree contains **pre-existing uncommitted changes** (a prior audit's
validation/hardening work and `tests/test_audit_regressions.py`). This audit
treated the on-disk tree as authoritative and did not modify it. Where relevant,
`git diff` was inspected to distinguish pre-existing behaviour from the prior
audit's changes.

Environment: Linux x86_64, `.venv` Python 3.14.4, NumPy 2.5.5, pytest 9.2.0.
No network package installs were performed; `ruff`/`mypy`/`bandit` are not
installed, so static analysis used `compileall`, import/AST inspection and
targeted manual review.

---

## 1. Commands executed

| Command | Result |
| --- | --- |
| `.venv/bin/python -m pytest -q` | **720 passed** in ~4.7 s |
| `.venv/bin/python -m compileall -q numpyforge` | passed |
| `.venv/bin/python examples/*.py` (all 8) | all exit 0 |
| `git diff --stat` / `git diff <file>` | inspected prior-audit changes |
| `grep -rn "Dropout(" numpyforge/` | located unseeded Dropout (BUG-001) |

## 2. Independent test scripts (all under `/tmp/opencode/audit/`)

| Script | Purpose | Result |
| --- | --- | --- |
| `t01_gradients.py` | Finite-difference gradient check of every layer (activations, Dense, Dropout, BatchNorm, LayerNorm, Flatten, Conv2D stride/dilation/groups, MaxPool/AvgPool/GlobalAvgPool, Embedding, MHA causal/dropout, TransformerBlock, Residual, ResidualMLPBlock) | all pass |
| `t02_moe.py` | MoE routing, gate/aux gradient finite differences, sparse/dense parity, MoELayer gradient checks (topk/soft/normalized/aux), expert-parallel thread parity | all pass |
| `t03_serialization.py` | Layer config round-trips + model save/load predict parity for 13 architectures | 1 failure → **BUG-003** |
| `t04_optimizers.py` | SGD/Adam/AdamW/RMSProp vs hand-written references (5 steps) | all exact |
| `t05_losses_training.py` | Loss values/gradients vs references; History alignment; validation_split; evaluate | 1 failure → **BUG-004** |
| `t06_data.py` | Splits (incl. stratified), scalers, encoders, class weights, DataLoader, augmentations | all pass |
| `t07_training.py`, `t07b_training.py` | Gradient accumulation, clipping, schedulers, early stopping, checkpoint/resume, callbacks | all pass |
| `t08_parallel.py` | shard_indices, data-parallel grad/train parity (seq/thread), inference parity, closed-backend errors | all pass |
| `t09_edge.py` | Mode restoration, predict batching, BN no-track, Embedding dup indices, MHA masked rows, summary, shared params, strict load | all pass |
| `t10_serialization2.py` | Optimizer-state save/load, pruning masks through save/load + training, quantization, legacy compat | all pass |
| `t11_schedulers.py` | Scheduler state round-trips, ReduceLROnPlateau modes, WarmupLR+after, cosine clamp | all pass |
| `t12_vae.py`, `t12b_dae.py` | VAE KL/ELBO/gradients; DAE gradient investigation | VAE pass; DAE failure traced to ReLU kink |
| `t13_process.py` | Process-backend data-parallel / inference / expert-parallel parity | all pass |
| `t14_misc.py` | Profiling, registry, MoE metrics, CSV, Embedding grad_check (integer input) | all pass |
| `t15_arch_grad.py` | Model-level gradient checks for all architectures (smooth activations) | all pass |
| `t16_moe_training.py` | MoE training, aux-loss influence, CheckpointManager, BestModelCheckpoint | all pass |
| `t17_misc2.py` | summary(input_shape), profiler non-sequential, custom/uncompiled save/load | all pass |
| `t18_adversarial.py` | Non-contiguous, float32, extreme values, NaN/Inf, empty batches, BN single sample | 1 issue → **BUG-005** |
| `t19_metrics.py` | confusion_matrix, prf, R², BinaryAccuracy, Normalizer, MinMaxScaler | all pass |
| `t20_init.py` | Initialiser statistics, orthogonal orthonormality, aliases, determinism | all pass |
| `t21_dp_accum.py` | Data-parallel accumulate semantics (pre-existing grads preserved) | all pass |
| `t22_repro.py` | Expert/MoELayer reproducibility with dropout | 2 failures → **BUG-001** |
| `t23_attn_ckpt.py` | Attention mask variants, checkpoint scheduler/callback restore | all pass |
| `t24_from_config.py` | `from_config(get_config())` for all architectures | predict mismatch expected (weights re-init) → concern #3 |
| `t25_shared_act.py` | Shared activation instance in Expert/MoELayer | 2 failures → **BUG-002** |
| `t26_bn_chunk.py` | BatchNorm chunked vs full predict/evaluate | concern #1 |
| `repro_all.py` | Consolidated minimal reproductions for all confirmed bugs | 9 confirmed |

## 3. Modules inspected

Every Python file under `numpyforge/` (78 files) was read in full:

- `core/`: `parameter.py`, `layer.py`, `model.py`, `operations.py`,
  `initialization.py`, `gradients.py`, `serialization.py`, `__init__.py`
- `layers/`: `activations.py`, `dense.py`, `dropout.py`, `batchnorm.py`,
  `layernorm.py`, `flatten.py`, `embedding.py`, `residual.py`, `pooling.py`,
  `convolution.py`, `attention.py`, `__init__.py`
- `losses/`: `base.py`, `classification.py`, `regression.py`,
  `regularization.py`, `__init__.py`
- `optimizers/`: `base.py`, `sgd.py`, `adam.py`, `adamw.py`, `rmsprop.py`,
  `__init__.py`
- `moe/`: `router.py`, `routing.py`, `dispatch.py`, `expert.py`, `moe.py`,
  `balancing.py`, `metrics.py`, `__init__.py`
- `architectures/`: `base.py`, `mlp.py`, `cnn.py`, `resnet.py`,
  `autoencoder.py`, `vae.py`, `moe.py`, `hierarchical_moe.py`, `registry.py`,
  `__init__.py`
- `training/`: `trainer.py`, `metrics.py`, `scheduler.py`, `callbacks.py`,
  `checkpoint.py`, `early_stopping.py`, `__init__.py`
- `data/`: `dataset.py`, `dataloader.py`, `preprocessing.py`,
  `augmentation.py`, `__init__.py`
- `parallel/`: `backend.py`, `worker.py`, `data_parallel.py`,
  `inference_parallel.py`, `expert_parallel.py`, `__init__.py`
- `profiling/`: `profiler.py`, `benchmarks.py`, `memory.py`, `__init__.py`
- `utils/`: `validation.py`, `random.py`, `pruning.py`, `quantization.py`,
  `logging.py`, `__init__.py`
- `numpyforge/__init__.py`

Also inspected: `pyproject.toml`, `MANIFEST.in`, `numpyforge.egg-info/SOURCES.txt`,
`numpyforge/py.typed`, `legacy/neural_network.py`, `legacy/main.py`, the 8
example scripts, and the existing `tests/` (including
`tests/test_audit_regressions.py`).

## 4. Modules successfully audited

All of the above. In particular, the following were verified to be **correct**
by independent testing (not merely by the existing suite):

- Core math: `softmax`, `log_softmax`, `sigmoid`, `im2col`/`col2im`,
  `conv2d_forward`/`conv2d_backward` (stride/dilation/groups), `one_hot`.
- All layers' forward/backward (finite differences).
- All losses' values and gradients (closed form).
- All optimizers' update equations (closed form, 5 steps).
- MoE routing, gate normalisation, sparse/dense dispatch, aux-loss gradients,
  expert-parallel parity (thread + process).
- VAE ELBO and gradients; denoising autoencoder mechanics.
- Serialization: layer configs, model save/load (incl. optimizer state and
  pruning masks), legacy checkpoint loading.
- Training: gradient accumulation, clipping, schedulers, early stopping,
  checkpoint/resume, callbacks, CSV logging.
- Data: splits (incl. stratified), scalers, encoders, class weights,
  DataLoader, augmentations.
- Parallel: sequential/thread/process parity for data-parallel training,
  inference and expert parallelism; sharding; closed-backend errors.
- Profiling: parameter/gradient/buffer/optimizer memory, benchmarks,
  MemoryTracker.
- Pruning and quantization.
- Package exports (`__all__` consistency for the top level and all 10
  sub-packages; no missing or duplicate names).

## 5. Modules not fully audited

- **Python 3.9–3.13 runtime behaviour** — only Python 3.14.4 was available.
  `requires-python = ">=3.9"` is syntax-checkable but not runtime-verified.
- **Wheel/sdist build** — `python -m build` was not run (the `build` extra is
  not installed and no network installs were performed). `MANIFEST.in` and
  `SOURCES.txt` were inspected statically; the file list is complete.
- **Benchmark scripts** (`benchmarks/`) — inspected but not executed (they are
  timing scripts; `bench_pytorch_baseline.py` requires PyTorch, which is absent).
- **`docs/` and `USAGE_GUIDE.md`** — not exhaustively cross-checked against the
  implementation; the README claims relevant to the findings were checked
  (`evaluate` regularization, reproducibility, `seed=`).
- **`legacy/`** — read for compatibility understanding; not modified or
  exhaustively re-verified (the existing compatibility tests pass).

## 6. Tests that could not be completed

- A full wheel/sdist build (no `build` tooling).
- Multi-process stress tests (worker crashes, deadlocks, resource cleanup) —
  basic process parity was verified, but failure modes were not exercised.
- Concurrency race tests (same `MoELayer` used from multiple threads) — noted
  as a coverage gap.

## 7. Issues encountered during the audit

- `BatchNorm` does not accept `seed=` (unlike most layers); the first gradient
  script was adjusted accordingly. Not a defect (documented constructor).
- Several initial test expectations were wrong (StepLR schedule values, resume
  `epochs` semantics, stratified-split return order, MSE metric with integer
  labels); these were corrected and are **not** framework bugs.
- The DAE/MLP gradient-check failures were traced to the ReLU-kink limitation
  of finite differences (BUG-007), not to incorrect backward passes: the same
  models pass with smooth activations, and the analytic gradients match
  hand-computed finite differences when the kink is avoided.
- `from_config(get_config())` predict mismatches are expected (weights are
  re-initialised from the global RNG); `load_model` loads the state dict and
  reproduces predictions exactly.

## 8. Reproduction evidence

Consolidated evidence for all nine confirmed bugs (report IDs mapped to the
sections printed by `repro_all.py`):

```
$ .venv/bin/python /tmp/opencode/audit/repro_all.py
[BUG-001] Expert/MoELayer dropout:
  Expert two instances same seed, max |diff| = 2.3633889977539466
  MoELayer two instances same seed, max |diff| = 1.3608680115765353
[BUG-002] Expert shared activation (t25_shared_act.py):
  Expert hidden ReLU instances: 2 unique ids: 1
  [FAIL] Expert(shared ReLU) grad_check max_abs=3.67e+00
  [OK]   Expert(str relu)   grad_check max_abs=4.12e-10
[BUG-003] ResidualMLPBlock(norm=None):
  get_config()[layers][0]['norm'] = NoneType
  load_model: ValueError: Unknown normalization 'NoneType'. ...
[BUG-004] History ragged lists:
  history lengths: {'loss': 6, ..., 'val_loss': 3, 'val_data_loss': 3, ...}
[BUG-005] softmax/log_softmax:
  softmax([[-inf,-inf]]) = [[nan nan]] warnings: ['invalid value encountered in subtract']
[BUG-006] evaluate() loss:
  evaluate: {'loss': 1.14312, 'data_loss': 1.14312, ...}; regularization_loss() = 3.781177
[BUG-007] grad_check ReLU kink:
  ReLU MLP grad_check passed = False max_abs = 0.020205294640564753
  tanh MLP grad_check passed = True  max_abs = 3.26088350766085e-10
[BUG-008] summary double-count:
  summary rows: 20 + 0 + 20; Total params: 20
[BUG-009] estimate_training_memory:
  SGD (no momentum) optimizer_state_bytes = 1072 source = estimated(2 slots ...)
```

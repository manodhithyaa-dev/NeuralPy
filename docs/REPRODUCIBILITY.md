# Reproducibility

This document describes how NumPyForge manages randomness and exactly which
runs are reproducible. It is grounded in `numpyforge/utils/random.py`,
`numpyforge/core/layer.py`, `numpyforge/moe/*`, `numpyforge/training/trainer.py`
and `numpyforge/data/dataloader.py`.

## The RNG model

NumPyForge **never uses NumPy's legacy global random state**. Instead:

* `numpyforge/utils/random.py` holds a module-level `_GLOBAL_RNG` used as the
  process-wide *default* generator.
* `get_rng(seed)` returns a fresh `numpy.random.Generator` (seeded if given).
* `get_global_rng()` returns the default generator.
* `set_seed(seed)` resets the default generator and returns it.

Every `Module` may own a private generator (`Module._rng`). The `Module.rng`
property returns the module's own generator if set, otherwise the global
default (`numpyforge/core/layer.py`).

## Seeding

* `Module.seed(seed)` spawns a `numpy.random.SeedSequence` child for every
  module in the tree (`self.modules()`, self first then descendants) and
  assigns each a private generator. This makes a whole model reproducible from
  a single integer. It **overwrites** any generator previously supplied via
  `rng=`/`seed=`, and stream assignment depends on module traversal order, so
  call it after construction and re-seed if you change the architecture.
* `set_seed(seed)` resets the **global default**. Call it before building a
  model to make weight initialisation, dropout masks and default data shuffling
  reproducible even for layers that were not given an explicit generator. It
  does not change modules that already own a private `_rng`.
* Constructors accept `seed=` (and frequently `rng=`) — for example `Dense`,
  `Dropout`, `Expert`, `MoELayer`. When both are passed to `Expert`, `seed=`
  takes precedence (`rng = get_rng(seed) if seed is not None else rng`).

## Mixture of Experts

* `Expert` accepts both `rng=` and `seed=` (`numpyforge/moe/expert.py`). Its
  hidden `Dense`, activation and optional `Dropout` layers all receive the
  expert's own generator, so two experts built with the same seed and dropout
  produce identical training-mode output. This resolves **BUG-001**.
* `MoELayer(seed=...)` spawns `num_experts + 1` child streams from one
  `SeedSequence` and gives one to the router and one to each expert
  (`numpyforge/moe/moe.py`).
* `Expert` deep-copies a `Layer`-instance activation so each hidden layer owns
  an independent instance (fix for **BUG-002**).

## Data and training

* `fit(seed=...)` is forwarded to `Trainer`, which owns
  `self.rng = np.random.default_rng(seed)` and uses it for per-epoch batch
  shuffling and `validation_split` (`numpyforge/training/trainer.py`). It
  controls **shuffling only**; it does not seed the model's layers/dropout.
  Seed the model at construction (`MLP(..., seed=0)`) or call `model.seed(0)`
  as well. Repeating `fit` on the same model continues from its current
  weights and RNG state.
* `DataLoader(seed=...)` owns `self._rng = np.random.default_rng(seed)` for
  shuffling (`numpyforge/data/dataloader.py`). The loader draws a fresh
  permutation each epoch, so re-iterating advances its stream; two separately
  constructed loaders with the same seed replay the same epoch sequence.
* `train_test_split` and `Dataset.split` accept `seed=`
  (`numpyforge/data/preprocessing.py`, `numpyforge/data/dataset.py`).

## What is reproducible

* **Sequential, fixed-seed, single-process runs.** With the same seeds and the
  same inputs, weight initialisation, dropout masks, shuffling and the
  forward/backward results are identical.
* **Save/load round-trips.** `save_model` / `load_model` restore exact weights
  and buffers (verified in `audit/evidence/serialization_verification.txt`).

## What is NOT guaranteed

* **`from_config` is non-deterministic.** `get_config` does not store the seed,
  so `type(model).from_config(model.get_config())` re-initialises weights from
  the global RNG (reproducible only if `set_seed` is called first or the result
  is seeded). `load_model` is unaffected for weights because it reconstructs
  via `from_config` and then loads the state dict (this still consumes global
  RNG state during construction).
* **Archives do not persist per-module RNG states.** `save_model`/`load_model`
  restore weights, buffers, masks and optimizer state, but not layer RNG
  streams; re-seeding is needed for identical stochastic continuation. Full
  training checkpoints save the `Trainer` RNG state only.
* **Process-based parallelism.** Spawn-based workers preserve output order but
  scheduling is not deterministic; see [THREAD_SAFETY.md](THREAD_SAFETY.md).
* **Cross-machine floating point.** BLAS/threading may change the summation
  order, so bit-exact equality across different machines/thread counts is not
  promised.
* **`set_seed` only affects the global default.** Modules that already own a
  `_rng` (e.g. after `Module.seed`) are not affected by a later `set_seed`.

## Recommended pattern

```python
import numpyforge as nf

nf.set_seed(0)                      # global default for anything unseeded
model = nf.MLP(4, 3, hidden_dims=(8,), loss="cross_entropy", seed=0)
history = model.fit(X, y, epochs=10, batch_size=8, seed=0)
```

## Evidence

* `audit/BUG_AUDIT_REPORT.md` — BUG-001 (Expert/MoELayer dropout seeding) and
  the unverified concern about `from_config` determinism.
* `tests/test_remediation_regressions.py` — seeded Expert/MoELayer dropout,
  explicit `rng=` on Expert and non-consumption of the global RNG.
* `tests/test_integration_remediation.py` — end-to-end MoE + dropout + `seed=`
  reproducibility and direct `MoELayer` reuse.
* `tests/test_training.py` (`test_fit_deterministic_with_seed`) and
  `tests/test_data.py` (`test_shuffle_is_seeded`).
* `audit/evidence/serialization_verification.txt` — round-trip checks.

## See also

* [NUMERICAL_STABILITY.md](NUMERICAL_STABILITY.md)
* [THREAD_SAFETY.md](THREAD_SAFETY.md)
* [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)
* [TEST_COVERAGE.md](TEST_COVERAGE.md)
* [guides.md](guides.md) · [architecture.md](architecture.md)

# Changelog

All notable changes to NeuralPy are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
The current version is declared in [`pyproject.toml`](pyproject.toml) and exposed
as `neuralpy.__version__`.

## [1.0.0] — unreleased

The first release of NeuralPy, a lightweight, modular neural-network framework
built on NumPy alone. NumPy is the only runtime dependency; there is no
automatic-differentiation engine, no mixed precision, quantization is simulated,
and pruning is mask-based. See the [README](README.md) for the feature overview,
[Known limitations](README.md#known-limitations) for the deliberate boundaries,
and the [FAQ](docs/FAQ.md) for common questions.

This entry records the defects found by the read-only audit in
[`audit/BUG_AUDIT_REPORT.md`](audit/BUG_AUDIT_REPORT.md) and fixed during the
remediation session, together with the regression tests that lock the fixes in.

### Changed

- **Project renamed from NumPyForge to NeuralPy.**
  - Distribution and import package renamed from `numpyforge` to `neuralpy`;
    all public imports, examples, docs and tooling now use `neuralpy`.
  - Public API surface (249 exports), signatures, numerical behaviour and
    features are preserved.
  - New model archives store metadata `"format": "neuralpy"`; older archives
    using `"format": "numpyforge"` still load.
  - New training checkpoints store `"format": "neuralpy.checkpoint"`;
    `load_training_checkpoint` still accepts `"numpyforge.checkpoint"`.
  - Logging root name and thread-name prefix renamed from `numpyforge` to
    `neuralpy`.
  - Copyright holder updated to NeuralPy Contributors in `LICENSE` (MIT terms
    unchanged).

### Fixed

- **BUG-001 — `Expert`/`MoELayer` dropout is now seeded.** `Expert` accepts an
  optional `rng=` and passes its seeded generator to the `Dropout` layer, so two
  experts built with the same `seed` and `dropout > 0` produce identical output
  in training mode and no longer consume the process-global RNG.
- **BUG-002 — `Expert` gives each hidden layer its own activation.** A `Layer`
  activation instance is deep-copied per hidden layer, so stateful activations
  (`ReLU`, `LeakyReLU`, `Sigmoid`, …) no longer alias one object and corrupt the
  backward pass. String activation specs are unchanged.
- **BUG-003 — `ResidualMLPBlock` serialises `norm=None` correctly.**
  `get_config()` now emits `None` (instead of the type name `"NoneType"`), so
  `save_model`/`load_model` and `from_config` round-trip an un-normalised block.
- **BUG-004 — `History` lists are NaN-padded and aligned.** Every per-epoch list
  now has the same length as `history.epoch`; epochs skipped by
  `validation_freq > 1` are padded with `NaN`. `EarlyStopping`,
  `ModelCheckpoint` and `BestModelCheckpoint` skip non-validation (non-finite)
  epochs and no longer crash before the first validation result.
- **BUG-005 — `softmax`/`log_softmax` handle all-`-inf` rows.** A fully masked
  row now yields all-zero probabilities (and `-inf` log-probabilities) instead of
  `NaN`, and emits no `RuntimeWarning`.
- **BUG-006 — `Model.evaluate` loss includes regularization.** The returned
  `loss` is now `data_loss + aux_loss + reg_loss`, matching the documented
  behaviour and the training objective; evaluation stays side-effect free
  (`add_grads=False`).
- **BUG-007 — `grad_check_*` detect non-smooth points.** Finite-difference
  checks now report a `non_smooth` count for perturbations that cross a ReLU
  kink and exclude them from `failures`, so a correct ReLU network passes while
  a genuinely wrong gradient still fails.
- **BUG-008 — `Model.summary` no longer double-counts shared parameters.** Row
  counts are de-duplicated against previously seen parameters, so the rows sum
  to the reported `Total params` for models with shared modules.
- **BUG-009 — `estimate_training_memory` respects `Optimizer.state_slots`.** The
  `optimizer_slots` argument defaults to `None` and is resolved from
  `model.optimizer.state_slots` (plain `SGD` reports `0` optimizer bytes, Adam
  reports `2`, AdamW/AMSGrad `3`, RMSProp `1`–`3`), falling back to `2` when
  unknown.

### Added

- Regression coverage for every fix above in
  [`tests/test_remediation_regressions.py`](tests/test_remediation_regressions.py)
  and integration coverage in
  [`tests/test_integration_remediation.py`](tests/test_integration_remediation.py).

### Documentation

- Added release and project documentation: this changelog, a
  [roadmap](ROADMAP.md), a [code of conduct](CODE_OF_CONDUCT.md), a
  [release guide](docs/RELEASE_GUIDE.md),
  [packaging and distribution notes](docs/PACKAGING_AND_DISTRIBUTION.md), a
  [migration guide](docs/MIGRATION_GUIDE.md) and an [FAQ](docs/FAQ.md).

### Notes

- The original single-file implementation under [`legacy/`](legacy/) was **not**
  modified; it is kept for reference and compatibility testing. See the
  [migration guide](docs/MIGRATION_GUIDE.md) for moving off it.
- The [LICENSE](LICENSE) is MIT and is unchanged; copyright is held by the
  NeuralPy Contributors as stated in that file.

# Changelog

All notable changes to NeuralPy are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
The current version is declared in [`pyproject.toml`](pyproject.toml) and exposed
as `neuralpy.__version__`.

## [1.0.1] — 2026-12-29

Patch release containing the final remediation pass after the historical
`v1.0.0` tag. It is tagged `v1.0.1` and published as
`neuralpy-framework==1.0.1` on TestPyPI; production PyPI publication has not
been completed. The `[1.0.0]` entry below is retained as the historical release
record; no existing 1.0.0 artifact or tag was modified.

### Fixed

- **F-01 — softmax/log-softmax non-finite and extreme-value consistency.**
  Rows containing `NaN` or `+inf` now propagate `NaN` across the whole row in
  both helpers and the `Softmax` layer, while all-`-inf` rows keep the
  zero/`-inf` convention. Extremely wide finite rows (for example `float32`
  `[[3e38, -3e38, 0]]` or the `float64` equivalent) no longer emit an overflow
  `RuntimeWarning`; shifted values saturate to `-inf` (probability `0`).
  Floating-point output dtypes are documented accurately: the
  `softmax`/`log_softmax` helpers preserve floating input dtype, while
  parameterised layers promote to `float64`.
- **F-02 — `BinaryAccuracy` threshold validation.** `threshold` must be a
  finite real number in `[0, 1]`; booleans/strings and out-of-range or
  non-finite values raise `TypeError`/`ValueError` consistently.
- **F-03 — `ModuleList` index validation.** Non-integer indices raise
  `TypeError` and out-of-range positive/negative integers raise `IndexError`
  instead of leaking key/type errors from the internal mapping.
- **F-04 — deterministic end-of-training restoration precedence.** `on_train_end`
  callbacks run in registration order. If any callback changes model weights
  or buffers during `on_train_end` (including custom restoration or mutation),
  the state left by callbacks wins and the Trainer skips its own
  `restore_best_weights` restore. The last callback that writes weights wins;
  an `EarlyStopping` owner with captured best weights still takes precedence,
  preserving its `min_delta`-aware best. The contract is unchanged for no
  validation/no best state, explicit callback opt-out, and exceptions.

### Changed

- **F-05–F-08 contract documentation and lock-in tests.** Clarified and
  re-verified the existing contracts for scheduler `load_state_dict` (deferred
  `optimizer.lr` push until the next `step()`), empty-batch handling across
  layers/losses/training, live `state_dict()` views (copy for snapshots), and
  `from_config()` structural round-tripping with fresh parameter
  initialization.

### Added

- [`tests/test_final_remediation.py`](tests/test_final_remediation.py) with
  matrices for F-01 numerical/dtype/NaN-Inf behavior, F-04 callback and
  early-stopping restoration precedence, and F-05–F-08 retained contracts.
- Clarified restoration precedence, numerical-stability and dtype behavior in
  `README.md`, `USAGE_GUIDE.md`, `docs/TRAINING_GUIDE.md`,
  `docs/NUMERICAL_STABILITY.md`, `docs/ACTIVATIONS.md` and
  `docs/KNOWN_LIMITATIONS.md`.
- Extended CI with an explicit Python 3.9–3.14 / minimum-and-latest NumPy
  compatibility matrix, representative training/inference, serialization,
  checkpoint, numerical edge-case and public-API smoke checks, and functional
  clean-wheel/clean-sdist smoke checks.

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

- **PyPI release preparation for `neuralpy-framework` (import `neuralpy`).**
  - The distribution name is `neuralpy-framework` because `neuralpy` is already
    occupied on PyPI by an unrelated project; the Python import package remains
    `neuralpy`.
  - CI runs the test suite and examples on Python 3.9–3.14, pinning Python 3.9
    to `ubuntu-22.04` and keeping 3.10–3.14 on `ubuntu-latest`.
  - Packaging metadata adds `twine` to the `build` extra and `tomli` for
    Python < 3.11 in the `dev` extra; the sdist is minimal (package sources,
    README, LICENSE, pyproject, `py.typed`) and excludes development-only files.
  - Added `.github/workflows/release.yml` using PyPI Trusted Publishing (OIDC),
    a separate build job, TestPyPI and production publisher jobs, protected
    `pypi` environment approval, tag/semver validation, artifact transfer, and
    PEP 740 attestations. No API tokens are used.

- **Project renamed from NumPyForge to NeuralPy.**
  - Import package renamed from `numpyforge` to `neuralpy`; the PyPI
    distribution name is `neuralpy-framework` (the plain `neuralpy` name is
    occupied). All public imports, examples, docs and tooling now use
    `neuralpy`.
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

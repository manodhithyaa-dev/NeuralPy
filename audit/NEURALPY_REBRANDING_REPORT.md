# NumPyForge → NeuralPy Rebranding Report

Date: 2026-12-29
Repository: `/home/manodhithyaa/Downloads/neural_networks`
Remote: `git@github.com:manodhithyaa-dev/NeuralPy.git` (`origin`)
Pre-rename baseline: `17957532be8e4001c9e5ac34dd8cdf3aab7a8fe8`
Dedicated rename commit:
`d64053cc4fd9707110017100801002e8c5244fa3` —
`refactor: rename NumPyForge project to NeuralPy`
Author identity: `Manodhithyaa Chandrasekar <245153817+manodhithyaa-dev@users.noreply.github.com>`
Working tree state at rename commit: clean except the pre-existing untracked
historical report `audit/GITHUB_INITIALIZATION_REPORT.md`, which is preserved
unchanged in the follow-up audit-report commit.

---

## 1. Result

The repository has been rebranded from **NumPyForge** to **NeuralPy** without
intentionally changing any public class/function signature, feature, numerical
kernel or runtime dependency.

| Item | Before | After |
| --- | --- | --- |
| Display/project name | NumPyForge | **NeuralPy** |
| Distribution name | `numpyforge` | **`neuralpy`** |
| Python package directory | `numpyforge/` | **`neuralpy/`** |
| Canonical import | `import numpyforge` | **`import neuralpy`** |
| Version | `1.0.0` | `1.0.0` |
| Public exports | 249 | **249 (identical names/signatures)** |
| Runtime dependency | `numpy>=1.24` | unchanged (`numpy>=1.24` only) |
| License | MIT, NumPyForge Contributors | MIT, NeuralPy Contributors |
| Model metadata format | `"numpyforge"` | `"neuralpy"` (old archives still load) |
| Checkpoint format | `"numpyforge.checkpoint"` | `"neuralpy.checkpoint"` (old checkpoints still load) |
| Logger root / thread prefix | `numpyforge` | `neuralpy` |
| Tests | 787 passed | **792 passed** (787 preserved + 5 rename regressions) |
| Examples | 8 passed | **8 passed** |
| Packaging | built as `numpyforge` | built as `neuralpy`; `twine check` passed |
| PyPI name | `numpyforge` unclaimed (404) | `neuralpy` already occupied (200) — not published |

Full verification details are in
[`NEURALPY_REGRESSION_TEST_REPORT.md`](NEURALPY_REGRESSION_TEST_REPORT.md);
the pre-change state is in
[`NEURALPY_PRE_RENAME_BASELINE.md`](NEURALPY_PRE_RENAME_BASELINE.md) and the
pre-change audit/decisions are in
[`NEURALPY_RENAME_PLAN.md`](NEURALPY_RENAME_PLAN.md).

---

## 2. Pre-rename audit and scope

The baseline repository identity was distribution `numpyforge`, import package
`numpyforge/` (78 Python modules plus `py.typed`), version `1.0.0`, setuptools
package discovery `numpyforge*`, package data `numpyforge = ["py.typed"]`, and
only dependency `numpy>=1.24`.

The pre-rename old-name footprint was 945 occurrences across 119 files
(795 `numpyforge`, 150 `NumPyForge`; 0 `NumpyForge`/`NUMPYFORGE`):

- package: 24 files, tests: 15 files, examples: 8 files, benchmarks: 5 files;
- `docs/`: 39 files, root Markdown: 12 files;
- `audit/`: 12 tracked historical files plus the untracked historical
  `audit/GITHUB_INITIALIZATION_REPORT.md`;
- configuration: `pyproject.toml`, `LICENSE` and `.github/workflows/ci.yml`.

No implementation change was made before the plan and baseline reports were
written. All 787 baseline tests passed before the rename.

---

## 3. Rebranding decisions and implementation

### Namespace and packaging

- `numpyforge/` was moved to `neuralpy/` with `git mv` (79 files: 78 Python
  modules plus `py.typed`), preserving internal structure and module names.
- `pyproject.toml` now declares `name = "neuralpy"`, package discovery
  `include = ["neuralpy*"]`, package data `neuralpy = ["py.typed"]`, authors
  `NeuralPy Contributors`, and real repository URLs
  (`https://github.com/manodhithyaa-dev/NeuralPy`, plus Issues URL).
- `LICENSE` keeps the MIT terms and updates the copyright holder to
  `NeuralPy Contributors`.
- CI compile/import paths, `MANIFEST.in`, tests, examples, benchmarks and docs
  were updated to `neuralpy`/NeuralPy with scoped category edits, not a blind
  global replacement of historical audit records.
- No `numpyforge` compatibility package or alias distribution is shipped: the
  project had never been published to PyPI, so there are no installed external
  importers to preserve, and keeping a stale top-level package would leave an
  obsolete import path active.

### Public API preservation

- All 249 top-level exports are identical in name, order and subpackage
  membership; every top-level export imports successfully.
- `inspect.signature` for every top-level export matches the pre-rename baseline
  with **0 differences**.
- Public subpackages, registries, layer/architecture names and function
  behavior are unchanged.
- No unimplemented features were invented; no autodiff/GPU/RNN/Transformer
  functionality was added or claimed.

### Serialization and checkpoint compatibility

- New model archives from `save_model` store metadata `"format": "neuralpy"`.
  `load_model`/`load_model_weights` still load archives using the historical
  `"format": "numpyforge"` metadata (and legacy `0_W`/`0_b` keys).
- New checkpoints from `save_training_checkpoint` and `Trainer.save_checkpoint`
  store `CHECKPOINT_FORMAT = "neuralpy.checkpoint"`.
  `load_training_checkpoint` and `Trainer.load_checkpoint` also accept the
  historical `"numpyforge.checkpoint"` identifier (tracked in
  `_LEGACY_CHECKPOINT_FORMATS`).
- Five new tests in `tests/test_rebranding.py` lock in namespace behavior, new
  format values, old-format model/checkpoint loading and rejection of invalid
  checkpoint formats. Existing legacy Iris/weights compatibility tests remain
  green.

### Logging, threads, errors and docs

- Root logger is `logging.getLogger("neuralpy")`; `get_logger("x")` prefixes
  children with `neuralpy.`, and names already beginning with `neuralpy` pass
  through. `set_log_level` controls the new root logger.
- `ThreadBackend` uses `thread_name_prefix="neuralpy"`.
- Serialization/checkpoint error messages and docstrings refer to NeuralPy;
  error types and semantics are unchanged.
- `README.md`, `USAGE_GUIDE.md`, root guides, all 39 `docs/*.md` files, 8
  examples and 5 benchmarks now use NeuralPy/`neuralpy` names, import paths,
  wheel names, package trees and display labels. The README clone URL now
  points to the real repository.
- `CHANGELOG.md` records the rename and compatibility behavior;
  `docs/COMPATIBILITY.md`, `docs/MIGRATION_GUIDE.md` and
  `docs/RELEASE_GUIDE.md` document the rename, old-name compatibility and PyPI
  name conflict.
- `legacy/neural_network.py`, `legacy/main.py` and legacy `.npz` fixtures were
  intentionally left untouched as the standalone original implementation.
- Historical `audit/` reports and evidence from earlier remediation cycles were
  preserved with their historical findings and old names; only new
  `audit/NEURALPY_*` reports describe the rename.

### Changed-file inventory in the rename commit (`d64053c`)

164 files: 79 package-file renames; 82 modified files (15 test files,
8 examples, 5 benchmarks, 39 `docs/` files, 12 root Markdown files,
`pyproject.toml`, `LICENSE`, `.github/workflows/ci.yml`); 3 new files
(`tests/test_rebranding.py`, `NEURALPY_RENAME_PLAN.md`,
`NEURALPY_PRE_RENAME_BASELINE.md`). The follow-up audit commit adds the two
remaining reports and preserves the pre-existing untracked
`audit/GITHUB_INITIALIZATION_REPORT.md`.

---

## 4. Verification summary

- **Tests:** 792 passed, 0 failed, 0 skipped, 0 errors (`787` baseline cases
  preserved plus `5` new rebranding tests); JUnit time 6.10 s.
- **Numerical equivalence:** deterministic probe produced 22/22 bit-identical
  arrays (max absolute difference `0.0`) and identical gradient-check/loss/
  scheduler/MoE/data/parallel/memory metrics; only metadata format strings
  changed intentionally.
- **Compilation/examples:** `compileall` exited 0; all 8 examples exited 0.
- **Benchmarks:** `run_all.py` exited 0 (10.18 s baseline, 10.31 s post), all
  parity metrics exact, PyTorch baseline skipped gracefully (not installed).
  Timing observations are noisy single-run measurements; no rename performance
  claim is made.
- **Package build:** wheel `neuralpy-1.0.0-py3-none-any.whl` and sdist
  `neuralpy-1.0.0.tar.gz` built; `twine check` passed both; wheel contains
  `neuralpy/` + `py.typed` + MIT license metadata; sdist includes docs,
  examples, benchmarks, tests and legacy fixtures; no `numpyforge` paths.
- **Clean install:** fresh venv installed the wheel; import resolved to
  site-packages, version `1.0.0`, 249 exports, `py.typed` present,
  `find_spec("numpyforge")` returned `None`, and a training/save/load smoke test
  matched predictions exactly.
- **Docs:** all Markdown links/fences valid, active-doc anchors valid.
- **Only Python 3.14.4** was available locally; Python 3.9–3.13 remains declared
  in CI/packaging and is not claimed as locally executed.

---

## 5. Remaining old-name matches (final classification)

Generated/ignored directories (`.venv/`, caches, build outputs, egg-info) are
excluded from source scans; stale `numpyforge.egg-info/` was removed and the
local editable install was replaced with `neuralpy` for verification.

At the rename commit, remaining references to the old names are intentional and
classified as follows:

| Category | Files | Matches | Reason |
| --- | ---: | ---: | --- |
| Active compatibility shim value | `neuralpy/training/checkpoint.py` | 2 | Accepts historical `"numpyforge.checkpoint"` checkpoints; comment explains rename |
| Active migration/history docs | `CHANGELOG.md`, `docs/COMPATIBILITY.md`, `docs/MIGRATION_GUIDE.md` | 17 | Deliberately document the rename, old metadata formats and pre-release migration |
| Rebranding regression test | `tests/test_rebranding.py` | 7 | Tests that old archives/checkpoints load and no old source directory remains |
| Historical audit records | 12 tracked files under `audit/` (plus `audit/evidence/serialization_verification.txt`) | 135 | Preserved historical findings/evidence from prior remediation cycles; not active usage instructions |
| Pre-existing historical report | `audit/GITHUB_INITIALIZATION_REPORT.md` | 54 | Preserved unchanged prior commit/deployment record (was untracked before this task) |
| New NeuralPy audit reports | `audit/NEURALPY_RENAME_PLAN.md`, `NEURALPY_PRE_RENAME_BASELINE.md`, `NEURALPY_REGRESSION_TEST_REPORT.md`, `NEURALPY_REBRANDING_REPORT.md` | documented baseline/decisions/this classification | Explain the rename and compatibility; not package imports or active instructions |

There are **no old-name references in active package imports, test imports,
examples, benchmarks, CI, `pyproject.toml`, `LICENSE`, `MANIFEST.in`, README or
other active documentation** except the explicit migration/changelog/compat
entries above. `import numpyforge` fails with `ModuleNotFoundError`; the old
package directory does not exist.

---

## 6. Packaging, PyPI availability and non-publication

- **PyPI read-only check (2026-12-29):**
  - `https://pypi.org/pypi/neuralpy/json` → **HTTP 200**, existing unrelated
    package `neuralpy` 1.3.0 (author Jonathan N. Lee); the desired distribution
    name is **not available** on PyPI.
  - `https://pypi.org/pypi/numpyforge/json` → HTTP 404 (unclaimed).
- No PyPI upload, TestPyPI upload, GitHub release or git tag was created.
  `docs/COMPATIBILITY.md` and `docs/RELEASE_GUIDE.md` record the name conflict
  so a future release must resolve it before publishing.
- Packaging validation used local build and `twine check` only; `twine` was
  installed into the existing validation virtualenv for metadata checking.

---

## 7. Git and deployment

- Baseline `main`/`origin/main` was
  `17957532be8e4001c9e5ac34dd8cdf3aab7a8fe8` (26 commits); no history was
  rewritten, reset, rebased, squashed or force-pushed.
- Dedicated rename commit:
  `d64053cc4fd9707110017100801002e8c5244fa3` —
  `refactor: rename NumPyForge project to NeuralPy`.
- A follow-up commit on `main` records these final audit reports and the
  preserved pre-existing `audit/GITHUB_INITIALIZATION_REPORT.md`.
- Both commits were pushed to `origin` `main` without force; the final local
  `HEAD` and remote `origin/main` were verified equal and the working tree was
  confirmed clean. The final hashes and verification output are reported in the
  task execution summary.

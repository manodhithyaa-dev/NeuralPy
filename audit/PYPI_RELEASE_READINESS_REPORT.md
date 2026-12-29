# NeuralPy PyPI Release Readiness Report

**Date:** 2026-12-29
**Version:** 1.0.0
**Distribution name:** `neuralpy-framework`
**Import package:** `neuralpy`
**Repository:** <https://github.com/manodhithyaa-dev/NeuralPy>
**Status:** First TestPyPI release **published and verified** on 2026-12-29.
The production `publish-pypi` job is waiting at the protected `pypi`
environment approval gate and has **not** been approved. Production PyPI is
untouched (project still returns HTTP 404). See section 1.1 for actual
execution results.

## 1. Executive Summary

NeuralPy has been prepared for its first PyPI release as distribution
`neuralpy-framework` (the import package remains `neuralpy`). The work covered
metadata/distribution naming, lean artifact configuration, a Python 3.9–3.14
CI fix, OIDC Trusted Publishing workflows for TestPyPI and PyPI, and local
verification of the built wheel and sdist.

Summary of results:

- **All 792 tests pass** on Python 3.9, 3.10, 3.11, 3.12, 3.13 and 3.14 in
  local Docker containers, and all 8 examples pass on every version.
- The **full local suite** also passes in `.venv` (Python 3.14.4, NumPy
  2.5.5, pytest 9.2.0): `792 passed in 6.00s`.
- The wheel and sdist build successfully for `neuralpy-framework==1.0.0`,
  pass `twine check`, contain no development-only directories, and install
  cleanly from outside the repository in fresh virtual environments (both
  Python 3.14.4 and Python 3.9.25).
- Clean-install smoke tests verified metadata, 249 public exports, training,
  inference, model save/load, training checkpoints, legacy NumPyForge metadata
  loading (`"numpyforge"` / `"numpyforge.checkpoint"`), and loading the
  original `legacy/iris_model.npz` fixture.
- `.github/workflows/ci.yml` now runs the full matrix with Python 3.9 pinned
  to `ubuntu-22.04` and Python 3.10–3.14 on `ubuntu-latest`, plus a packaging
  job that builds, runs `twine check`, and clean-installs both wheel and sdist.
- `.github/workflows/release.yml` triggers only on `vMAJOR.MINOR.PATCH` tag
  pushes, validates tag/metadata/package versions, builds and tests in a
  separate non-OIDC job, publishes to TestPyPI (`testpypi` environment), then
  requires manual approval to publish the same artifact to PyPI (`pypi`
  environment) with PEP 740 attestations.
- Both workflows pass `actionlint` 1.7.12 and Python YAML parsing.

**Executed on 2026-12-29:** both prepared commits were pushed to `main`, CI
passed, the annotated `v1.0.0` tag was pushed, the Release workflow built and
published to TestPyPI successfully, and a clean external pip installation
passed all functional checks. The production job is waiting for manual
approval and no production upload occurred.

**Not performed (by design):** no production PyPI upload, no approval of the
`pypi` environment, no GitHub release, and no repository-settings changes.

### 1.1 Actual Release Execution Results (2026-12-29)

| Step | Result | Evidence |
| --- | --- | --- |
| Push prepared commits | Success | `b73521e..4d98a34` pushed to `origin/main`; local and `origin/main` both `4d98a34` |
| GitHub CI | Success | Run [`52495241847`](https://github.com/manodhithyaa-dev/NeuralPy/actions/runs/52495241847): Python 3.9–3.14 + package job all passed |
| GitHub environment check | Passed | `testpypi` exists; `pypi` has `required_reviewers` for `manodhithyaa-dev` (verified via GitHub API) |
| TestPyPI publisher check | Verified by successful OIDC upload | Pending publisher is not publicly listable; `testpypi.org/pypi/neuralpy-framework/json` was 404 before tagging and 200 after workflow publish |
| Tag creation and push | Success | Annotated `v1.0.0` tag object `b8c9be1c450856fe99c8d78a91f9e22af42ea17d`, peeled commit `4d98a349e5c853d55e840346827784bb4e5c52c8` |
| Release workflow | Build + TestPyPI success; production waiting | Run [`52495976524`](https://github.com/manodhithyaa-dev/NeuralPy/actions/runs/52495976524): build success, TestPyPI success, `Publish to PyPI (requires manual approval)` status `waiting` |
| TestPyPI project | Published | <https://test.pypi.org/project/neuralpy-framework/> returns HTTP 200; JSON API shows `neuralpy-framework` 1.0.0 with wheel and sdist |
| Production PyPI | Untouched | `https://pypi.org/pypi/neuralpy-framework/json` returns HTTP 404; production job not approved |

Uploaded TestPyPI artifacts (from `https://test.pypi.org/pypi/neuralpy-framework/json`):

| File | Size | SHA-256 |
| --- | ---: | --- |
| `neuralpy_framework-1.0.0-py3-none-any.whl` | 201,284 bytes | `eb53091502df6f585cd067de8a44a52f03af7a4b785864f4f3ad98dd4c7c0591` |
| `neuralpy_framework-1.0.0.tar.gz` | 205,824 bytes | `29b9a9c15fb268ae92ae734e7915354202240228437660269106a60b2917873f` |

Clean external installation (fresh venv `/tmp/neuralpy-test-release`, outside
the repository):

```bash
python3 -m venv /tmp/neuralpy-test-release
source /tmp/neuralpy-test-release/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install \
  --index-url https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple/ \
  neuralpy-framework==1.0.0
```

Install result: `neuralpy-framework-1.0.0` and `numpy-2.6.0` installed from
the configured indices; `pip check` reported no broken requirements;
`neuralpy.__version__ == "1.0.0"`; imported path
`/tmp/neuralpy-test-release/lib/python3.14/site-packages/neuralpy/__init__.py`
(not the local repository).

Functional verification in that environment passed all checks:

- Imported all major public modules: `neuralpy`, `layers`, `optimizers`,
  `losses`, `architectures`, `core`, `training`, `data`, `moe`, `parallel`,
  `profiling`, `utils` (all resolved from `site-packages`).
- Verified all **249** public exports and distribution metadata
  (`neuralpy-framework` 1.0.0, `Requires-Python >=3.9`, runtime `numpy>=1.24`,
  `py.typed` present, no `numpyforge` package).
- Created and trained a small MLP (3 epochs/4 epochs used across checks;
  final reported loss `0.4050322005373308`), ran inference, evaluation, and
  save/load with identical predictions.
- Verified native checkpoint round-trip and legacy NumPyForge metadata
  compatibility for both model archives (`"numpyforge"`) and training
  checkpoints (`"numpyforge.checkpoint"`), plus loading the original
  `legacy/iris_model.npz` fixture via `load_model_weights` (finite `(5, 3)`
  logits).
- Environment: Python 3.14.4, NumPy 2.6.0. Verification script:
  `/tmp/opencode/neuralpy_testpypi_verify.py`.

Production status: the Release workflow run `52495976524` has
`publish-pypi` job status `waiting`; it has **not** been approved, and no
production upload or release was performed. Leave it waiting for explicit
user approval.

## 2. Release Identity and Name Availability

PyPI JSON API checks were performed on 2026-12-29 using the official APIs:

| Name | PyPI (`pypi.org/pypi/<name>/json`) | TestPyPI (`test.pypi.org/pypi/<name>/json`) | Decision |
| --- | --- | --- | --- |
| `neuralpy` | HTTP 200 — occupied by unrelated `neuralpy` 1.3.0 (Jonathan N. Lee, `https://github.com/jon--lee/neuralpy`) | HTTP 404 | Not usable as distribution name |
| `neuralpy-framework` | HTTP 404 | HTTP 404 | **Approved and selected** |
| `neuralpy-ml` | HTTP 404 | HTTP 404 | Available alternative, not selected |
| `neuralpy-engine` | HTTP 404 | HTTP 404 | Available alternative, not selected |

User decision: distribution name **`neuralpy-framework`** for PyPI and
TestPyPI; import/package namespace remains **`neuralpy`**. No name was
registered, uploaded, or reserved automatically. After the 2026-12-29 release
run, `neuralpy-framework` version 1.0.0 exists on TestPyPI (production PyPI
remains HTTP 404).

Metadata now declares:

| Field | Value |
| --- | --- |
| `project.name` | `neuralpy-framework` |
| `project.version` | `1.0.0` |
| `neuralpy.__version__` | `1.0.0` |
| `requires-python` | `>=3.9` |
| Runtime dependency | `numpy>=1.24` (only runtime dependency) |
| License | MIT (`license = "MIT"`, `license-files = ["LICENSE"]`) |
| Build backend | `setuptools.build_meta` (`setuptools>=77.0`) |
| Package data | `neuralpy/py.typed` |
| Python classifiers | 3.9–3.14 |

The production version tag format is strict `vMAJOR.MINOR.PATCH` (for 1.0.0:
`v1.0.0`). The workflow rejects tags where the tag version,
`pyproject.toml` version, and `neuralpy.__version__` differ, and rejects any
distribution name other than `neuralpy-framework`.

## 3. Repository and Metadata Changes

Files added or changed for release preparation:

- **`pyproject.toml`**
  - Distribution name changed from `neuralpy` to `neuralpy-framework`
    (import package unchanged).
  - `dev` extra now includes `tomli>=2.0; python_version < '3.11'` so the
    packaging metadata test can read TOML on Python 3.9/3.10.
  - `build` extra now includes `twine>=5.0`.
- **`MANIFEST.in`**
  - Rewritten to produce a lean sdist: includes `LICENSE`, `README.md`,
    `pyproject.toml`, `neuralpy/py.typed` and package sources only.
  - Prunes `.github`, `.venv`, `audit`, `benchmarks`, `docs`, `examples`,
    `legacy`, and `tests`; excludes caches and bytecode.
- **`tests/test_packaging.py`**
  - Expects distribution name `neuralpy-framework`.
  - Uses `tomllib` with a `tomli` fallback on Python < 3.11 instead of
    skipping the metadata test.
- **`.github/workflows/ci.yml`**
  - Full Python 3.9–3.14 matrix: 3.9 on `ubuntu-22.04`, 3.10–3.14 on
    `ubuntu-latest`, with `fail-fast: false`.
  - Runs `compileall`, full pytest suite, all examples on each version.
  - Packaging job builds wheel/sdist, runs `twine check`, clean-installs both
    wheel and sdist and asserts import from `site-packages`.
- **`.github/workflows/release.yml`** (new)
  - Tag-push-only release workflow with separate `build`, `publish-testpypi`,
    and `publish-pypi` jobs. Detailed in section 8.
- **Documentation and changelog**
  - Updated `README.md`, `GETTING_STARTED.md`, `USAGE_GUIDE.md`,
    `DEVELOPMENT_SETUP.md`, `DEVELOPMENT_STATUS.md`, `CONTRIBUTING.md`,
    `FEATURES.md`, `ROADMAP.md`, `CHANGELOG.md`, and
    `docs/COMPATIBILITY.md`, `docs/PACKAGING_AND_DISTRIBUTION.md`,
    `docs/RELEASE_GUIDE.md`, `docs/FAQ.md`, `docs/KNOWN_LIMITATIONS.md`,
    `docs/PROJECT_STRUCTURE.md`, `docs/TEST_COVERAGE.md`,
    `docs/TESTING_GUIDE.md` to reflect the new distribution name, artifact
    filenames, verified matrix, test count (792), lean sdist, and Trusted
    Publishing flow.
- **Not changed:** public APIs, layer/optimizer behavior, legacy files under
  `legacy/`, historical audit reports, and repository settings. No tests were
  skipped or weakened.

## 4. CI Fix and Python 3.9–3.14 Verification

**Problem:** the previous CI matrix ran all Python versions on
`ubuntu-latest`; current `ubuntu-latest` images no longer provide Python 3.9
through `actions/setup-python`.

**Fix:** `ci.yml` now uses an explicit matrix `include`:

| Python | Runner |
| --- | --- |
| 3.9 | `ubuntu-22.04` |
| 3.10 | `ubuntu-latest` |
| 3.11 | `ubuntu-latest` |
| 3.12 | `ubuntu-latest` |
| 3.13 | `ubuntu-latest` |
| 3.14 | `ubuntu-latest` |

All six versions remain covered; none were dropped. The workflow was also
exercised locally using official `python:3.x-slim` Docker images. Each run
used `pip install -e ".[dev,build]"` with normal dependency resolution,
`python -m compileall -q neuralpy`, the full pytest suite, and all 8 examples.
Results:

| Python | NumPy (resolved) | Test result | Examples | Log marker |
| --- | --- | --- | --- | --- |
| 3.9.25 | 2.0.2 | 792 passed in 8.52s | 8/8 pass | `MATRIX_OK` |
| 3.10.22 | 2.2.6 | 792 passed in 10.81s | 8/8 pass | `MATRIX_OK` |
| 3.11.18 | 2.4.6 | 792 passed in 10.09s | 8/8 pass | `MATRIX_OK` |
| 3.12.16 | 2.6.0 | 792 passed in 9.56s | 8/8 pass | `MATRIX_OK` |
| 3.13.18 | 2.6.0 | 792 passed | 8/8 pass | `MATRIX_OK` |
| 3.14.11 | 2.6.0 | 792 passed | 8/8 pass | `MATRIX_OK` |

Local `.venv` (Python 3.14.4, NumPy 2.5.5, pytest 9.2.0): `792 passed in
6.00s`; all 8 examples also pass locally (`autoencoder_vae`, `classification_mlp`,
`cnn_demo`, `iris_legacy`, `moe_demo`, `parallel_training`,
`pruning_quantization_profiling`, `regression_mlp`).

The declared lower bound `numpy>=1.24` was not independently executed; the
oldest resolved version in the matrix was NumPy 2.0.2 on Python 3.9.

## 5. Test, Example, and Static Check Results

- Full test suite: **792 passed** (includes `tests/test_rebranding.py` with 5
  regression tests for namespace/logger/thread behavior and legacy archive
  formats).
- Examples: **8/8 pass** on local `.venv` and on each of the six container
  versions.
- Static checks configured in the repository: `python -m compileall -q
  neuralpy` — passes locally and on all six container versions. No
  Ruff/Flake8/mypy/Black/isort configuration exists, so none were presented as
  required checks.
- Packaging metadata test on Python 3.9/3.10 now runs (via `tomli`) instead of
  skipping.
- `git diff --check` — no whitespace errors.
- `actionlint 1.7.12` on both workflow files — no findings.
- Workflow YAML parses with PyYAML (`on` is parsed as boolean `True` by YAML
  1.1; GitHub uses YAML 1.2 semantics, and actionlint validated the workflow
  triggers).
- Tag/version validation logic tested locally: `v1.0.0` accepted for
  distribution `neuralpy-framework` version `1.0.0`; `v1.0`, `v1.0.0rc1`,
  `v1.0.0.4`, and `release-1.0.0` rejected.

## 6. Build Artifact Inspection

Build command (`.venv`, Python 3.14.4, setuptools 84.2.1, build 1.6.1):

```bash
rm -rf dist build
.venv/bin/python -m build
.venv/bin/python -m twine check dist/*
```

Artifacts produced in `dist/` (ignored by Git):

| Artifact | Size | SHA-256 |
| --- | ---: | --- |
| `neuralpy_framework-1.0.0-py3-none-any.whl` | 201,255 bytes | `202f512728e90e32d778470c33a019ab2076fd5619968c078616d6f506631d71` |
| `neuralpy_framework-1.0.0.tar.gz` | 206,558 bytes | `b8ea24dc03542d43b8f193ccd82bc9ba0aa2ffac2f0f174fec3066c93bd6e464` |

Both artifacts passed `twine check`.

**Wheel contents:** 84 entries. The `neuralpy/` package (all subpackages),
`neuralpy/py.typed`, `neuralpy_framework-1.0.0.dist-info/{METADATA,WHEEL,
RECORD,top_level.txt,licenses/LICENSE}`. No `tests/`, `docs/`, `examples/`,
`benchmarks/`, `audit/`, `legacy/`, `.github/` or `.venv/` entries.

**Wheel metadata:** `Name: neuralpy-framework`, `Version: 1.0.0`,
`Summary: A lightweight, modular neural network framework built on NumPy.`,
`Requires-Python: >=3.9`, `License-Expression: MIT`, `Description-Content-Type:
text/markdown`, project URLs for Homepage/Repository/Issues, and long
description from `README.md`. `Requires-Dist` entries:

```text
numpy>=1.24
pytest>=7.0; extra == "dev"
tomli>=2.0; python_version < "3.11" and extra == "dev"
build>=1.0; extra == "build"
twine>=5.0; extra == "build"
wheel; extra == "build"
setuptools>=77.0; extra == "build"
```

**Sdist contents:** 104 tar entries under `neuralpy_framework-1.0.0/`,
containing `neuralpy/` sources, `neuralpy/py.typed`, `LICENSE`, `README.md`,
`pyproject.toml`, `PKG-INFO` and setuptools-generated `setup.cfg`/
`neuralpy_framework.egg-info/`, plus `MANIFEST.in`. No `tests/`, `docs/`,
`examples/`, `benchmarks/`, `audit/`, `legacy/`, `.github/` or `.venv/`
entries. The sdist is sufficient to build and install the package.

## 7. Clean-Install Verification (Wheel and Sdist)

Verification script: `/tmp/opencode/neuralpy_release/verify_install.py`
(executed from outside the repository so imports resolve to the clean venv's
`site-packages`, not the source tree). The wheel and sdist were installed
separately with normal dependency resolution (`pip install <artifact>`),
followed by `pip check`.

| Environment | Artifact | Result |
| --- | --- | --- |
| Python 3.14.4 fresh venv (`wheelenv`) | wheel | `pip check` clean; NumPy 2.6.0 resolved; `INSTALL_VERIFICATION_OK` |
| Python 3.14.4 fresh venv (`sdistenv`) | sdist | `pip check` clean; NumPy 2.6.0 resolved; `INSTALL_VERIFICATION_OK` |
| Python 3.9.25 container fresh venv | wheel | `pip check` clean; NumPy 2.0.2 resolved; `INSTALL_VERIFICATION_OK` |
| Python 3.9.25 container fresh venv | sdist | `pip check` clean; NumPy 2.0.2 resolved; `INSTALL_VERIFICATION_OK` |

What the smoke script verified in each environment:

- `neuralpy` imported from `site-packages`, version `1.0.0`, `py.typed`
  present, `numpyforge` not importable.
- Installed distribution metadata: `neuralpy-framework` 1.0.0,
  `Requires-Python >=3.9`, runtime `numpy>=1.24` (pytest not installed as a
  runtime dependency, only listed as an extra), `packages_distributions()`
  mapping where supported by Python, and 249 public top-level exports all
  present.
- `MLP` creation, training (4 epochs), inference, evaluation, save/load
  round-trip with identical predictions, and `"format": "neuralpy"` metadata.
- Rewritten legacy metadata `"format": "numpyforge"` archive loaded
  successfully with identical predictions.
- `Sequential`/`Dense`/`ReLU`/`Adam`/`MSE` training checkpoint round-trip with
  `"format": "neuralpy.checkpoint"`.
- Legacy `"numpyforge.checkpoint"` metadata (including nested model
  `"numpyforge"`) loaded into a fresh model with matching predictions,
  optimizer state, epoch, history, and extra values.
- Original `legacy/iris_model.npz` fixture loaded via `load_model_weights`
  into the legacy layer layout and produced finite `(5, 3)` logits.

The Python 3.9 run initially failed only because the verification script used
a Python 3.10+ helper (`importlib.metadata.packages_distributions`); the
script was guarded for Python 3.9 and both wheel and sdist verification then
passed. This was a test-script portability issue, not a package failure.

## 8. Release Workflow and Trusted Publishing Configuration

`.github/workflows/release.yml`:

- **Trigger:** `push.tags: ["v[0-9]*.[0-9]*.[0-9]*"]` only. No branches, no
  `pull_request`, no `workflow_dispatch`, so ordinary pushes and manual runs
  cannot publish.
- **Top-level permissions:** `contents: read` only.
- **`build` job (`ubuntu-latest`, Python 3.14, no OIDC):**
  1. Installs `.[dev,build]`.
  2. Validates `GITHUB_REF_NAME` matches `vMAJOR.MINOR.PATCH`, matches
     `pyproject.toml` version and `neuralpy.__version__`, and distribution
     name is `neuralpy-framework`.
  3. Runs full pytest suite and all examples.
  4. Builds sdist and wheel with `python -m build`.
  5. Runs `python -m twine check dist/*`.
  6. Installs the wheel in a clean venv and verifies import from
     `site-packages`.
  7. Uploads `dist/` as artifact `python-package-distributions`
     (`actions/upload-artifact@v7`, `if-no-files-found: error`, 7-day
     retention).
- **`publish-testpypi` job:**
  - `needs: build`, `environment: { name: testpypi, url: https://test.pypi.org/p/neuralpy-framework }`.
  - Job-level `permissions: { id-token: write }` only for this publishing job.
  - Downloads artifact with `actions/download-artifact@v8`.
  - Uses `pypa/gh-action-pypi-publish@release/v1` with
    `repository-url: https://test.pypi.org/legacy/`, `packages-dir: dist`,
    `attestations: true`.
- **`publish-pypi` job:**
  - `needs: [build, publish-testpypi]`, so TestPyPI must succeed first.
  - `environment: { name: pypi, url: https://pypi.org/p/neuralpy-framework }`.
  - Job-level `permissions: { id-token: write }` only for this publishing job.
  - Downloads the same artifact and publishes with
    `pypa/gh-action-pypi-publish@release/v1`, `packages-dir: dist`,
    `attestations: true`, to the default production PyPI endpoint.

Trusted Publishing / security properties:

- No API tokens, passwords, usernames or repository secrets are referenced.
- Only publishing jobs have `id-token: write`; the build job has no OIDC
  permission, so build steps cannot mint publishable OIDC tokens.
- Production publication uses the separate protected `pypi` environment,
  which must be configured with required reviewers (manual approval gate) in
  GitHub repository settings. TestPyPI publication uses the separate
  `testpypi` environment.
- `pypa/gh-action-pypi-publish@release/v1` was verified to exist upstream and
  supports `attestations: true` (PEP 740 attestations generated under Trusted
  Publishing); `release/v1` is the official tracked release branch.
- Actions used: `actions/checkout@v4`, `actions/setup-python@v5`,
  `actions/upload-artifact@v7`, `actions/download-artifact@v8`,
  `pypa/gh-action-pypi-publish@release/v1` — all tags/branches exist upstream.
- Workflow configuration was statically validated with `actionlint 1.7.12`
  and YAML parsing; tag-validation logic was executed locally for valid and
  invalid tag forms.

**Verified end-to-end on 2026-12-29:** the `v1.0.0` tag run completed the
build job and the TestPyPI OIDC Trusted Publishing upload successfully
(wheel and sdist are retrievable from TestPyPI). The production publishing
job is waiting at the protected `pypi` environment approval gate and has not
been run; production PyPI upload and production-index attestation appearance
therefore remain unverified.

## 9. Workflow Validation and Security Review

- `actionlint .github/workflows/ci.yml .github/workflows/release.yml`:
  exit 0, no diagnostics.
- YAML syntax: both workflow files parse successfully.
- Trigger audit: `release.yml` has only `on.push.tags`; no branch,
  pull-request, or manual-dispatch path.
- Permission audit: `id-token: write` appears only on `publish-testpypi` and
  `publish-pypi`; build has default read permissions only.
- Secret audit: no `secrets.*` references and no token/password inputs in
  either workflow.
- Environment audit: `testpypi` and `pypi` are distinct environments, matching
  the separate pending-publisher entries required on TestPyPI and PyPI.
- Version/tag audit: workflow validates tag format, distribution name, and
  equality of tag, `pyproject.toml`, and package versions.
- Artifact integrity: publishing jobs download the artifact built once by the
  build job and do not rebuild.
- Repository state: the prepared commits and annotated tag `v1.0.0` were
  pushed to `origin`; no GitHub release was created; no production approval or
  production upload occurred.

## 10. Manual Configuration Required (GitHub and PyPI/TestPyPI)

These steps are intentionally outside the repository. They were completed by
the repository owner before the 2026-12-29 TestPyPI release (the `pypi`
required-reviewer rule was verified through the GitHub API; TestPyPI Trusted
Publishing was verified by the successful OIDC upload):

1. **Create GitHub environments** (Settings → Environments):
   - `testpypi`: no secrets required; optionally restrict deployment branches
     and tags to tags matching `v*` (or a stricter version-tag rule).
   - `pypi`: add **Required reviewers** (at least one reviewer; enable
     **Prevent self-review** if a second approver is desired) and restrict
     deployment branches/tags to tags matching `v*`. This provides the manual
     production approval gate.
   - Do not add API tokens or password secrets.
2. **Add a PyPI pending Trusted Publisher** (production <https://pypi.org/>,
   Account settings → Publishing, <https://pypi.org/manage/account/publishing/>):
   - PyPI Project Name: `neuralpy-framework`
   - Owner: `manodhithyaa-dev`
   - Repository name: `NeuralPy`
   - Workflow name: `release.yml`
   - Environment name: `pypi`
3. **Add a TestPyPI pending Trusted Publisher** (separate account settings at
   <https://test.pypi.org/manage/account/publishing/>):
   - PyPI Project Name: `neuralpy-framework`
   - Owner: `manodhithyaa-dev`
   - Repository name: `NeuralPy`
   - Workflow name: `release.yml`
   - Environment name: `testpypi`
4. **Review and push the release commit(s)** to `origin/main` (or your chosen
   release commit), and confirm the reviewed commit's `pyproject.toml` and
   `neuralpy/__init__.py` both say `1.0.0`.
5. Confirm no API tokens are stored in repository secrets or files.

## 11. Exact First Release Commands (TestPyPI then Production)

**Execution status:** section 11.1 was executed on 2026-12-29 and the
annotated `v1.0.0` tag already exists on `origin`. Do not recreate the tag.
Section 11.2 (production approval) has **not** been executed; the production
job is waiting for explicit approval.

### 11.1 First TestPyPI release (already executed)

```bash
cd /home/manodhithyaa/Downloads/neural_networks

# Confirm exact commit and version consistency before tagging.
git status --short
git log -1 --oneline
grep '^version = ' pyproject.toml
grep '^__version__' neuralpy/__init__.py

# Create and push the annotated release tag (the only workflow trigger).
git tag -a v1.0.0 -m "NeuralPy 1.0.0"
git push origin v1.0.0

# Watch build -> TestPyPI publication; production waits at the pypi approval gate.
gh run list --workflow release.yml --limit 5
gh run watch
```

Do **not** approve the production deployment yet. Validate TestPyPI from a
clean environment outside the repository:

```bash
python -m venv /tmp/neuralpy-testpypi-venv
/tmp/neuralpy-testpypi-venv/bin/python -m pip install --upgrade pip
/tmp/neuralpy-testpypi-venv/bin/python -m pip install \
  --index-url https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple/ \
  neuralpy-framework==1.0.0

cd /tmp
/tmp/neuralpy-testpypi-venv/bin/python - <<'PY'
import importlib.metadata as metadata
import numpy as np
import neuralpy
from neuralpy import MLP

assert metadata.version("neuralpy-framework") == "1.0.0"
assert neuralpy.__version__ == "1.0.0"
assert "site-packages" in neuralpy.__file__, neuralpy.__file__

rng = np.random.default_rng(0)
X = rng.normal(size=(64, 4))
y = (X[:, 0] + X[:, 1] > 0).astype(int)
model = MLP(
    input_dim=4, output_dim=2, hidden_dims=(8,),
    loss="cross_entropy", optimizer="adam", lr=0.01, seed=0,
)
model.fit(X[:48], y[:48], epochs=3, batch_size=8, verbose=0, seed=0)
assert model.predict(X[48:]).shape == (16, 2)
print("TestPyPI validation OK:", neuralpy.__version__, neuralpy.__file__)
PY
```

TestPyPI project page: <https://test.pypi.org/project/neuralpy-framework/>.
If validation fails, do **not** approve production; fix the issue and use a
new version (an uploaded version cannot be reused on that index).

### 11.2 Production PyPI release (pending approval — not executed)

After the TestPyPI validation passes, approve the pending `pypi` deployment
for that same workflow run:

```bash
gh run list --workflow release.yml --limit 5
gh run view "$(gh run list --workflow release.yml --limit 1 --json databaseId --jq '.[0].databaseId')" --web
```

In the browser, under **Review deployments**, select the `pypi` environment
and click **Approve and deploy**. The `publish-pypi` job publishes the same
artifact to <https://pypi.org/project/neuralpy-framework/> with Trusted
Publishing and PEP 740 attestations. No `twine upload` and no API token are
used.

Verify the production install in another clean environment:

```bash
python -m venv /tmp/neuralpy-pypi-venv
/tmp/neuralpy-pypi-venv/bin/python -m pip install --upgrade pip
/tmp/neuralpy-pypi-venv/bin/python -m pip install neuralpy-framework==1.0.0
cd /tmp
/tmp/neuralpy-pypi-venv/bin/python -c "import importlib.metadata as m, neuralpy; print(m.version('neuralpy-framework'), neuralpy.__version__, neuralpy.__file__)"
```

Expected: `1.0.0 1.0.0` and a path under `site-packages`.

If starting from a commit whose tag has not been pushed, the tag commands are
the same as section 11.1:

```bash
git tag -a v1.0.0 -m "NeuralPy 1.0.0"
git push origin v1.0.0
gh run watch
```

## 12. Limitations, Residual Risks, and Release Status

- **Manual external setup was required and completed** before the release:
  GitHub environments/reviewer rules and TestPyPI/PyPI Trusted Publishers
  (section 10). The `pypi` required-reviewer rule was verified via the GitHub
  API; TestPyPI OIDC upload succeeded.
- **TestPyPI publication was executed and verified**; production publication
  has **not** been executed. The production `publish-pypi` job is waiting for
  manual approval, and production PyPI remains untouched (HTTP 404).
- **Declared NumPy lower bound not independently exercised:** packages
  resolved NumPy 2.0.2–2.6.0 across the tested Python versions; `numpy>=1.24`
  remains the declared dependency (no evidence of incompatibility; just not
  tested below 2.0.2).
- **Python 3.9 CI depends on `ubuntu-22.04`:** if GitHub retires
  `ubuntu-22.04`, the Python 3.9 matrix entry will need an alternate runner
  image or version strategy.
- **No type checker/linter/formatter is configured**, so `compileall` plus
  the test suite are the available static checks.
- **Legacy standalone scripts** under `legacy/` are not shipped in the wheel
  or lean sdist and `legacy/main.py` still requires `datasets` and network
  access; compatibility loading of legacy checkpoints and fixtures remains
  verified.
- **Historical documentation:** `DEVELOPMENT_STATUS.md` retains its earlier
  Phase 13 log (e.g., 487-test historical snapshots and old artifact names)
  with a release-preparation note at the top; those historical entries are
  not current release instructions.
- **Published status:** `neuralpy-framework` 1.0.0 is published on TestPyPI
  and verified by clean pip installation. Production PyPI has not been
  uploaded to; the production job is waiting at the `pypi` approval gate.
  No GitHub release was created.

**Conclusion:** the first TestPyPI release completed successfully and was
verified externally. The only remaining release step is explicit user
approval of the waiting production deployment, which has intentionally not
been performed.

# Release Guide

This checklist describes how to cut a NeuralPy release using PyPI Trusted
Publishing through GitHub Actions OIDC. No long-lived PyPI API tokens or
passwords are used or stored in the repository.

Companion documents: [packaging and distribution](PACKAGING_AND_DISTRIBUTION.md),
[CHANGELOG](../CHANGELOG.md), [ROADMAP](../ROADMAP.md), the
[README](../README.md), and the
[PyPI release readiness report](../audit/PYPI_RELEASE_READINESS_REPORT.md).

## 0. Release identity and policy

| Item | Value |
| --- | --- |
| PyPI distribution name | `neuralpy-framework` |
| Python import name | `neuralpy` |
| Current version | `2.0.0rc2` |
| Release tag format | `vMAJOR.MINOR.PATCH` (for example `v1.0.0`) |
| Release workflow | `.github/workflows/release.yml` |
| TestPyPI environment | `testpypi` |
| Production PyPI environment | `pypi` (opt-in via `ENABLE_PRODUCTION_PYPI`, plus required reviewer approval) |

The PyPI name `neuralpy` is already occupied by an unrelated project, so this
repository uses the distribution name `neuralpy-framework`. The import package
remains `neuralpy`.

A release is triggered **only** by pushing a version tag matching
`vMAJOR.MINOR.PATCH`. Ordinary branch pushes, pull requests and manual
`workflow_dispatch` runs cannot publish anything. Before building, the workflow
checks that the tag version, `pyproject.toml` version and
`neuralpy.__version__` are identical and that the distribution name is
`neuralpy-framework`.

## 1. One-time GitHub and PyPI configuration (manual)

These settings are account/repository configuration and are intentionally not
created or changed by repository code.

### 1.1 GitHub environments and approval

In the GitHub repository, open **Settings → Environments** and create:

1. **`testpypi`** — no secrets are required. Optionally add deployment branch
   and tag rules restricted to tags matching `v*`.
2. **`pypi`** — add **Required reviewers** (at least your own GitHub account)
   and enable **Prevent self-review** if you want a second approver. Add
   deployment branch and tag rules restricted to tags matching `v*`.

The required reviewer on `pypi` is what provides the manual approval gate:
the `publish-pypi` job waits until a reviewer approves the deployment. In
addition, the workflow job is guarded by the repository variable
`ENABLE_PRODUCTION_PYPI == 'true'`; leave that variable unset/false for
TestPyPI-only releases such as `v1.0.2`. Do not add `PYPI_API_TOKEN` or any
password secret; Trusted Publishing uses OIDC.

### 1.2 PyPI Trusted Publisher

Sign in to <https://pypi.org/>, then open
**Account settings → Publishing** (or
<https://pypi.org/manage/account/publishing/>) and ensure a Trusted Publisher
exists with exactly (a pending publisher becomes a normal publisher after the
first successful upload; the production `pypi` job for `v1.0.1` is still
waiting for environment approval, and `v1.0.2` skips it via the opt-in guard):

| Field | Value |
| --- | --- |
| PyPI Project Name | `neuralpy-framework` |
| Owner | `manodhithyaa-dev` |
| Repository name | `NeuralPy` |
| Workflow name | `release.yml` |
| Environment name | `pypi` |

The workflow filename is `release.yml` (not the full path), matching
`.github/workflows/release.yml`.

### 1.3 TestPyPI Trusted Publisher

TestPyPI is a separate index with separate account settings. Sign in to
<https://test.pypi.org/>, open **Account settings → Publishing** (or
<https://test.pypi.org/manage/account/publishing/>) and ensure a Trusted
Publisher exists with (active and exercised by the `v1.0.0`, `v1.0.1`
and `v1.0.2` releases):

| Field | Value |
| --- | --- |
| PyPI Project Name | `neuralpy-framework` |
| Owner | `manodhithyaa-dev` |
| Repository name | `NeuralPy` |
| Workflow name | `release.yml` |
| Environment name | `testpypi` |

The two publishers are deliberately separate: TestPyPI uses environment
`testpypi` and the `https://test.pypi.org/legacy/` repository URL, while
production PyPI uses environment `pypi` and the default PyPI endpoint.

### 1.4 Verify configuration before tagging

- Confirm the four publisher fields above on both indices.
- Confirm the repository has both environments and `pypi` has required
  reviewers and tag restrictions.
- Confirm the tag's commit is the reviewed commit and `pyproject.toml` /
  `neuralpy/__init__.py` both contain the current version (`2.0.0rc2`).
- Confirm no API tokens are stored in repository secrets or files.
- Confirm the exact commit is on `origin/main` if that is your release policy.

## 2. Release workflow design

`.github/workflows/release.yml` has three jobs:

1. **`build`** (no OIDC permission): validates the tag/version, runs the full
   pytest suite, runs all examples, builds the sdist and wheel with
   `python -m build`, runs `python -m twine check dist/*`, smoke-tests the
   wheel in a clean virtual environment, and uploads the distributions as the
   `python-package-distributions` workflow artifact.
2. **`publish-testpypi`** (`environment: testpypi`,
   `permissions: id-token: write`): downloads the artifact and publishes to
   TestPyPI with `pypa/gh-action-pypi-publish@release/v1`.
3. **`publish-pypi`** (`environment: pypi`,
   `permissions: id-token: write`, `if: vars.ENABLE_PRODUCTION_PYPI == 'true'`):
   skipped unless production publication is explicitly enabled; when enabled,
   it waits for the `pypi` environment reviewer, then downloads the same
   artifact and publishes to production PyPI. It depends on the TestPyPI job
   succeeding.

Only the two publishing jobs have `id-token: write`; the top level has only
`contents: read`. Both publish steps explicitly enable PEP 740 build
attestations (`attestations: true`), which the action generates through
Trusted Publishing. No passwords, tokens or repository secrets are referenced.

## 3. Local preflight (no publishing)

Run from a clean checkout on the release commit:

```bash
python -m pip install -e ".[dev,build]"
python -m pytest -q
for example in examples/*.py; do python "$example"; done
rm -rf dist build
python -m build
python -m twine check dist/*
```

Expected artifacts:

- `dist/neuralpy_framework-2.0.0rc2-py3-none-any.whl`
- `dist/neuralpy_framework-2.0.0rc2.tar.gz`

`dist/` is ignored by Git and must not be committed.

## 4. TestPyPI release record — `v1.0.2` and historical releases

> **v1.0.2 release status (2026-12-31):** `v1.0.2` is the performance-focused
> patch release on top of `v1.0.1`. Its version is `1.0.2` in `pyproject.toml`
> and `neuralpy.__version__`; the tag `v1.0.2` triggers build, `twine check`,
> full tests, examples and TestPyPI publication. Production publication is
> intentionally disabled (`ENABLE_PRODUCTION_PYPI` unset). Local verification:
> **875 passed**, 8/8 examples, clean wheel/sdist smoke checks. After
> publication, TestPyPI `1.0.2` is installed in a fresh virtual environment and
> functionally checked.

> **Historical release record (2026-12-29):** both `v1.0.0` and `v1.0.1` are tagged and
> published to TestPyPI. The `v1.0.1` tag is at commit `64a0c5c`; its remote CI
> compatibility workflow passed all 9 matrix jobs plus the package job, and the
> Release workflow passed the build job and TestPyPI publication. TestPyPI
> `1.0.1` was verified in a fresh virtual environment (wheel and sdist, `pip
> check` clean, 249 exports, training/serialization/checkpoint/MoE/numerical
> smoke checks). The production `pypi` approval job remains waiting and
> production PyPI is untouched for both versions.
>
> The commands below record the completed `v1.0.0` TestPyPI release as a
> historical template. To repeat for a newer version, substitute its tag and
> pin (for example `v1.0.2` and `neuralpy-framework==1.0.2`); do not reuse an
> already-published version.

Do not run these commands until the manual configuration in section 1 is in
place and the release commit is reviewed. They create and push a release tag;
the tag push is the only trigger for the workflow.

```bash
# 1. Confirm the exact release commit and version.
git status --short
git log -1 --oneline
grep '^version = ' pyproject.toml
grep '^__version__' neuralpy/__init__.py

# 2. Create the annotated version tag and push it.
git tag -a v1.0.2 -m "NeuralPy 1.0.2"
git push origin v1.0.2

# 3. Watch the Release workflow (build -> TestPyPI; production skipped unless opt-in).
gh run list --workflow release.yml --limit 5
gh run watch
```

Pushing `v1.0.2` runs the build job and then publishes the artifacts to
TestPyPI automatically. The production job is skipped because
`ENABLE_PRODUCTION_PYPI` is not enabled, so nothing is published to production
PyPI. Validate TestPyPI first.

Install the uploaded package from TestPyPI in a clean virtual environment
outside the repository (NumPy is resolved from production PyPI via
`--extra-index-url`):

```bash
python -m venv /tmp/neuralpy-testpypi-venv
/tmp/neuralpy-testpypi-venv/bin/python -m pip install --upgrade pip
/tmp/neuralpy-testpypi-venv/bin/python -m pip install \
  --index-url https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple/ \
  neuralpy-framework==1.0.2

cd /tmp
/tmp/neuralpy-testpypi-venv/bin/python - <<'PY'
import importlib.metadata as metadata
import numpy as np
import neuralpy
from neuralpy import MLP

assert metadata.version("neuralpy-framework") == "1.0.2"
assert neuralpy.__version__ == "1.0.2"
assert "site-packages" in neuralpy.__file__

rng = np.random.default_rng(0)
X = rng.normal(size=(64, 4))
y = (X[:, 0] + X[:, 1] > 0).astype(int)
model = MLP(input_dim=4, output_dim=2, hidden_dims=(8,), loss="cross_entropy", optimizer="adam", lr=0.01, seed=0)
model.fit(X[:48], y[:48], epochs=3, batch_size=8, verbose=0, seed=0)
assert model.predict(X[48:]).shape == (16, 2)
print("TestPyPI validation OK:", neuralpy.__version__, neuralpy.__file__)
PY
```

The TestPyPI project page is
<https://test.pypi.org/project/neuralpy-framework/>. If validation fails, do
not approve the production deployment; fix the issue and use a new version
(never overwrite an already uploaded version on the index).

## 5. Production PyPI release — opt-in exact steps

Production publishing is disabled for `v1.0.2`. Only after a later release is
explicitly intended for production PyPI should a maintainer set the repository
variable `ENABLE_PRODUCTION_PYPI` to `true`, rerun/trigger the tagged release,
validate TestPyPI, and then approve the `pypi` environment deployment. With the
variable unset, `publish-pypi` is skipped entirely. When enabled, approve the
pending production deployment for the same workflow run via **Review
deployments**:

```bash
gh run list --workflow release.yml --limit 5
gh run view "$(gh run list --workflow release.yml --limit 1 --json databaseId --jq '.[0].databaseId')" --web
```

Then in the browser, select the `pypi` environment → **Approve and deploy**.
The `publish-pypi` job publishes the already-built, TestPyPI-validated
artifact to <https://pypi.org/project/neuralpy-framework/> with Trusted
Publishing and PEP 740 attestations. No `twine upload` command and no API token
are used.

If you are starting from a commit whose tag has not yet been pushed, use the
same pattern as section 4 with the actual new version (the `v1.0.0` pins below
are placeholders and the production verify command should use the new version):

```bash
git status --short
git log -1 --oneline
git tag -a v1.0.0 -m "NeuralPy 1.0.0"
git push origin v1.0.0
gh run watch
```

Then verify the production installation in another clean environment:

```bash
python -m venv /tmp/neuralpy-pypi-venv
/tmp/neuralpy-pypi-venv/bin/python -m pip install --upgrade pip
/tmp/neuralpy-pypi-venv/bin/python -m pip install neuralpy-framework==1.0.0
cd /tmp
/tmp/neuralpy-pypi-venv/bin/python -c "import importlib.metadata as m, neuralpy; print(m.version('neuralpy-framework'), neuralpy.__version__, neuralpy.__file__)"
```

Expected: `1.0.0 1.0.0` and an import path under `site-packages`.

## 6. Post-release

- Update the [CHANGELOG](../CHANGELOG.md) entry from unreleased to the release
  date.
- Confirm the [ROADMAP](../ROADMAP.md) reflects what shipped.
- Announce the release where appropriate.
- Never reuse or overwrite a published version; publish fixes as a new patch
  release.

## Rollback

PyPI does not allow replacing an uploaded version. If a release is broken,
**yank** the affected files on PyPI (or TestPyPI), fix the issue on a new
commit, bump the version, and repeat the release process with a new tag. Do not
force-push or delete history.

# Release Guide

This checklist describes how to cut a NeuralPy release. It is written against
the repository at version `1.0.0` and deliberately avoids naming a specific
package registry or any credentials — adapt the upload step to whatever index
you publish to.

Companion documents: [packaging and distribution](PACKAGING_AND_DISTRIBUTION.md),
[CHANGELOG](../CHANGELOG.md), [ROADMAP](../ROADMAP.md) and the
[README](../README.md).

## 0. Prerequisites

- A clean checkout of the repository.
- Confirm the target package index name is available. As of 2026-12-29 the
  PyPI name `neuralpy` is already used by an unrelated project; do not run
  `twine upload` under that name without resolving the conflict.
- A Python environment with the build extras installed:

  ```bash
  python -m venv .venv
  source .venv/bin/activate          # Windows: .venv\Scripts\activate
  pip install -e ".[dev,build]"
  ```

- The version in [`pyproject.toml`](../pyproject.toml) (`version = "1.0.0"`)
  matches the top entry in the [CHANGELOG](../CHANGELOG.md).

## 1. Run the test suite

```bash
python -m pytest tests -q
```

All tests must pass, including the remediation regression tests in
`tests/test_remediation_regressions.py` and
`tests/test_integration_remediation.py`.

## 2. Byte-compile and run the examples

```bash
python -m compileall -q neuralpy
python examples/iris_legacy.py
python examples/regression_mlp.py
python examples/classification_mlp.py
python examples/cnn_demo.py
python examples/autoencoder_vae.py
python examples/moe_demo.py
python examples/parallel_training.py
python examples/pruning_quantization_profiling.py
```

Every example should run to completion from the repository root.

## 3. Build the distributions

```bash
rm -rf build dist
python -m build
```

This produces:

- `dist/neuralpy-1.0.0-py3-none-any.whl`
- `dist/neuralpy-1.0.0.tar.gz`

See [packaging and distribution](PACKAGING_AND_DISTRIBUTION.md) for what each
artifact contains.

## 4. Inspect the artifacts

- Confirm the wheel is tagged `py3-none-any` (pure Python) and that it contains
  `neuralpy/py.typed` and the MIT license in its metadata.
- Confirm the sdist contains the files listed in
  [`MANIFEST.in`](../MANIFEST.in) (docs, examples, benchmarks, tests and the
  `legacy/` compatibility fixtures).
- Check that neither artifact contains generated caches (`__pycache__`,
  `.pytest_cache`) or the local virtual environment.

## 5. Install and verify in a clean environment

Create a fresh virtual environment **outside** the repository so the installed
package is exercised rather than the source tree:

```bash
python -m venv /tmp/nf-release-venv
/tmp/nf-release-venv/bin/pip install dist/neuralpy-1.0.0-py3-none-any.whl
/tmp/nf-release-venv/bin/python -c "import neuralpy as nf; print(nf.__version__)"
```

Expected output: `1.0.0`. Then run a short smoke test (build an `MLP`, fit it,
predict and evaluate) from a directory that is not the repository root to prove
the package resolves from `site-packages`.

## 6. Verify the source distribution

```bash
tar -tzf dist/neuralpy-1.0.0.tar.gz | head
```

Optionally extract it into a temporary directory, install it and run the test
suite from the extracted tree to confirm the sdist is self-contained.

## 7. Tag the release

```bash
git tag -a v1.0.0 -m "NeuralPy 1.0.0"
git push origin v1.0.0
```

Use the same version string as `pyproject.toml` and the CHANGELOG.

## 8. Upload

Upload the wheel and sdist to your chosen index using your normal tooling
(for example `twine upload dist/*`). Supply credentials from your own secure
store — never commit them to the repository. If the project is not published to
a public index, distribute the built artifacts directly.

## 9. Post-release

- Update the CHANGELOG entry from "unreleased" to the release date.
- Confirm the [ROADMAP](../ROADMAP.md) reflects what shipped and what is next.
- Announce the release wherever the project is discussed.

## Rollback

If a release is broken, delete the tag, remove the uploaded artifacts where the
index allows it, fix the issue on a branch, and repeat from step 1 with a new
version number. Do not silently overwrite a published version.

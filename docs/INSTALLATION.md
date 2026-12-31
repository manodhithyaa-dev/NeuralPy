# Installation

This page covers installing NeuralPy 2.0.0rc2 for normal use, installing the
current TestPyPI release in an isolated environment, and setting up an editable
checkout for development.

## Requirements

| Requirement | Supported / verified |
| --- | --- |
| Python | `>=3.9` (tested on Python 3.9–3.14) |
| NumPy | `>=1.24` (tested with NumPy 1.24.0–2.6.0 across the compatibility matrix) |
| Operating system | Any platform supported by Python and NumPy; the wheel is pure Python (`py3-none-any`) |
| Other runtime dependencies | None |

`pytest` is optional and only needed to run the test suite. Building wheels and
source distributions needs the optional `build` extra. The native C++ CPU
engine is optional and requires a C++17 compiler, CMake >= 3.18, Python
development headers (`Python.h`), and the `native` extra (`pybind11`). The CUDA
GPU engine additionally requires a CUDA toolkit (`nvcc`, `libcudart`,
`libcublas`) and the `cuda` extra. PyTorch and TensorFlow are never required.

> **Release channel note:** NeuralPy `2.0.0rc2` is published to **TestPyPI** as
> `neuralpy-framework==2.0.0rc2`. Production PyPI publication is intentionally
> disabled. Use TestPyPI or a local checkout when following this guide.

---

## 1. Create and activate a virtual environment (recommended)

From the directory where you want to work:

```bash
python -m venv .venv
```

Activate it:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Windows (cmd.exe)
.venv\Scripts\activate.bat
```

Upgrade pip inside the environment:

```bash
python -m pip install --upgrade pip
```

---

## 2. Install NeuralPy

### Option A — current TestPyPI release (2.0.0rc2)

TestPyPI hosts the NeuralPy project, while NumPy is resolved from production
PyPI:

```bash
python -m pip install \
  --index-url https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple/ \
  neuralpy-framework==2.0.0rc2
```

Verify that the installed distribution and import name are correct:

```bash
python -c "import importlib.metadata as m, neuralpy; print(m.version('neuralpy-framework'), neuralpy.__version__)"
# 2.0.0rc2 2.0.0rc2
```

If you request only `neuralpy-framework` without a version pin, pip may select
the newest version available on the configured indexes. Pinning `==2.0.0rc2`
matches the currently documented release.

### Option B — editable install from a repository checkout

Use this when you have cloned the repository and want source changes to take
effect immediately (recommended for development):

```bash
git clone https://github.com/manodhithyaa-dev/NeuralPy.git neuralpy
cd neuralpy

python -m venv .venv
source .venv/bin/activate              # Windows: see activation commands above
python -m pip install --upgrade pip

python -m pip install -e ".[dev]"      # editable package + pytest
```

`python -m pip install -e .` installs only the runtime package; add `.[dev]` if
you want to run tests and `.[build]` if you want to build distributions:

```bash
python -m pip install -e ".[dev,build]"
```

If the repository already contains a `.venv/`, you can use it directly instead
of activating it by calling `.venv/bin/python` and `.venv/bin/python -m pip`.

### Option C — regular install from a checkout

```bash
python -m pip install .
```

This installs the package from the current source tree without editable links.
Rebuild/reinstall after changing source files.

### Option D — install a locally built wheel or sdist

Build first (requires the `build` extra):

```bash
python -m pip install ".[build]"
python -m build
python -m twine check dist/*
```

Expected artifacts:

```text
dist/neuralpy_framework-2.0.0rc2-py3-none-any.whl
dist/neuralpy_framework-2.0.0rc2.tar.gz
```

Install the wheel (preferred) or the source distribution:

```bash
python -m pip install dist/neuralpy_framework-2.0.0rc2-py3-none-any.whl
# or
python -m pip install dist/neuralpy_framework-2.0.0rc2.tar.gz
```

Without the `build` package, you can build a wheel with:

```bash
python -m pip wheel . --no-deps -w dist
```

The wheel contains the `neuralpy` package, `neuralpy/py.typed`, license
metadata, and package metadata. It is pure Python (`py3-none-any`) and does
**not** contain tests, docs, examples, benchmarks, the `legacy/` compatibility
files, or the compiled native extensions. The source distribution includes the
optional native C++ CPU and CUDA sources plus `scripts/build_native.py` and
`scripts/build_cuda.py`. See
[Packaging and Distribution](PACKAGING_AND_DISTRIBUTION.md) for the exact
contents of both artifacts.

### Production PyPI

Production PyPI publication for `2.0.0rc2` is intentionally disabled. Do not
assume a plain `pip install neuralpy-framework` resolves to version 2.0.0rc2.
When a future production release is enabled, the distribution name will remain
`neuralpy-framework` and the import name will remain `neuralpy`.

### Why are the distribution and import names different?

The PyPI name `neuralpy` is already occupied by an unrelated project. NeuralPy
therefore uses:

- **Distribution name:** `neuralpy-framework` (for `pip` and metadata)
- **Import name:** `neuralpy` (for Python code)

```python
import neuralpy
```

---

## 3. Optional extras

| Extra | Installs | Use it for |
| --- | --- | --- |
| `dev` | `pytest>=7.0` (plus `tomli>=2.0` on Python < 3.11) | Running the test suite |
| `build` | `build>=1.0`, `twine>=5.0`, `wheel`, `setuptools>=77.0` | Building and checking wheels/sdists |
| `native` | `pybind11>=2.11` | Building the optional C++ CPU engine |
| `cuda` | `pybind11>=2.11` | Building the optional CUDA GPU engine |

Extras are declared in [`pyproject.toml`](../pyproject.toml) and are installed
from a repository checkout, for example:

```bash
python -m pip install -e ".[dev,build]"
```

### Optional native C++ CPU engine

The base installation stays NumPy-only. To opt in to the compiled CPU backend,
from a repository checkout or an unpacked source distribution:

```bash
python -m pip install ".[native]"
# Debian/Ubuntu also need: sudo apt-get install python3-dev cmake g++
python scripts/build_native.py
# If Python.h is in a non-standard location:
python scripts/build_native.py --python-include /path/to/include/pythonX.Y
```

The script builds `native/cpp` with CMake/pybind11 and copies
`_neuralpy_cpu*.so` (or `.pyd`/`.dylib`) into `neuralpy/backends/`. It never
runs automatically during `pip install` and the wheel stays `py3-none-any`.
OpenMP is used when detected; CBLAS is discovered at runtime from a system
library, the NumPy/SciPy OpenBLAS wheel, or process symbols, with a built-in
fallback GEMM. Verify availability with:

```python
from neuralpy.backends import native_available, device_capabilities
print(native_available())
print(device_capabilities()["devices"])
```

Remove the copied `_neuralpy_cpu*.so` from `neuralpy/backends/` (and optionally
`native/cpp/build/`) to return to the pure-NumPy fallback. `device="cpu"`
transparently uses NumPy with an explicit `fallback_reason` when the extension
is absent.

### Optional CUDA GPU engine

Genuine GPU execution requires a CUDA toolkit and the `cuda` extra:

```bash
python -m pip install ".[cuda]"
# System toolkit:
python scripts/build_cuda.py --cuda-root /usr/local/cuda
# Or a pip-installed toolkit (nvidia-cuda-nvcc + nvidia-cuda-runtime + nvidia-cublas):
python scripts/build_cuda.py --cuda-root /path/to/toolkit --arch 89
```

The script discovers the toolkit via `--cuda-root`, `CUDA_HOME`/`CUDA_PATH`, or
`nvcc` on `PATH`, links `libcudart`/`libcublas` with an rpath, and copies
`_neuralpy_cuda*.so` into `neuralpy/backends/`. If the runtime libraries live in
a non-standard directory, set `NEURALPY_CUDA_LIBDIR`. Verify with:

```python
from neuralpy.backends import cuda_available, device_capabilities
print(cuda_available())
print(device_capabilities()["devices"]["cuda"])
```

`device="cuda"` and `device="hybrid"` raise `DeviceUnavailableError` (or, with
`strict=False`, fall back to NumPy with a `fallback_reason`) when the extension
is absent. CUDA compute is float32-only; float64 models run on the CPU/NumPy
path. See [Backends](backends.md) for details.

---

## 4. Verify the installation

Run this from a directory **outside** the repository so you are certain Python
is importing the installed package rather than the local source tree:

```python
import importlib.metadata as metadata

import neuralpy as nf
from neuralpy import MLP
from neuralpy.layers import Dense, ReLU

print(metadata.version("neuralpy-framework"))   # 2.0.0rc2
print(nf.__version__)                           # 2.0.0rc2
print(len(nf.__all__))                          # 292 public names
print(nf.__file__)                              # path under site-packages (non-editable install)
```

A tiny end-to-end check:

```python
import numpy as np
from neuralpy import Sequential, Dense, ReLU

rng = np.random.default_rng(0)
X = rng.normal(size=(16, 4))
y = (X[:, 0] > 0).astype(int)

model = Sequential([Dense(4, 8, seed=0), ReLU(), Dense(8, 2, seed=1)])
model.compile(optimizer="adam", loss="cross_entropy")
model.fit(X, y, epochs=2, batch_size=8, verbose=0, seed=0)
print(model.predict(X[:2]).shape)   # (2, 2)
```

For development installs, verify the test suite as well:

```bash
python -m pytest -q
```

---

## 5. Uninstall

```bash
python -m pip uninstall neuralpy-framework
```

The import name `neuralpy` disappears with the distribution; no separate
uninstall step is needed.

---

## 6. Installation troubleshooting

- **`ModuleNotFoundError: No module named 'neuralpy'`** — make sure the virtual
  environment is activated and the distribution is installed in the same
  interpreter you are running (`python -m pip show neuralpy-framework`).
- **`No matching distribution found for neuralpy-framework==2.0.0rc2`** — you are
  probably querying production PyPI, where publication of 2.0.0rc2 is disabled.
  Use the TestPyPI command above.
- **NumPy resolution errors on TestPyPI** — include
  `--extra-index-url https://pypi.org/simple/` so pip can fetch NumPy from
  production PyPI.
- **Importing the checkout instead of the installed package** — run
  verification commands from outside the repository directory (for example
  `cd /tmp`) and check `neuralpy.__file__`.
- **Unsupported Python or NumPy version** — confirm `python --version` is at
  least 3.9 and `python -c "import numpy; print(numpy.__version__)"` is at
  least 1.24. See [Compatibility](COMPATIBILITY.md).

More solutions are in [Troubleshooting](TROUBLESHOOTING.md).

---

## Next steps

- [Getting Started](../GETTING_STARTED.md) — train your first models.
- [Core Concepts](CORE_CONCEPTS.md) — understand `Parameter`, `Module`,
  `Model`, modes, and forward/backward passes.
- [Tutorials](TUTORIALS.md) — complete worked examples for regression,
  classification, CNNs, autoencoders, VAEs, and MoE.
- [Examples Guide](EXAMPLES_GUIDE.md) — run the eight repository examples.

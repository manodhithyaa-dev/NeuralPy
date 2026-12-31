#!/usr/bin/env python3
"""Build the optional NeuralPy CUDA execution extension.

Usage::

    python scripts/build_cuda.py
    python scripts/build_cuda.py --cuda-root /usr/local/cuda
    python scripts/build_cuda.py --arch 89 --clean
    python scripts/build_cuda.py --python-include /usr/include/python3.14

Prerequisites:

* A CUDA toolkit (``nvcc``) discoverable through ``--cuda-root``, the
  ``CUDA_HOME``/``CUDA_PATH`` environment variables, or ``nvcc`` on ``PATH``.
  A pip-installed toolkit (``nvidia-cuda-nvcc`` + ``nvidia-cuda-runtime`` +
  ``nvidia-cublas`` wheels) works too: point ``--cuda-root`` at the directory
  that contains ``bin/nvcc`` and ``include/cuda_runtime.h``.
* ``pybind11`` and Python development headers (see ``build_native.py``).

The extension is optional: the base package and the native CPU backend work
without CUDA.  The resulting ``_neuralpy_cuda*.so`` is copied into
``neuralpy/backends/`` so ``device="cuda"`` / ``device="hybrid"`` / ``auto``
can discover it.
"""

from __future__ import annotations

import argparse
import glob
import os
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "native" / "cuda"
PACKAGE_BACKENDS = ROOT / "neuralpy" / "backends"


def _find_cuda_root(explicit: str | None) -> pathlib.Path | None:
    candidates: list[pathlib.Path] = []
    if explicit:
        candidates.append(pathlib.Path(explicit))
    for var in ("CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"):
        value = os.environ.get(var)
        if value:
            candidates.append(pathlib.Path(value))
    nvcc = shutil.which("nvcc")
    if nvcc:
        candidates.append(pathlib.Path(nvcc).resolve().parent.parent)
    for candidate in candidates:
        if (candidate / "bin" / "nvcc").is_file() or (candidate / "bin" / "nvcc.exe").is_file():
            return candidate.resolve()
    return None


def _pybind11_cmake_dir(python: str) -> str:
    result = subprocess.run(
        [python, "-m", "pybind11", "--cmakedir"], check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def _python_include_dirs(python: str) -> list[pathlib.Path]:
    code = (
        "import sysconfig, json; "
        "print(json.dumps([sysconfig.get_path('include'), sysconfig.get_path('platinclude')]))"
    )
    try:
        result = subprocess.run([python, "-c", code], check=True, capture_output=True, text=True)
        import json

        return [pathlib.Path(p) for p in json.loads(result.stdout) if p]
    except Exception:
        return []


def _find_extension(build_dir: pathlib.Path) -> pathlib.Path:
    patterns = ("_neuralpy_cuda*.so", "_neuralpy_cuda*.pyd", "_neuralpy_cuda*.dylib")
    matches: list[str] = []
    for pattern in patterns:
        matches.extend(glob.glob(str(build_dir / pattern)))
        matches.extend(glob.glob(str(build_dir / "**" / pattern), recursive=True))
    if not matches:
        raise FileNotFoundError(f"No built CUDA extension found under {build_dir}")
    matches = sorted(set(matches), key=lambda p: os.path.getmtime(p), reverse=True)
    return pathlib.Path(matches[0])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--cuda-root", default=None, help="CUDA toolkit root (contains bin/nvcc)")
    parser.add_argument("--build-dir", default=str(SOURCE_DIR / "build"))
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--no-copy", action="store_true")
    parser.add_argument("--jobs", "-j", type=int, default=None)
    parser.add_argument("--arch", default=None, help="CMAKE_CUDA_ARCHITECTURES (e.g. 89 or native)")
    parser.add_argument("--python-include", default=None)
    parser.add_argument("--cmake-arg", action="append", default=[])
    args = parser.parse_args(argv)

    cuda_root = _find_cuda_root(args.cuda_root)
    if cuda_root is None:
        print(
            "Could not find a CUDA toolkit. Install one, set CUDA_HOME, or pass "
            "--cuda-root /path/to/cuda (must contain bin/nvcc).",
            file=sys.stderr,
        )
        return 1
    print(f"Using CUDA toolkit: {cuda_root}")

    include_dir = None
    if args.python_include:
        candidate = pathlib.Path(args.python_include).resolve()
        if not (candidate / "Python.h").is_file():
            print(f"Python.h not found in {candidate}", file=sys.stderr)
            return 1
        include_dir = candidate
    else:
        for candidate in _python_include_dirs(args.python):
            if (candidate / "Python.h").is_file():
                include_dir = candidate
                break
    if include_dir is None:
        print(
            "Python development headers (Python.h) were not found. Install them or "
            "pass --python-include /path/to/include/pythonX.Y.",
            file=sys.stderr,
        )
        return 1

    build_dir = pathlib.Path(args.build_dir).resolve()
    if args.clean and build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    try:
        pybind11_dir = _pybind11_cmake_dir(args.python)
    except Exception as exc:
        print("Could not locate pybind11 for CMake. Install pybind11.", file=sys.stderr)
        print(f"Details: {exc}", file=sys.stderr)
        return 1

    include_flags = f"-I{include_dir}"
    multiarch = sorted(include_dir.parent.glob(f"*/{include_dir.name}/pyconfig.h"))
    if multiarch:
        include_flags += f" -isystem {include_dir.parent}"

    lib_dir = cuda_root / "lib"
    configure = [
        "cmake",
        "-S", str(SOURCE_DIR),
        "-B", str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DPython_EXECUTABLE={args.python}",
        f"-DPython_INCLUDE_DIR={include_dir}",
        f"-DCMAKE_CXX_FLAGS={include_flags}",
        f"-Dpybind11_DIR={pybind11_dir}",
        f"-DCUDAToolkit_ROOT={cuda_root}",
        f"-DCMAKE_CUDA_COMPILER={cuda_root / 'bin' / 'nvcc'}",
        f"-DNEURALPY_CUDA_RPATH={lib_dir}",
        *args.cmake_arg,
    ]
    if args.arch:
        configure.append(f"-DCMAKE_CUDA_ARCHITECTURES={args.arch}")
    print("Configuring:", " ".join(configure))
    subprocess.run(configure, check=True)

    build = ["cmake", "--build", str(build_dir), "--config", "Release"]
    if args.jobs is not None:
        build += ["--parallel", str(args.jobs)]
    print("Building:", " ".join(build))
    subprocess.run(build, check=True)

    extension = _find_extension(build_dir)
    print(f"Built extension: {extension}")
    if not args.no_copy:
        PACKAGE_BACKENDS.mkdir(parents=True, exist_ok=True)
        for old in glob.glob(str(PACKAGE_BACKENDS / "_neuralpy_cuda*.so")):
            if pathlib.Path(old).name != extension.name:
                pathlib.Path(old).unlink()
        destination = PACKAGE_BACKENDS / extension.name
        shutil.copy2(extension, destination)
        print(f"Installed extension: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

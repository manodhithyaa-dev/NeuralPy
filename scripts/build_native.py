#!/usr/bin/env python3
"""Build the optional NeuralPy native C++ CPU extension.

Usage::

    python scripts/build_native.py
    python scripts/build_native.py --no-copy
    python scripts/build_native.py --clean
    python scripts/build_native.py --python-include /usr/include/python3.14

Prerequisites:

* CMake >= 3.18 and a C++17 compiler (g++ or clang++).
* ``pybind11`` importable by the selected Python interpreter
  (``python -m pip install pybind11``).
* Python development headers (``Python.h``).  On Debian/Ubuntu install
  ``python3-dev`` (or ``python3.14-dev`` for Python 3.14); if the headers live
  in a non-standard location pass ``--python-include <dir>``.  OpenMP is
  optional and enables multi-threaded kernels when found.

The extension is optional: the base ``neuralpy`` package works with NumPy
alone.  This script configures and builds ``native/cpp`` with CMake + pybind11
and copies the resulting ``_neuralpy_cpu*.so`` into ``neuralpy/backends/`` so
that ``device="cpu"`` / ``device="auto"`` can discover it.  The resulting
extension is untracked build output and can be removed at any time to return
to the pure-NumPy installation.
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
SOURCE_DIR = ROOT / "native" / "cpp"
PACKAGE_BACKENDS = ROOT / "neuralpy" / "backends"


def _pybind11_cmake_dir(python: str) -> str:
    result = subprocess.run(
        [python, "-m", "pybind11", "--cmakedir"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _python_include_dirs(python: str) -> list[pathlib.Path]:
    """Ask the target Python interpreter for its header search directories."""
    code = (
        "import sysconfig, json; "
        "print(json.dumps([sysconfig.get_path('include'), sysconfig.get_path('platinclude')]))"
    )
    try:
        result = subprocess.run(
            [python, "-c", code], check=True, capture_output=True, text=True
        )
        import json

        return [pathlib.Path(p) for p in json.loads(result.stdout) if p]
    except Exception:
        return []


def _has_python_header(directory: pathlib.Path) -> bool:
    return (directory / "Python.h").is_file()


def _find_extension(build_dir: pathlib.Path) -> pathlib.Path:
    patterns = ("_neuralpy_cpu*.so", "_neuralpy_cpu*.pyd", "_neuralpy_cpu*.dylib")
    matches: list[str] = []
    for pattern in patterns:
        matches.extend(glob.glob(str(build_dir / pattern)))
        matches.extend(glob.glob(str(build_dir / "**" / pattern), recursive=True))
    if not matches:
        raise FileNotFoundError(f"No built extension found under {build_dir}")
    matches = sorted(set(matches), key=lambda p: os.path.getmtime(p), reverse=True)
    return pathlib.Path(matches[0])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=sys.executable, help="Python interpreter for CMake/pybind11 discovery")
    parser.add_argument("--build-dir", default=str(SOURCE_DIR / "build"), help="CMake build directory")
    parser.add_argument("--clean", action="store_true", help="Remove the build directory before configuring")
    parser.add_argument("--no-copy", action="store_true", help="Build only; do not copy into neuralpy/backends")
    parser.add_argument("--jobs", "-j", type=int, default=None, help="Parallel build jobs")
    parser.add_argument(
        "--python-include",
        default=None,
        help="Directory containing Python.h (defaults to the target interpreter's sysconfig include paths)",
    )
    parser.add_argument(
        "--cmake-arg",
        action="append",
        default=[],
        help="Extra -D argument forwarded to CMake (may be repeated)",
    )
    args = parser.parse_args(argv)

    include_dir = None
    if args.python_include:
        candidate = pathlib.Path(args.python_include).resolve()
        if not _has_python_header(candidate):
            print(f"Python.h not found in {candidate}", file=sys.stderr)
            return 1
        include_dir = candidate
    else:
        for candidate in _python_include_dirs(args.python):
            if _has_python_header(candidate):
                include_dir = candidate
                break
    if include_dir is None:
        print(
            "Python development headers (Python.h) were not found for "
            f"{args.python}. Install them first (for example "
            "'sudo apt-get install python3-dev' or 'python3.14-dev'), or pass "
            "--python-include /path/to/include/pythonX.Y.",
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
        print(
            "Could not locate pybind11 for CMake. Install it with: "
            "python -m pip install pybind11",
            file=sys.stderr,
        )
        print(f"Details: {exc}", file=sys.stderr)
        return 1

    include_flags = f"-I{include_dir}"
    # Debian/Ubuntu multiarch installs place pyconfig.h under a sibling
    # architecture directory (for example include/x86_64-linux-gnu/python3.14)
    # referenced by Python.h.  Add the parent include root when that layout is
    # present and the headers were supplied from a non-standard prefix.
    multiarch = sorted(
        include_dir.parent.glob(f"*/{include_dir.name}/pyconfig.h")
    )
    if multiarch:
        include_flags += f" -isystem {include_dir.parent}"

    configure = [
        "cmake",
        "-S", str(SOURCE_DIR),
        "-B", str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DPython_EXECUTABLE={args.python}",
        f"-DPython_INCLUDE_DIR={include_dir}",
        f"-DCMAKE_CXX_FLAGS={include_flags}",
        f"-Dpybind11_DIR={pybind11_dir}",
        *args.cmake_arg,
    ]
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
        # Remove old variant suffixes before copying so stale builds are not loaded.
        for old in glob.glob(str(PACKAGE_BACKENDS / "_neuralpy_cpu*.so")):
            if pathlib.Path(old).name != extension.name:
                pathlib.Path(old).unlink()
        destination = PACKAGE_BACKENDS / extension.name
        shutil.copy2(extension, destination)
        print(f"Installed extension: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

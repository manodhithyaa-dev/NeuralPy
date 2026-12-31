"""Packaging, metadata, public API surface and legacy-artefact checks."""

from __future__ import annotations

import ast
import importlib
import importlib.resources
import importlib.util
import pathlib

import numpy as np
import pytest

import neuralpy
from neuralpy import (
    Adam,
    CrossEntropy,
    Dense,
    Dropout,
    NeuralNetwork,
    ReLU,
    load_model,
    load_model_weights,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
LEGACY_DIR = ROOT / "legacy"
SUBPACKAGES = [
    "core",
    "layers",
    "losses",
    "optimizers",
    "architectures",
    "moe",
    "training",
    "parallel",
    "data",
    "profiling",
    "utils",
    "backends",
]


class TestPublicApi:
    def test_required_import_paths(self):
        from neuralpy import NeuralNetwork  # noqa: F401
        from neuralpy.architectures import MLP, SparseMoE  # noqa: F401
        from neuralpy.layers import Dense, ReLU  # noqa: F401
        from neuralpy.losses import CrossEntropy  # noqa: F401
        from neuralpy.optimizers import Adam  # noqa: F401

        assert neuralpy.NeuralNetwork is NeuralNetwork
        assert neuralpy.layers.Dense is Dense
        assert neuralpy.optimizers.Adam is Adam
        assert neuralpy.losses.CrossEntropy is CrossEntropy
        assert neuralpy.architectures.MLP is MLP
        assert neuralpy.architectures.SparseMoE is SparseMoE

    def test_all_exports_are_unique_and_importable(self):
        exported = neuralpy.__all__
        assert len(exported) == len(set(exported))
        assert len(exported) >= 200
        missing = [name for name in exported if not hasattr(neuralpy, name)]
        assert missing == []

    @pytest.mark.parametrize("subpackage", SUBPACKAGES)
    def test_subpackage_modules_and_exports(self, subpackage):
        module = importlib.import_module(f"neuralpy.{subpackage}")
        exported = getattr(module, "__all__", None)
        assert exported, f"neuralpy.{subpackage} has no __all__"
        assert len(exported) == len(set(exported))
        assert [name for name in exported if not hasattr(module, name)] == []
        # Every public subpackage export is also available at the top level.
        missing_top = [name for name in exported if not hasattr(neuralpy, name)]
        assert missing_top == []

    def test_version_and_py_typed(self):
        assert neuralpy.__version__ == "2.0.0rc2"
        package_dir = pathlib.Path(neuralpy.__file__).resolve().parent
        assert (package_dir / "py.typed").is_file()
        # importlib.resources should also see the marker inside the package.
        marker = importlib.resources.files("neuralpy").joinpath("py.typed")
        assert marker.is_file()

    def test_registries_include_core_entries(self):
        from neuralpy.architectures import list_architectures, create_architecture
        from neuralpy.losses import list_losses, get_loss
        from neuralpy.optimizers import list_optimizers, get_optimizer

        archs = set(list_architectures())
        for name in ("mlp", "basic_cnn", "resnet_cnn", "autoencoder", "variational_autoencoder",
                     "sparse_moe", "dense_moe", "cnn_moe", "residual_mlp", "residual_moe"):
            assert name in archs, name
        model = create_architecture("mlp", 4, 2, hidden_dims=(3,), seed=0)
        assert isinstance(model, neuralpy.MLP)
        for name in ("mse", "mae", "huber", "cross_entropy", "binary_cross_entropy"):
            assert name in list_losses(), name
            assert get_loss(name) is not None
        for name in ("sgd", "rmsprop", "adam", "adamw"):
            assert name in list_optimizers(), name
            assert get_optimizer(name) is not None


class TestProjectMetadata:
    def _pyproject(self):
        try:
            import tomllib
        except ModuleNotFoundError:  # Python < 3.11
            import tomli as tomllib
        with open(ROOT / "pyproject.toml", "rb") as handle:
            return tomllib.load(handle)

    def test_pyproject_metadata_matches_package(self):
        data = self._pyproject()
        project = data["project"]
        build = data["build-system"]
        assert project["name"] == "neuralpy-framework"
        assert project["version"] == neuralpy.__version__
        assert build["build-backend"] == "setuptools.build_meta"
        assert any(dep.startswith("numpy") for dep in project["dependencies"])
        assert len(project["dependencies"]) == 1  # NumPy is the only runtime dependency
        assert "numpy>=1.24" in project["dependencies"]
        assert project["readme"] == "README.md"
        assert (ROOT / "README.md").is_file()
        assert data["tool"]["setuptools"]["packages"]["find"]["include"] == ["neuralpy*"]
        assert "py.typed" in data["tool"]["setuptools"]["package-data"]["neuralpy"]
        # Project URLs point at the real NeuralPy repository.
        assert project["urls"]["Homepage"] == "https://github.com/manodhithyaa-dev/NeuralPy"
        assert project["urls"]["Repository"] == "https://github.com/manodhithyaa-dev/NeuralPy"
        assert project["urls"]["Issues"].endswith("/NeuralPy/issues")
        assert "license" in project
        assert (ROOT / "LICENSE").is_file()
        license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
        assert "MIT License" in license_text and "Permission is hereby granted" in license_text

    def test_required_docs_exist(self):
        for rel in (
            "README.md",
            "LICENSE",
            "DEVELOPMENT_STATUS.md",
            "docs/architecture.md",
            "docs/api_reference.md",
            "docs/guides.md",
            "docs/benchmarks.md",
        ):
            path = ROOT / rel
            assert path.is_file(), f"missing {rel}"
            assert path.stat().st_size > 100, f"{rel} looks empty"

    def test_readme_documents_usage_and_limitations(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for needle in (
            "pip install .",
            "pip install -e",
            "python -m build",
            "from neuralpy import MLP",
            "from neuralpy.layers import Dense, ReLU",
            "iris_model.npz",
            "Known limitations",
            "No automatic differentiation",
            "mixed precision",
            "Quantization is fake",
        ):
            assert needle.lower() in readme.lower(), needle

    def test_examples_are_valid_python(self):
        examples = sorted((ROOT / "examples").glob("*.py"))
        assert len(examples) >= 8
        for path in examples:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            assert any(
                isinstance(node, ast.FunctionDef) and node.name == "main" for node in tree.body
            ), f"{path.name} has no main()"
            assert "__main__" in source

    def test_benchmark_scripts_are_valid_python(self):
        scripts = sorted((ROOT / "benchmarks").glob("*.py"))
        names = {p.name for p in scripts}
        assert {"common.py", "bench_parallel.py", "bench_moe.py", "run_all.py",
                "bench_pytorch_baseline.py"} <= names
        for path in scripts:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        results = ROOT / "benchmarks" / "results" / "all_benchmarks.json"
        assert results.is_file()
        assert "parallel" in results.read_text(encoding="utf-8")


class TestLegacyArtefacts:
    @staticmethod
    def _build_legacy_model():
        return NeuralNetwork(
            [
                Dense(4, 32),
                ReLU(),
                Dense(32, 64),
                ReLU(),
                Dropout(0.1),
                Dense(64, 32),
                ReLU(),
                Dense(32, 3, init="xavier"),
            ],
            loss=CrossEntropy(),
            optimizer=Adam(lr=0.005, weight_decay=1e-4),
        )

    @staticmethod
    def _load_legacy_module():
        spec = importlib.util.spec_from_file_location(
            "legacy_neural_network", LEGACY_DIR / "neural_network.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_legacy_files_exist_and_original_sources_untouched(self):
        for name in ("neural_network.py", "main.py", "iris_model.npz", "iris_preprocessing.npz"):
            assert (LEGACY_DIR / name).is_file(), name
            assert not (ROOT / name).exists(), f"{name} should live under legacy/"
        # Original modules are standalone and do not import neuralpy.
        original = (LEGACY_DIR / "neural_network.py").read_text(encoding="utf-8")
        assert "import neuralpy" not in original and "from neuralpy" not in original
        assert "class NeuralNetwork" in original
        main_src = (LEGACY_DIR / "main.py").read_text(encoding="utf-8")
        assert "from neural_network import" in main_src
        assert "from neuralpy" not in main_src

    def test_iris_checkpoint_matches_legacy_implementation(self):
        legacy_nn = self._load_legacy_module()
        model = self._build_legacy_model()
        model.load(str(LEGACY_DIR / "iris_model.npz"))
        legacy = legacy_nn.NeuralNetwork(
            layers=[
                legacy_nn.Dense(4, 32), legacy_nn.ReLU(),
                legacy_nn.Dense(32, 64), legacy_nn.ReLU(), legacy_nn.Dropout(0.1),
                legacy_nn.Dense(64, 32), legacy_nn.ReLU(),
                legacy_nn.Dense(32, 3, init="xavier"),
            ],
            loss=legacy_nn.CrossEntropy(),
            optimizer=legacy_nn.Adam(lr=0.005, weight_decay=1e-4),
        )
        legacy.load(str(LEGACY_DIR / "iris_model.npz"))
        raw = np.load(LEGACY_DIR / "iris_model.npz")
        assert set(raw.files) == {"0_W", "0_b", "2_W", "2_b", "5_W", "5_b", "7_W", "7_b"}
        for idx, layer in ((0, 0), (2, 2), (5, 5), (7, 7)):
            assert np.array_equal(model.layers[layer].W.data, raw[f"{idx}_W"])
            assert np.array_equal(model.layers[layer].b.data, raw[f"{idx}_b"])

        prep = np.load(LEGACY_DIR / "iris_preprocessing.npz")
        assert set(prep.files) == {"mean", "std", "class_names"}
        assert prep["mean"].shape == (4,) and prep["std"].shape == (4,)
        assert len(prep["class_names"]) == 3

        rng = np.random.default_rng(7)
        X = rng.normal(size=(9, 4))  # already-standardised inputs
        logits = model.predict(X)
        legacy_logits = legacy.predict(X)
        assert logits.shape == (9, 3)
        assert np.allclose(logits, legacy_logits, atol=1e-12)
        assert np.array_equal(np.argmax(logits, axis=1), np.argmax(legacy_logits, axis=1))

    def test_legacy_loader_errors_and_weight_loader(self, tmp_path):
        with pytest.raises(ValueError, match="metadata"):
            load_model(str(LEGACY_DIR / "iris_model.npz"))
        # load_model_weights works directly on a pre-built model too.
        model = self._build_legacy_model()
        load_model_weights(model, str(LEGACY_DIR / "iris_model.npz"))
        assert np.array_equal(
            model.layers[0].W.data, np.load(LEGACY_DIR / "iris_model.npz")["0_W"]
        )
        # Legacy NeuralNetwork defaults to Adam when only a loss is supplied.
        legacy_default_opt = NeuralNetwork([Dense(4, 3, seed=0)], loss=CrossEntropy())
        assert isinstance(legacy_default_opt.optimizer, Adam)
        assert legacy_default_opt.predict(np.ones((2, 4))).shape == (2, 3)
        # A model with the wrong layer layout is rejected with a clear error.
        wrong = NeuralNetwork([Dense(4, 3)], loss=CrossEntropy())
        with pytest.raises((ValueError, KeyError)):
            wrong.load(str(LEGACY_DIR / "iris_model.npz"))
        # New-format archive saved to disk can be loaded with load_model.
        save_path = tmp_path / "fresh.npz"
        model.save(str(save_path))
        restored = load_model(str(save_path))
        X = np.random.default_rng(0).normal(size=(4, 4))
        assert np.allclose(restored.predict(X), model.predict(X))

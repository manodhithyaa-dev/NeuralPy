"""Regression tests for the NumPyForge -> NeuralPy project rename."""

from __future__ import annotations

import json
import pathlib
import threading

import numpy as np
import pytest

import neuralpy
from neuralpy import (
    Adam,
    Dense,
    MSE,
    ReLU,
    Sequential,
    load_model,
    save_model,
    save_training_checkpoint,
    load_training_checkpoint,
)
from neuralpy.parallel import ThreadBackend
from neuralpy.utils.logging import get_logger, logger

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _read_meta(path):
    with np.load(path, allow_pickle=False) as data:
        return json.loads(str(data["__meta__"][()]))


def _rewrite_meta(src, dst, mutate):
    with np.load(src, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    meta = json.loads(str(arrays["__meta__"][()]))
    mutate(meta)
    arrays["__meta__"] = np.array(json.dumps(meta))
    with open(dst, "wb") as handle:
        np.savez(handle, **arrays)
    return str(dst)


def test_package_imports_use_neuralpy_namespace():
    assert neuralpy.__name__ == "neuralpy"
    assert neuralpy.__version__ == "2.0.0rc1"
    package_dir = pathlib.Path(neuralpy.__file__).resolve().parent
    assert package_dir == ROOT / "neuralpy"
    assert (ROOT / "neuralpy" / "__init__.py").is_file()
    assert not (ROOT / "numpyforge").exists()
    for obj in (neuralpy.Dense, neuralpy.Sequential, neuralpy.MLP, neuralpy.SparseMoE):
        assert obj.__module__.startswith("neuralpy.")


def test_logging_and_thread_names_use_neuralpy():
    assert logger.name == "neuralpy"
    assert get_logger() is logger
    assert get_logger("training").name == "neuralpy.training"
    assert get_logger("neuralpy.custom").name == "neuralpy.custom"

    def current_thread_name(_item):
        return threading.current_thread().name

    with ThreadBackend(2) as backend:
        names = backend.execute(current_thread_name, list(range(4)))
    assert names
    assert all(name.startswith("neuralpy") for name in names)


def test_save_model_writes_neuralpy_format_and_loads_legacy_format(tmp_path):
    rng = np.random.default_rng(4)
    X = rng.normal(size=(8, 3))
    model = Sequential([Dense(3, 5, seed=0), ReLU(), Dense(5, 2, seed=1)])
    expected = model.predict(X)

    path = save_model(model, tmp_path / "model.npz")
    assert _read_meta(path)["format"] == "neuralpy"
    assert np.allclose(load_model(path).predict(X), expected, atol=0.0, rtol=0.0)

    legacy_path = _rewrite_meta(
        path, tmp_path / "legacy_model.npz", lambda meta: meta.__setitem__("format", "numpyforge")
    )
    assert _read_meta(legacy_path)["format"] == "numpyforge"
    legacy_loaded = load_model(legacy_path)
    assert np.allclose(legacy_loaded.predict(X), expected, atol=0.0, rtol=0.0)
    for name, value in model.state_dict().items():
        assert np.array_equal(legacy_loaded.state_dict()[name], value)


def test_checkpoint_writes_neuralpy_format_and_loads_legacy_checkpoint(tmp_path):
    rng = np.random.default_rng(9)
    X = rng.normal(size=(16, 3))
    y = X @ rng.normal(size=(3, 2))
    model = Sequential([Dense(3, 4, seed=0), ReLU(), Dense(4, 2, seed=1)])
    model.compile(optimizer=Adam(lr=0.01), loss=MSE())
    history = model.fit(X, y, epochs=2, batch_size=4, verbose=0, seed=2)

    new_ckpt = save_training_checkpoint(
        tmp_path / "checkpoint.npz",
        model,
        optimizer=model.optimizer,
        epoch=2,
        history=history.history,
    )
    meta = _read_meta(new_ckpt)
    assert meta["format"] == "neuralpy.checkpoint"
    assert meta["model"]["format"] == "neuralpy"

    def to_legacy(payload):
        payload["format"] = "numpyforge.checkpoint"
        payload["model"]["format"] = "numpyforge"

    legacy_ckpt = _rewrite_meta(new_ckpt, tmp_path / "legacy_checkpoint.npz", to_legacy)
    assert _read_meta(legacy_ckpt)["format"] == "numpyforge.checkpoint"

    restored = Sequential([Dense(3, 4, seed=10), ReLU(), Dense(4, 2, seed=11)])
    restored.compile(optimizer=Adam(lr=0.01), loss=MSE())
    result = load_training_checkpoint(legacy_ckpt, restored, load_optimizer=True)
    assert result["epoch"] == 2
    assert result["history"] == history.history
    for name, value in model.state_dict().items():
        assert np.array_equal(restored.state_dict()[name], value), name
    assert np.allclose(restored.predict(X), model.predict(X), atol=0.0, rtol=0.0)


def test_invalid_checkpoint_format_is_still_rejected(tmp_path):
    model = Sequential([Dense(2, 2, seed=0)])
    model.compile(optimizer=Adam(lr=0.01), loss=MSE())
    ckpt = save_training_checkpoint(tmp_path / "checkpoint.npz", model, epoch=0)
    bad = _rewrite_meta(
        ckpt, tmp_path / "bad_checkpoint.npz", lambda meta: meta.__setitem__("format", "other")
    )
    with pytest.raises(ValueError, match="not a NeuralPy training checkpoint"):
        load_training_checkpoint(bad, model)

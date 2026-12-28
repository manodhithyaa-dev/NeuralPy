"""Shared fixtures and helpers for the NumPyForge test suite."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

# Allow running pytest from any directory without an editable install.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


@pytest.fixture
def regression_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 5))
    W = rng.normal(size=(5, 2))
    y = X @ W + 0.1 * rng.normal(size=(40, 2))
    return X, y


@pytest.fixture
def classification_data():
    rng = np.random.default_rng(1)
    X = np.vstack(
        [
            rng.normal(loc=(-1.5, -1.5), scale=0.6, size=(20, 2)),
            rng.normal(loc=(1.5, -1.5), scale=0.6, size=(20, 2)),
            rng.normal(loc=(0.0, 1.5), scale=0.6, size=(20, 2)),
        ]
    )
    y = np.repeat(np.arange(3), 20)
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


@pytest.fixture
def image_data():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(8, 8, 8, 2))
    y = rng.integers(0, 3, size=8)
    return X, y


def max_array_diff(a, b):
    """Largest absolute difference between two state dicts of ndarrays."""
    assert set(a) == set(b)
    return max(float(np.max(np.abs(np.asarray(a[k]) - np.asarray(b[k])))) for k in a)


def param_state(module):
    return {name: p.data.copy() for name, p in module.named_parameters()}

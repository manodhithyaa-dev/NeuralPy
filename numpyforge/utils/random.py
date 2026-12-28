"""Random number generation utilities.

NumPyForge never relies on NumPy's legacy global random state.  Instead a
module-level :class:`numpy.random.Generator` is used as the *global default*
generator (collectively managed through :func:`set_seed`) while every
:class:`~numpyforge.core.layer.Module` can own an independent generator that
is created deterministically through :meth:`Module.seed`.
"""

from __future__ import annotations

import numpy as np

_GLOBAL_RNG = np.random.default_rng()


def get_rng(seed=None) -> np.random.Generator:
    """Return a new generator (seeded if ``seed`` is given)."""
    return np.random.default_rng(seed)


def get_global_rng() -> np.random.Generator:
    """Return the process-wide default generator."""
    return _GLOBAL_RNG


def set_seed(seed=None) -> np.random.Generator:
    """Reset the process-wide default generator and return it.

    Calling ``set_seed(s)`` before building a model makes weight
    initialization, dropout masks and default data shuffling reproducible
    even for layers that were not given an explicit generator or seed.
    """
    global _GLOBAL_RNG
    _GLOBAL_RNG = np.random.default_rng(seed)
    return _GLOBAL_RNG


__all__ = ["get_rng", "get_global_rng", "set_seed"]

"""Registry mapping architecture names/aliases to classes."""

from __future__ import annotations

_ARCHITECTURES: dict[str, type] = {}


def _key(name: str) -> str:
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def register_architecture(name: str, cls=None, *, aliases=()):
    """Register an architecture class under ``name`` and optional ``aliases``.

    Usable directly (``register_architecture("mlp", MLP, aliases=["multilayer_perceptron"])``)
    or as a decorator (``@register_architecture("mlp", aliases=[...])``).
    """
    if cls is None:
        def decorator(target):
            register_architecture(name, target, aliases=aliases)
            return target
        return decorator
    if not isinstance(name, str) or not name.strip():
        raise ValueError("architecture name must be a non-empty string")
    names = [name, cls.__name__, *aliases]
    for alias in names:
        key = _key(alias)
        existing = _ARCHITECTURES.get(key)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"architecture name '{alias}' is already registered to {existing.__name__}"
            )
        _ARCHITECTURES[key] = cls
    return cls


def get_architecture(name):
    """Return the architecture class registered under ``name`` (or the class itself)."""
    if isinstance(name, type):
        return name
    key = _key(name)
    if key not in _ARCHITECTURES:
        raise ValueError(
            f"Unknown architecture '{name}'. Available: {sorted(set(_ARCHITECTURES))}"
        )
    return _ARCHITECTURES[key]


def list_architectures() -> list[str]:
    """Sorted list of all registered architecture names and aliases."""
    return sorted(_ARCHITECTURES)


def create_architecture(name: str, *args, **kwargs):
    """Instantiate a registered architecture."""
    return get_architecture(name)(*args, **kwargs)


__all__ = [
    "register_architecture",
    "get_architecture",
    "list_architectures",
    "create_architecture",
]

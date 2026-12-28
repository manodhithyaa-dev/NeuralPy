"""Logging helper for NumPyForge (never prints from library code directly)."""

from __future__ import annotations

import logging

logger = logging.getLogger("numpyforge")
if not logger.handlers:  # pragma: no cover - trivial configuration
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.WARNING)
    logger.propagate = False


def get_logger(name: str | None = None) -> logging.Logger:
    """Return the NumPyForge logger or a child logger."""
    if not name:
        return logger
    if name.startswith("numpyforge"):
        return logging.getLogger(name)
    return logging.getLogger(f"numpyforge.{name}")


def set_log_level(level) -> None:
    """Set the level of the root ``numpyforge`` logger."""
    logger.setLevel(level)


__all__ = ["logger", "get_logger", "set_log_level"]

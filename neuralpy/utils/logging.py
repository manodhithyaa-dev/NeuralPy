"""Logging helper for NeuralPy (never prints from library code directly)."""

from __future__ import annotations

import logging

logger = logging.getLogger("neuralpy")
if not logger.handlers:  # pragma: no cover - trivial configuration
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.WARNING)
    logger.propagate = False


def get_logger(name: str | None = None) -> logging.Logger:
    """Return the NeuralPy logger or a child logger."""
    if not name:
        return logger
    if name.startswith("neuralpy"):
        return logging.getLogger(name)
    return logging.getLogger(f"neuralpy.{name}")


def set_log_level(level) -> None:
    """Set the level of the root ``neuralpy`` logger."""
    logger.setLevel(level)


__all__ = ["logger", "get_logger", "set_log_level"]

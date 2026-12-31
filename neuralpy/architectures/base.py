"""Shared helpers for high-level model architectures."""

from __future__ import annotations

import numpy as np

from ..core.layer import Module
from ..core.model import Model
from ..layers.batchnorm import BatchNorm
from ..layers.layernorm import LayerNorm
from ..layers.residual import resolve_norm
from ..losses.base import resolve_loss
from ..optimizers import Adam, resolve_optimizer
from ..utils.random import get_rng
from ..utils.validation import check_positive_finite


def resolve_dims(dims, name: str, allow_empty: bool = True) -> tuple[int, ...]:
    """Normalise an int / iterable of ints into a tuple of positive ints."""
    if dims is None:
        return ()
    if isinstance(dims, (int, np.integer)) and not isinstance(dims, bool):
        dims = (int(dims),)
    try:
        out = tuple(int(d) for d in dims)
    except TypeError as exc:
        raise TypeError(f"{name} must be an int or an iterable of ints, got {dims!r}") from exc
    for d in out:
        if isinstance(d, bool) or not isinstance(d, int) or d <= 0:
            raise ValueError(f"{name} entries must be positive integers, got {dims!r}")
    if not out and not allow_empty:
        raise ValueError(f"{name} cannot be empty")
    return out


def norm_config_value(norm) -> str | None:
    """Return a JSON friendly norm spec (``None``, ``"batchnorm"`` or ``"layernorm"``)."""
    if norm is None:
        return None
    if isinstance(norm, str):
        key = norm.strip().lower().replace("-", "_").replace(" ", "_")
        if key in ("", "none"):
            return None
        if key in ("batchnorm", "bn", "batch_norm"):
            return "batchnorm"
        if key in ("layernorm", "ln", "layer_norm"):
            return "layernorm"
        raise ValueError(f"Unknown normalization '{norm}'. Use None, 'batchnorm' or 'layernorm'.")
    if isinstance(norm, type) and issubclass(norm, Module):
        if issubclass(norm, BatchNorm):
            return "batchnorm"
        if issubclass(norm, LayerNorm):
            return "layernorm"
        raise ValueError(f"Unsupported normalization class {norm.__name__}")
    raise TypeError(f"norm must be None, a string or a Module class, got {type(norm).__name__}")


def build_norm(norm, num_features: int):
    """Build a normalization layer from a config spec (or return ``None``)."""
    spec = norm_config_value(norm)
    if spec is None:
        return None
    if spec == "batchnorm":
        return BatchNorm(num_features)
    return LayerNorm(num_features)


def activation_name(activation) -> str | None:
    if activation is None:
        return None
    if isinstance(activation, str):
        return activation
    raise TypeError(f"activation must be a string or None, got {type(activation).__name__}")


def metrics_to_config(metrics):
    """Return a JSON-safe representation of metrics (names) or ``None``."""
    if metrics is None:
        return None
    if isinstance(metrics, (str,)) or callable(metrics):
        metrics = [metrics]
    names = {
        "Accuracy": "accuracy",
        "BinaryAccuracy": "binary_accuracy",
        "MeanSquaredError": "mse",
        "MeanAbsoluteError": "mae",
        "R2Score": "r2",
    }
    out = []
    for m in metrics:
        if isinstance(m, str):
            out.append(m)
        elif hasattr(m, "name") and isinstance(m.name, str) and type(m).__name__ in names:
            out.append(names[type(m).__name__])
        else:
            return None
    return out


def validate_input_shape(input_shape, allow_2d: bool = False) -> tuple[int, ...]:
    """Validate CNN ``input_shape``; returns ``(H, W, C)``."""
    if isinstance(input_shape, (int, np.integer)) and not isinstance(input_shape, bool):
        if allow_2d:
            return (int(input_shape),)
        raise ValueError("input_shape for image models must be (height, width, channels)")
    try:
        shape = tuple(int(s) for s in input_shape)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"input_shape must be a tuple of ints, got {input_shape!r}") from exc
    if allow_2d and len(shape) == 1:
        for s in shape:
            if s <= 0:
                raise ValueError(f"input_shape entries must be positive, got {shape}")
        return shape
    if len(shape) != 3:
        raise ValueError(f"input_shape must be (height, width, channels), got {shape}")
    for s in shape:
        if s <= 0:
            raise ValueError(f"input_shape entries must be positive, got {shape}")
    return shape


class Architecture(Model):
    """Base class for high-level model architectures.

    Architectures build their layers in ``__init__`` and compile themselves
    with sensible defaults (loss / optimizer), while still allowing explicit
    overrides.  Subclasses implement ``forward``/``backward`` and must return
    their constructor arguments from :meth:`get_config` so that
    ``from_config(config)`` (used by :func:`neuralpy.load_model`) rebuilds an
    identical architecture.
    """

    #: default loss (class, instance or registered name); ``None`` disables auto-compile
    default_loss = None

    def _configure(
        self,
        loss=None,
        optimizer=None,
        lr: float = 1e-3,
        l1: float = 0.0,
        l2: float = 0.0,
        metrics=None,
        default_loss=None,
    ):
        """Compile the model with the given (or default) loss and optimizer."""
        lr = check_positive_finite(lr, "lr")
        if loss is None:
            loss = self.default_loss if default_loss is None else default_loss
        if loss is None:
            return self
        if isinstance(loss, type):
            loss = loss()
        if optimizer is None:
            optimizer = Adam(lr=lr)
        elif isinstance(optimizer, str):
            # A registered optimizer name has no user-configured learning rate,
            # so the architecture's ``lr`` argument defines it.  Explicit
            # optimizer instances keep their own lr.
            optimizer = resolve_optimizer(optimizer)
            optimizer.lr = lr
        self.compile(optimizer=resolve_optimizer(optimizer), loss=resolve_loss(loss), metrics=metrics, l1=l1, l2=l2)
        return self

    @staticmethod
    def _seed_rngs(model, seed):
        if seed is not None:
            model.seed(seed)
        return model

    def _check_training_input(self, x, expected_last_dim: int, where: str) -> np.ndarray:
        arr = np.asarray(x)
        if arr.ndim == 0:
            raise ValueError(f"{where} input must have at least one dimension")
        if arr.shape[-1] != expected_last_dim:
            raise ValueError(
                f"{where} expected input with last dimension {expected_last_dim}, got shape {arr.shape}"
            )
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        return arr

    # ------------------------------------------------------- device execution
    def _model_executor(self):
        """Return a device-resident executor for this model, or ``None``.

        Mirrors :meth:`neuralpy.core.model.Sequential._model_executor`: backends
        such as CUDA/hybrid/auto can run a whole ``Dense`` + activation stack
        without per-op host round-trips.  The executor is cached on the model and
        invalidated when the layer count changes or the model is re-cast /
        reloaded (see :meth:`neuralpy.core.layer.Module._invalidate_executor`).
        """
        backend = self.__dict__.get("_execution_backend")
        if backend is None:
            return None
        layers = getattr(self, "layers", None)
        if layers is None:
            return None
        cached = self.__dict__.get("_model_executor_cache")
        n_layers = len(layers)
        if cached is not None and cached[0] == n_layers:
            return cached[1]
        try:
            executor = backend.model_executor(self)
        except Exception:
            executor = None
        object.__setattr__(self, "_model_executor_cache", (n_layers, executor))
        return executor


__all__ = [
    "Architecture",
    "resolve_dims",
    "norm_config_value",
    "build_norm",
    "activation_name",
    "validate_input_shape",
    "metrics_to_config",
    "get_rng",
    "resolve_norm",
]

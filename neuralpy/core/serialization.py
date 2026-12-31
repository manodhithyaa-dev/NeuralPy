"""Model / optimizer (de)serialization and layer config reconstruction.

A saved NeuralPy model is a standard ``.npz`` archive (no pickle needed):

* ``state/<param name>``  – parameter and buffer arrays
* ``opt/<param name>/<field>`` – optimizer state arrays (optional)
* ``__meta__`` – a JSON document describing the model class, its constructor
  configuration, loss, optimizer and regularisation strengths.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

_STATE_PREFIX = "state/"
_OPT_PREFIX = "opt/"
_MASK_PREFIX = "mask/"
_META_KEY = "__meta__"


# ----------------------------------------------------------------- JSON helpers
def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, tuple):
        return list(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


# ----------------------------------------------------------- layer config API
def _layer_class_map():
    from .. import layers as L

    names = [
        "Dense",
        "ReLU",
        "LeakyReLU",
        "Sigmoid",
        "Tanh",
        "Softmax",
        "GELU",
        "Identity",
        "Dropout",
        "BatchNorm",
        "LayerNorm",
        "Flatten",
        "Conv2D",
        "MaxPool2D",
        "AvgPool2D",
        "GlobalAveragePooling2D",
        "Embedding",
        "MultiHeadAttention",
        "TransformerBlock",
        "Residual",
        "ResidualMLPBlock",
    ]
    return {n: getattr(L, n) for n in names}


def layer_to_config(layer) -> dict:
    """Return a JSON-serialisable config dict including the class name."""
    config = layer.get_config()
    if not isinstance(config, dict):
        raise TypeError(f"{type(layer).__name__}.get_config() must return a dict")
    out = {"type": type(layer).__name__}
    out.update(config)
    return out


def layer_from_config(config: dict):
    """Rebuild a layer from a config dict produced by :func:`layer_to_config`."""
    if not isinstance(config, dict) or "type" not in config:
        raise ValueError(f"layer config must be a dict with a 'type' key, got {config!r}")
    cfg = dict(config)
    layer_type = cfg.pop("type")
    from ..layers import Residual

    if layer_type == "Residual":
        block = layer_from_config(cfg["block"])
        shortcut = cfg.get("shortcut")
        shortcut = layer_from_config(shortcut) if shortcut is not None else None
        return Residual(block, shortcut)
    classes = _layer_class_map()
    if layer_type not in classes:
        raise ValueError(f"Unknown layer type '{layer_type}'. Known: {sorted(classes)}")
    return classes[layer_type](**cfg)


def layers_from_config(configs) -> list:
    return [layer_from_config(c) for c in configs]


# ------------------------------------------------------- loss / optimizer meta
def _loss_to_meta(loss) -> dict | None:
    from ..losses import BinaryCrossEntropy, CrossEntropy, Huber, MAE, MSE

    known = {c.__name__: c for c in (MSE, MAE, Huber, CrossEntropy, BinaryCrossEntropy)}
    name = type(loss).__name__
    if name in known and hasattr(loss, "get_config"):
        return {"type": name, "config": loss.get_config()}
    return None


def _loss_from_meta(meta: dict | None):
    if meta is None:
        return None
    if not isinstance(meta, dict):
        raise ValueError(f"Corrupted loss metadata: expected a dict, got {type(meta).__name__}")
    from ..losses import BinaryCrossEntropy, CrossEntropy, Huber, MAE, MSE

    known = {c.__name__: c for c in (MSE, MAE, Huber, CrossEntropy, BinaryCrossEntropy)}
    name = meta.get("type")
    if name not in known:
        raise ValueError(f"Cannot reconstruct loss of type '{name}'")
    config = meta.get("config", {})
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError(f"Corrupted loss config: expected a dict, got {type(config).__name__}")
    try:
        return known[name](**config)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid configuration for loss '{name}': {exc}") from exc


def _optimizer_to_meta(opt) -> dict | None:
    from ..optimizers import SGD, Adam, AdamW, RMSProp

    known = {c.__name__ for c in (SGD, RMSProp, Adam, AdamW)}
    name = type(opt).__name__
    if name in known:
        return {"type": name, "config": opt.get_config()}
    return None


def _optimizer_from_meta(meta: dict | None):
    if meta is None:
        return None
    if not isinstance(meta, dict):
        raise ValueError(f"Corrupted optimizer metadata: expected a dict, got {type(meta).__name__}")
    from ..optimizers import SGD, Adam, AdamW, RMSProp

    known = {c.__name__: c for c in (SGD, RMSProp, Adam, AdamW)}
    name = meta.get("type")
    if name not in known:
        raise ValueError(f"Cannot reconstruct optimizer of type '{name}'")
    config = meta.get("config", {})
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError(f"Corrupted optimizer config: expected a dict, got {type(config).__name__}")
    try:
        return known[name](**config)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid configuration for optimizer '{name}': {exc}") from exc


def _optimizer_config_updates(meta: dict | None) -> dict:
    """Validate an optimizer metadata config and return attribute updates.

    Only options present in the stored config are returned, so partial or
    legacy metadata does not reset unspecified optimizer options.  The full
    config is validated by constructing a temporary built-in optimizer.
    """
    if meta is None:
        return {}
    if not isinstance(meta, dict):
        raise ValueError(f"Corrupted optimizer metadata: expected a dict, got {type(meta).__name__}")
    cfg = meta.get("config", {})
    if cfg is None:
        cfg = {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Corrupted optimizer config: expected a dict, got {type(cfg).__name__}")
    saved = _optimizer_from_meta(meta)
    if saved is None:
        return {}
    allowed = saved.get_config()
    updates = {}
    for key in cfg:
        if not isinstance(key, str) or key not in allowed:
            raise ValueError(f"Corrupted optimizer config: unknown option {key!r}")
        updates[key] = getattr(saved, key)
    return updates


# -------------------------------------------------------------- archive paths
def _resolve_save_path(path) -> Path:
    p = Path(path)
    if p.suffix == "":
        p = p.with_suffix(".npz")
    elif p.suffix.lower() != ".npz":
        raise ValueError(
            f"NeuralPy archives must use the '.npz' extension (got '{p.name}'). "
            "Pickle-based formats are intentionally not supported."
        )
    if p.exists() and p.is_dir():
        raise IsADirectoryError(f"Save path is a directory: {p}")
    return p


def _resolve_load_path(path) -> Path:
    p = Path(path)
    if p.is_file():
        return p
    if p.suffix == "" and p.with_suffix(".npz").is_file():
        return p.with_suffix(".npz")
    raise FileNotFoundError(f"Model file not found: {path}")


def _read_archive(path):
    p = _resolve_load_path(path)
    with np.load(p, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    meta = None
    if _META_KEY in arrays:
        try:
            meta = json.loads(str(arrays.pop(_META_KEY)[()]))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Corrupted metadata in '{p}': {exc}") from exc
        if not isinstance(meta, dict):
            raise ValueError(
                f"Corrupted metadata in '{p}': expected a JSON object, got {type(meta).__name__}"
            )
    return arrays, meta, p


# ----------------------------------------------------------- optimizer arrays
def _flatten_optimizer_state(optimizer) -> dict:
    arrays = {}
    state = optimizer.state_dict()["state"]
    for name, st in state.items():
        for key, value in st.items():
            arrays[f"{_OPT_PREFIX}{name}/{key}"] = np.asarray(value)
    return arrays


def _unflatten_optimizer_state(arrays: dict) -> dict:
    state = {}
    for key, arr in arrays.items():
        if not key.startswith(_OPT_PREFIX):
            continue
        rest = key[len(_OPT_PREFIX) :]
        if "/" not in rest:
            raise ValueError(f"Malformed optimizer state key: {key}")
        name, field = rest.rsplit("/", 1)
        if not name or not field:
            raise ValueError(f"Malformed optimizer state key: {key}")
        value = arr
        if arr.ndim == 0 and np.issubdtype(arr.dtype, np.integer):
            value = int(arr)
        state.setdefault(name, {})[field] = value
    return state


def _prepare_optimizer_payload(model, payload: dict) -> dict:
    """Validate an optimizer payload (config + state) against ``model``.

    Raises without touching the model or optimizer, and returns a normalized
    payload that can be applied safely.
    """
    from ..optimizers.base import _validate_optimizer_state_dict, validate_optimizer_state_shapes

    lr, weight_decay, state = _validate_optimizer_state_dict(payload)
    param_shapes = {name: tuple(p.shape) for name, p in model.named_parameters()}
    validate_optimizer_state_shapes(state, param_shapes)
    normalized = {"state": state}
    if lr is not None:
        normalized["lr"] = lr
    if weight_decay is not None:
        normalized["weight_decay"] = weight_decay
    return normalized


# ------------------------------------------------------------------ save model
def _model_metadata(model) -> dict:
    meta = {
        "format": "neuralpy",
        "format_version": 1,
        "model_class": type(model).__name__,
        "config": None,
        "loss": None,
        "optimizer": None,
        "l1": float(getattr(model, "l1", 0.0)),
        "l2": float(getattr(model, "l2", 0.0)),
    }
    try:
        meta["config"] = model.get_config()
    except NotImplementedError:
        meta["config"] = None
    explicit_backend = model.__dict__.get("_execution_backend")
    if explicit_backend is not None:
        # Only persist an explicitly configured backend. Models using the
        # process/context default remain portable and follow the environment
        # that loads them.
        meta["execution_config"] = explicit_backend.config.to_dict()
    meta["loss"] = _loss_to_meta(model.loss_fn) if model.loss_fn is not None else None
    meta["optimizer"] = _optimizer_to_meta(model.optimizer) if model.optimizer is not None else None
    return meta


def save_model(model, path, include_optimizer: bool = True) -> str:
    """Save a model archive and return the actual file path written."""
    if not hasattr(model, "state_dict"):
        raise TypeError("save_model expects a Module/Model instance")
    arrays = {f"{_STATE_PREFIX}{k}": np.asarray(v) for k, v in model.state_dict().items()}
    # Pruning masks live on Parameter objects rather than in state_dict; store
    # them separately so loading a pruned model keeps its constraints active.
    for name, p in model.named_parameters():
        mask = getattr(p, "mask", None)
        if mask is not None:
            arrays[f"{_MASK_PREFIX}{name}"] = np.asarray(mask, dtype=bool)
    meta = _model_metadata(model)
    if include_optimizer and model.optimizer is not None:
        arrays.update(_flatten_optimizer_state(model.optimizer))
    arrays[_META_KEY] = np.array(json.dumps(meta, default=_json_default))
    out_path = _resolve_save_path(path)
    with open(out_path, "wb") as fh:
        np.savez(fh, **arrays)
    return str(out_path)


# ------------------------------------------------------------------ load model
_LEGACY_KEY = re.compile(r"^(\d+)_(W|b|gamma|beta|mean|var)$")
_LEGACY_SUFFIX = {"mean": "running_mean", "var": "running_var"}


def _extract_state(arrays: dict, path) -> dict:
    modern = {k[len(_STATE_PREFIX) :]: v for k, v in arrays.items() if k.startswith(_STATE_PREFIX)}
    if modern:
        return modern
    raw = {
        k: v
        for k, v in arrays.items()
        if not k.startswith(_OPT_PREFIX) and not k.startswith(_MASK_PREFIX)
    }
    if not raw:
        raise ValueError(f"'{path}' does not contain any model weights")
    # Backwards compatibility with the original legacy/neural_network.py format
    # ("0_W", "0_b", "2_gamma", "2_mean", ...).
    legacy = {}
    for key, value in raw.items():
        match = _LEGACY_KEY.match(key)
        if match is None:
            raise ValueError(
                f"Unrecognised checkpoint key '{key}' in '{path}' (not a NeuralPy archive)"
            )
        idx, suffix = match.group(1), match.group(2)
        name = _LEGACY_SUFFIX.get(suffix, suffix)
        legacy[f"layers.{idx}.{name}"] = value
    return legacy


def _prepare_archive_masks(model, arrays: dict):
    """Validate stored ``mask/<param name>`` arrays before mutating the model.

    Returns ``None`` when the archive has no mask entries (legacy behaviour:
    existing masks are left untouched), otherwise a validated name -> bool
    array mapping.
    """
    masks = {
        k[len(_MASK_PREFIX) :]: np.asarray(v, dtype=bool)
        for k, v in arrays.items()
        if k.startswith(_MASK_PREFIX)
    }
    if not masks:
        return None
    params = dict(model.named_parameters())
    for name, mask in masks.items():
        if name not in params:
            raise ValueError(f"Pruning mask refers to unknown parameter '{name}'")
        p = params[name]
        if tuple(mask.shape) != tuple(p.shape):
            raise ValueError(
                f"pruning mask shape {mask.shape} does not match parameter '{name}' shape {p.shape}"
            )
    return masks


def _apply_archive_masks(model, masks) -> None:
    """Apply validated pruning masks from :func:`_prepare_archive_masks`.

    When the archive contains masks they are authoritative: parameters with a
    stored mask receive it (and are re-zeroed at masked entries), and masks on
    parameters absent from the archive are cleared.
    """
    if masks is None:
        return
    for name, p in model.named_parameters():
        if name in masks:
            p.mask = masks[name].copy()
            p.apply_mask()
        elif getattr(p, "mask", None) is not None:
            p.mask = None


def load_model_weights(model, path, strict: bool = True, load_optimizer: bool = True):
    """Load weights (and optimizer state) from an archive into an existing model.

    All compatibility checks (state keys/shapes, pruning masks and optimizer
    class/state) are performed before any model or optimizer state is mutated,
    so a failed load leaves the model unchanged.
    """
    arrays, meta, resolved = _read_archive(path)
    state = _extract_state(arrays, resolved)
    masks = _prepare_archive_masks(model, arrays)
    opt_arrays = {k: v for k, v in arrays.items() if k.startswith(_OPT_PREFIX)}
    opt_meta = (meta or {}).get("optimizer")
    opt_payload = None
    opt_config_updates = None
    if load_optimizer and model.optimizer is not None and (opt_arrays or opt_meta is not None):
        current_name = type(model.optimizer).__name__
        if opt_meta is not None:
            if not isinstance(opt_meta, dict):
                raise ValueError(
                    f"Corrupted optimizer metadata: expected a dict, got {type(opt_meta).__name__}"
                )
            if opt_meta.get("type") != current_name:
                raise ValueError(
                    f"Checkpoint optimizer is '{opt_meta.get('type')}' but the model uses '{current_name}'. "
                    "Recompile with the matching optimizer or pass load_optimizer=False."
                )
            opt_config_updates = _optimizer_config_updates(opt_meta)
        opt_payload = {"state": _unflatten_optimizer_state(opt_arrays)}
        if opt_meta is not None:
            cfg = opt_meta.get("config", {})
            if cfg is None:
                cfg = {}
            for key in ("lr", "weight_decay"):
                if key in cfg:
                    opt_payload[key] = cfg[key]
        opt_payload = _prepare_optimizer_payload(model, opt_payload)
    # All validation is complete; load_state_dict itself validates shapes
    # before writing, so these mutations cannot fail halfway.
    model.load_state_dict(state, strict=strict)
    _apply_archive_masks(model, masks)
    if opt_payload is not None:
        model.optimizer.load_state_dict(opt_payload)
        if opt_config_updates:
            for key, value in opt_config_updates.items():
                setattr(model.optimizer, key, value)
    return model


def load_model(path, strict: bool = True):
    """Reconstruct a compiled model from a saved archive.

    Requires that the saved model provided a constructor configuration
    (Sequential/NeuralNetwork and all built-in architectures do).
    """
    arrays, meta, resolved = _read_archive(path)
    if meta is None:
        raise ValueError(
            f"'{resolved}' has no metadata; construct the model manually and call model.load(path)"
        )
    config = meta.get("config")
    if config is None:
        raise ValueError(
            f"'{resolved}' does not contain a reconstruction config; "
            "construct the model manually and call model.load(path)"
        )
    if not isinstance(config, dict):
        raise ValueError(
            f"Corrupted model config in '{resolved}': expected a dict, got {type(config).__name__}"
        )
    from ..architectures.registry import get_architecture
    from .model import NeuralNetwork, Sequential

    execution_config = meta.get("execution_config")
    if execution_config is not None:
        if not isinstance(execution_config, dict):
            raise ValueError(
                f"Corrupted execution_config in '{resolved}': expected a dict, "
                f"got {type(execution_config).__name__}"
            )
        from ..backends import ExecutionConfig

        try:
            execution_config = ExecutionConfig(**execution_config)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Corrupted execution_config in '{resolved}': {exc}"
            ) from exc

    class_name = meta.get("model_class")
    model_cls = {"Sequential": Sequential, "NeuralNetwork": NeuralNetwork}.get(class_name)
    if model_cls is None:
        model_cls = get_architecture(class_name)
    model = model_cls.from_config(config)
    if model is None:
        raise ValueError(f"from_config() of {model_cls.__name__} returned None")
    if execution_config is not None:
        model.set_backend(execution_config)
    loss = _loss_from_meta(meta.get("loss"))
    optimizer = _optimizer_from_meta(meta.get("optimizer"))
    if loss is not None and optimizer is not None:
        model.compile(
            optimizer=optimizer,
            loss=loss,
            l1=meta.get("l1", 0.0),
            l2=meta.get("l2", 0.0),
        )
    state = _extract_state(arrays, resolved)
    masks = _prepare_archive_masks(model, arrays)
    opt_arrays = {k: v for k, v in arrays.items() if k.startswith(_OPT_PREFIX)}
    opt_payload = None
    if optimizer is not None and opt_arrays:
        payload = {"state": _unflatten_optimizer_state(opt_arrays)}
        cfg = (meta.get("optimizer") or {}).get("config", {})
        if cfg is None:
            cfg = {}
        if not isinstance(cfg, dict):
            raise ValueError(f"Corrupted optimizer config: expected a dict, got {type(cfg).__name__}")
        for key in ("lr", "weight_decay"):
            if key in cfg:
                payload[key] = cfg[key]
        opt_payload = _prepare_optimizer_payload(model, payload)
    model.load_state_dict(state, strict=strict)
    _apply_archive_masks(model, masks)
    if opt_payload is not None:
        optimizer.load_state_dict(opt_payload)
    return model


__all__ = [
    "layer_to_config",
    "layer_from_config",
    "layers_from_config",
    "save_model",
    "load_model",
    "load_model_weights",
]

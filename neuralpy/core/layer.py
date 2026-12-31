"""Module / Layer base classes: parameter registration, modes and RNGs."""

from __future__ import annotations

import operator
from collections.abc import MutableMapping

import numpy as np

from ..utils.random import get_global_rng
from .parameter import Parameter


class Module:
    """Base class for every neural network component.

    A :class:`Module` is a container of:

    * **parameters** (:class:`Parameter` objects assigned as attributes),
    * **buffers** (non-trainable arrays registered with :meth:`register_buffer`,
      e.g. BatchNorm running statistics),
    * **child modules** (other ``Module`` instances assigned as attributes).

    Registration is automatic: assigning a ``Parameter`` or ``Module`` to an
    attribute registers it.  Parameter names are derived from the attribute
    path (e.g. ``layers.0.W``).

    Training mode
    -------------
    ``train()`` / ``eval()`` set the mode recursively.  ``forward`` methods
    accept an explicit ``training`` argument and every composite module passes
    the resolved flag down to its children, so ``model(x, training=True)`` works
    even when the model flag is ``eval``.
    """

    def __init__(self):
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_modules", {})
        object.__setattr__(self, "_buffers", {})
        object.__setattr__(self, "_training", False)
        object.__setattr__(self, "_rng", None)
        object.__setattr__(self, "name", "")
        object.__setattr__(self, "_execution_backend", None)

    # ------------------------------------------------------------------ attrs
    def __setattr__(self, key, value):
        params = self.__dict__.get("_parameters")
        if params is not None:
            mods = self.__dict__.get("_modules")
            bufs = self.__dict__.get("_buffers")
            if isinstance(value, Parameter):
                params[key] = value
            elif key in params:
                del params[key]
            if isinstance(value, Module):
                mods[key] = value
                parent_backend = self.__dict__.get("_execution_backend")
                if parent_backend is not None:
                    value._bind_backend(parent_backend)
            elif key in mods:
                del mods[key]
            if bufs is not None and key in bufs:
                if not isinstance(value, np.ndarray):
                    value = np.asarray(value, dtype=bufs[key].dtype)
                if value.shape != bufs[key].shape:
                    raise ValueError(
                        f"buffer '{key}' must keep shape {bufs[key].shape}, got {value.shape}"
                    )
                bufs[key] = value
        object.__setattr__(self, key, value)

    def register_parameter(self, name, data, requires_grad: bool = True, decay: bool = True) -> Parameter:
        """Create, register and return a :class:`Parameter` attribute."""
        param = Parameter(data, name=name, requires_grad=requires_grad, decay=decay)
        setattr(self, name, param)
        return param

    def register_buffer(self, name, value) -> np.ndarray:
        """Register a non-trainable state array (persisted in state dicts)."""
        arr = np.asarray(value)
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        if name in self._buffers and self._buffers[name].shape != arr.shape:
            raise ValueError(
                f"buffer '{name}' must keep shape {self._buffers[name].shape}, got {arr.shape}"
            )
        self._buffers[name] = arr
        object.__setattr__(self, name, arr)
        return arr

    # ------------------------------------------------------- parameter access
    def named_parameters(self, prefix: str = ""):
        """Yield ``(qualified_name, Parameter)`` depth-first, without duplicates.

        Parameters shared between multiple attributes/submodules (or a module
        referenced under several names) are yielded once under the first path
        encountered, matching PyTorch's deduplication behaviour.  This keeps
        optimizer updates, state dicts, memory accounting and gradient
        snapshots from processing a shared parameter multiple times.
        """
        seen = set()
        yield from self._named_parameters_dedup(prefix, seen)

    def _named_parameters_dedup(self, prefix: str, seen: set):
        for name, param in self._parameters.items():
            if id(param) in seen:
                continue
            seen.add(id(param))
            yield f"{prefix}{name}", param
        for child_name, child in self._modules.items():
            yield from child._named_parameters_dedup(f"{prefix}{child_name}.", seen)

    def parameters(self):
        """Return a list of unique :class:`Parameter` objects."""
        seen = set()
        result = []
        for _, p in self.named_parameters():
            if id(p) not in seen:
                seen.add(id(p))
                result.append(p)
        return result

    def named_buffers(self, prefix: str = ""):
        """Yield ``(qualified_name, buffer)`` depth-first, without duplicates."""
        seen = set()
        yield from self._named_buffers_dedup(prefix, seen)

    def _named_buffers_dedup(self, prefix: str, seen: set):
        for name, buf in self._buffers.items():
            if id(buf) in seen:
                continue
            seen.add(id(buf))
            yield f"{prefix}{name}", buf
        for child_name, child in self._modules.items():
            yield from child._named_buffers_dedup(f"{prefix}{child_name}.", seen)

    def buffers(self):
        seen = set()
        result = []
        for _, b in self.named_buffers():
            if id(b) not in seen:
                seen.add(id(b))
                result.append(b)
        return result

    def named_modules(self, prefix: str = ""):
        """Yield ``(qualified_name, module)`` including ``self`` as ``""``."""
        yield prefix[:-1] if prefix else "", self
        for child_name, child in self._modules.items():
            yield from child.named_modules(f"{prefix}{child_name}.")

    def modules(self):
        seen = set()
        result = []
        for _, m in self.named_modules():
            if id(m) not in seen:
                seen.add(id(m))
                result.append(m)
        return result

    def children(self):
        return list(self._modules.values())

    def zero_grad(self) -> None:
        """Reset all parameter gradients to zero."""
        for p in self.parameters():
            p.zero_grad()

    def astype(self, dtype) -> "Module":
        """Cast all parameters and floating buffers to ``dtype`` in place.

        Enables genuine float32 execution end to end (parameters, gradients,
        buffers and therefore the native/CUDA kernels all run in the requested
        precision).  Returns ``self`` for chaining.
        """
        dtype = np.dtype(dtype)
        if not np.issubdtype(dtype, np.floating):
            raise TypeError(f"Module dtype must be floating point, got {dtype}")
        backend = self.__dict__.get("_execution_backend")
        if (
            dtype == np.dtype(np.float64)
            and backend is not None
            and getattr(backend, "device", None) in ("cuda", "hybrid")
        ):
            import warnings

            warnings.warn(
                "CUDA/hybrid execution is float32-only; float64 parameters will "
                "run on the CPU/NumPy path. Use model.astype(np.float32) to keep "
                "execution on the GPU.",
                RuntimeWarning,
                stacklevel=2,
            )
        for p in self.parameters():
            p.astype(dtype)
        for name, buf in self._buffers.items():
            if isinstance(buf, np.ndarray) and np.issubdtype(buf.dtype, np.floating):
                new = buf.astype(dtype)
                self._buffers[name] = new
                object.__setattr__(self, name, new)
        # Parameter arrays were replaced, so any device-resident executor holds
        # stale buffers.
        self._invalidate_executor()
        return self

    # Convenient alias mirroring the device API.
    def to_dtype(self, dtype) -> "Module":
        return self.astype(dtype)

    def _maybe_cast_for_backend(self) -> "Module":
        """Cast float64 parameters to float32 when a GPU backend is bound.

        The CUDA/hybrid kernels are float32-only; casting on ``to("cuda")`` /
        ``device="cuda"`` keeps GPU execution genuine instead of silently
        falling back to the CPU.  NumPy and native CPU keep the model dtype.
        """
        backend = self.__dict__.get("_execution_backend")
        if backend is None:
            return self
        if getattr(backend, "device", None) in ("cuda", "hybrid"):
            if any(p.data.dtype == np.float64 for p in self.parameters()):
                self.astype(np.float32)
        return self

    # ----------------------------------------------------- pickle / deepcopy
    _TRANSIENT_ATTRS = ("_model_executor_cache", "_executor_active")

    def _invalidate_executor(self) -> None:
        """Drop any cached device-resident executor for this module tree.

        Called when host parameter storage changes out from under a device
        executor (``astype`` replaces arrays; ``load_state_dict`` overwrites
        values in place).  The executor is rebuilt lazily on the next forward.
        """
        for module in self.modules():
            object.__setattr__(module, "_model_executor_cache", None)
        backend = self.__dict__.get("_execution_backend")
        if backend is not None:
            invalidate = getattr(backend, "invalidate_model_executor", None)
            if callable(invalidate):
                try:
                    invalidate(self)
                except Exception:
                    pass

    def __getstate__(self):
        state = dict(self.__dict__)
        for key in self._TRANSIENT_ATTRS:
            state.pop(key, None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    def count_params(self, trainable_only: bool = True) -> int:
        total = 0
        for p in self.parameters():
            if trainable_only and not p.requires_grad:
                continue
            total += p.size
        return total

    def state_dict(self) -> dict:
        """Return a flat ``name -> ndarray`` mapping of parameters and buffers."""
        state = {}
        for name, p in self.named_parameters():
            state[name] = p.data
        for name, b in self.named_buffers():
            if name not in state:
                state[name] = b
        return state

    def load_state_dict(self, state: dict, strict: bool = True) -> "Module":
        """Copy values from ``state`` into this module's parameters/buffers.

        Shapes must match exactly.  With ``strict=True`` missing or unexpected
        keys raise :class:`ValueError`; otherwise only matching keys are loaded.
        """
        if not isinstance(state, dict):
            raise TypeError(f"state must be a dict, got {type(state).__name__}")
        local = {}
        params = {}
        for name, p in self.named_parameters():
            local[name] = p.data
            params[name] = p
        for name, b in self.named_buffers():
            local.setdefault(name, b)
        missing = sorted(set(local) - set(state))
        unexpected = sorted(set(state) - set(local))
        if strict and (missing or unexpected):
            parts = []
            if missing:
                parts.append(f"missing keys: {missing}")
            if unexpected:
                parts.append(f"unexpected keys: {unexpected}")
            raise ValueError("state_dict mismatch (" + "; ".join(parts) + ")")
        # Validate and convert every matching entry before writing anything so
        # a shape mismatch or cast error leaves the module untouched.
        updates = {}
        for name in local:
            if name not in state:
                continue
            target = local[name]
            value = np.asarray(state[name])
            if value.shape != target.shape:
                raise ValueError(
                    f"shape mismatch for '{name}': expected {target.shape}, got {value.shape}"
                )
            updates[name] = value.astype(target.dtype, copy=False)
        for name, value in updates.items():
            local[name][...] = value
        # Pruning masks belong to the Parameter and must remain in force after
        # loading weights (e.g. from a checkpoint or another model copy).
        for p in params.values():
            p.apply_mask()
        # Host values changed in place; any device-resident executor is stale.
        self._invalidate_executor()
        return self

    # ------------------------------------------------------- execution backend
    @property
    def execution_backend(self):
        """Return the explicitly configured backend or the active context backend."""
        backend = self.__dict__.get("_execution_backend")
        if backend is not None:
            return backend
        from ..backends.device import current_backend

        return current_backend()

    # Convenient read-only alias.
    @property
    def backend(self):
        return self.execution_backend

    @property
    def execution_config(self):
        return self.execution_backend.config

    @property
    def device(self):
        """Requested device name for this module (e.g. ``"numpy"`` or ``"cpu"``)."""
        return self.execution_config.device

    def _bind_backend(self, backend):
        object.__setattr__(self, "_execution_backend", backend)
        for child in self._modules.values():
            child._bind_backend(backend)
        return self

    def set_backend(self, backend):
        """Attach an execution backend to this module and all submodules.

        ``backend`` may be a backend instance, a device string, an
        :class:`~neuralpy.backends.ExecutionConfig`, or a config dict.
        """
        from ..backends.base import ExecutionBackend
        from ..backends.device import get_backend

        if isinstance(backend, ExecutionBackend):
            resolved = backend
        else:
            resolved = get_backend(backend)
        return self._bind_backend(resolved)

    def set_device(self, device, **config_overrides):
        """Select a device for this module tree, optionally overriding config fields."""
        from dataclasses import replace

        from ..backends import ExecutionConfig, get_backend, normalize_device

        existing = self.__dict__.get("_execution_backend")
        base = existing.config if existing is not None else ExecutionConfig()
        device = normalize_device(device)
        if config_overrides:
            cfg = replace(base, device=device, **config_overrides)
        else:
            cfg = base.with_device(device)
        self._bind_backend(get_backend(cfg))
        return self._maybe_cast_for_backend()

    def to(self, device, **config_overrides):
        """Alias for :meth:`set_device`."""
        return self.set_device(device, **config_overrides)

    def execution_summary(self) -> dict:
        """Return backend/device details for this module."""
        return self.execution_backend.execution_summary()

    def _backend_scope(self):
        from contextlib import nullcontext

        backend = self.__dict__.get("_execution_backend")
        if backend is None:
            return nullcontext()
        from ..backends.device import use_backend

        return use_backend(backend)

    # ----------------------------------------------------------- train / eval
    @property
    def training(self) -> bool:
        return self._training

    def train(self, mode: bool = True) -> "Module":
        """Set training mode recursively and return ``self``."""
        mode = bool(mode)
        for m in self.modules():
            object.__setattr__(m, "_training", mode)
        return self

    def eval(self) -> "Module":
        """Set evaluation mode recursively and return ``self``."""
        return self.train(False)

    def _resolve_training(self, training=None) -> bool:
        return self._training if training is None else bool(training)

    # -------------------------------------------------------------- rng/seed
    @property
    def rng(self) -> np.random.Generator:
        """Generator owned by this module (falls back to the global default)."""
        rng = self._rng
        return get_global_rng() if rng is None else rng

    def seed(self, seed) -> "Module":
        """Seed this module and all submodules deterministically."""
        mods = self.modules()
        children = np.random.SeedSequence(seed).spawn(len(mods))
        for m, child in zip(mods, children):
            object.__setattr__(m, "_rng", np.random.default_rng(child))
        return self

    # ------------------------------------------------------------ aux losses
    def auxiliary_loss(self) -> float:
        """Weighted auxiliary loss from the most recent forward pass.

        Most modules have no auxiliary loss and return 0.0; mixture-of-experts
        layers override this to report their load-balancing loss.
        """
        return 0.0

    # ---------------------------------------------------------------- calling
    def forward(self, *args, **kwargs):
        raise NotImplementedError(f"{type(self).__name__} does not implement forward()")

    def __call__(self, *args, training=None, **kwargs):
        backend = self.__dict__.get("_execution_backend")
        if backend is None:
            return self.forward(*args, training=training, **kwargs)
        from ..backends.device import use_backend

        with use_backend(backend):
            return self.forward(*args, training=training, **kwargs)

    def backward(self, grad):
        raise NotImplementedError(f"{type(self).__name__} does not implement backward()")

    # ------------------------------------------------------------- reporting
    def extra_repr(self) -> str:
        return ""

    def __repr__(self) -> str:
        extra = self.extra_repr()
        children = ", ".join(f"({k}): {v!r}" for k, v in self._modules.items())
        parts = [p for p in (extra, children) if p]
        return f"{type(self).__name__}({', '.join(parts)})"

    # ------------------------------------------------------------- config API
    def get_config(self) -> dict:
        """Return a JSON-serialisable constructor configuration."""
        raise NotImplementedError(f"{type(self).__name__} does not provide get_config()")


class ModuleList(Module):
    """Ordered container of child modules (names ``"0"``, ``"1"``, ...)."""

    def __init__(self, modules=None):
        super().__init__()
        if modules is not None:
            for m in modules:
                self.append(m)

    def append(self, module: Module) -> None:
        if not isinstance(module, Module):
            raise TypeError(f"ModuleList only accepts Module instances, got {type(module).__name__}")
        self._modules[str(len(self._modules))] = module
        backend = self.__dict__.get("_execution_backend")
        if backend is not None:
            module._bind_backend(backend)

    def extend(self, modules) -> None:
        for m in modules:
            self.append(m)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return ModuleList(list(self._modules.values())[index])
        try:
            index = operator.index(index)
        except TypeError as exc:
            raise TypeError(
                f"ModuleList indices must be integers or slices, not {type(index).__name__}"
            ) from exc
        n = len(self._modules)
        idx = index if index >= 0 else n + index
        if not 0 <= idx < n:
            raise IndexError("ModuleList index out of range")
        return self._modules[str(idx)]

    def __setitem__(self, index: int, module: Module) -> None:
        if not isinstance(module, Module):
            raise TypeError(f"ModuleList only accepts Module instances, got {type(module).__name__}")
        try:
            index = operator.index(index)
        except TypeError as exc:
            raise TypeError(
                f"ModuleList indices must be integers or slices, not {type(index).__name__}"
            ) from exc
        n = len(self._modules)
        idx = index if index >= 0 else n + index
        if not 0 <= idx < n:
            raise IndexError("ModuleList index out of range")
        self._modules[str(idx)] = module
        backend = self.__dict__.get("_execution_backend")
        if backend is not None:
            module._bind_backend(backend)

    def __len__(self) -> int:
        return len(self._modules)

    def __iter__(self):
        return iter(self._modules.values())

    def __repr__(self) -> str:
        body = ", ".join(f"({k}): {v!r}" for k, v in self._modules.items())
        return f"ModuleList([{body}])"


class Layer(Module):
    """Backwards-compatible alias / base class for network layers.

    Legacy code that used ``self.params = {"W": ...}`` and
    ``self.grads["W"] = ...`` continues to work: the ``params`` and ``grads``
    views read and write the underlying :class:`Parameter` objects.
    """

    def __init__(self):
        super().__init__()

    @property
    def params(self):
        return _ParamView(self, grads=False)

    @params.setter
    def params(self, value):
        if not isinstance(value, dict):
            raise TypeError("params must be assigned a dict of name -> array")
        view = _ParamView(self, grads=False)
        for k, v in value.items():
            view[k] = v

    @property
    def grads(self):
        return _ParamView(self, grads=True)

    @grads.setter
    def grads(self, value):
        if not isinstance(value, dict):
            raise TypeError("grads must be assigned a dict of name -> array")
        view = _ParamView(self, grads=True)
        for k, v in value.items():
            view[k] = v


class _ParamView(MutableMapping):
    """Live dict-like view over a layer's parameter data or gradients."""

    def __init__(self, module: Module, grads: bool):
        self._module = module
        self._grads = grads

    def __getitem__(self, key):
        p = self._module._parameters[key]
        return p.grad if self._grads else p.data

    def __setitem__(self, key, value):
        params = self._module._parameters
        arr = np.asarray(value)
        if key not in params:
            params[key] = Parameter(arr, name=key, decay=(key in ("W", "weight")))
        p = params[key]
        if self._grads:
            if arr.shape != p.shape:
                raise ValueError(f"gradient for '{key}' must have shape {p.shape}, got {arr.shape}")
            p.grad = arr.astype(p.grad.dtype, copy=False)
        else:
            if arr.shape != p.shape:
                raise ValueError(f"parameter '{key}' must have shape {p.shape}, got {arr.shape}")
            p.data = arr.astype(p.data.dtype, copy=False)
            p.grad = np.zeros_like(p.data)

    def __delitem__(self, key):
        del self._module._parameters[key]

    def __iter__(self):
        return iter(self._module._parameters)

    def __len__(self):
        return len(self._module._parameters)

    def __repr__(self):
        kind = "grads" if self._grads else "params"
        return f"{kind}({list(self._module._parameters)})"


__all__ = ["Module", "Layer", "ModuleList"]

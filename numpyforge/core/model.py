"""Model base class, compile/configuration and the Sequential/NeuralNetwork models."""

from __future__ import annotations

import numpy as np

from ..utils.validation import check_nonnegative_finite, check_positive_int
from .layer import Module, ModuleList


class Model(Module):
    """Base class for trainable models.

    A model owns its parameters (through submodules), a loss function and an
    optimizer (configured with :meth:`compile`), and implements ``forward`` and
    ``backward``.
    """

    def __init__(self, loss=None, optimizer=None, name: str | None = None):
        super().__init__()
        if name is not None:
            self.name = str(name)
        self.loss_fn = None
        self.optimizer = None
        self.metrics = None
        self.l1 = 0.0
        self.l2 = 0.0
        if loss is not None or optimizer is not None:
            self.compile(optimizer=optimizer, loss=loss)

    # ------------------------------------------------------------- compiling
    def compile(self, optimizer=None, loss=None, metrics=None, l1: float = 0.0, l2: float = 0.0):
        """Configure optimizer, loss, metrics and regularisation strengths.

        Parameters
        ----------
        optimizer : Optimizer or str
            Optimizer instance (e.g. ``Adam(lr=1e-3)``) or a name accepted by
            :func:`numpyforge.optimizers.get_optimizer`.
        loss : loss object or str
            Loss callable ``(pred, y) -> (loss, grad_pred)`` or a registered
            name such as ``"cross_entropy"`` / ``"mse"``.
        metrics : list, optional
            Extra metrics tracked by :class:`~numpyforge.training.Trainer`.
            Classification accuracy is tracked automatically for
            cross-entropy / binary cross-entropy losses.
        l1, l2 : float
            L1 / (0.5 * l2 * ||w||^2) regularisation strengths applied to
            parameters with ``decay=True`` during training.
        """
        from ..losses.base import resolve_loss
        from ..optimizers.base import resolve_optimizer

        # Resolve everything first so a failed compile() never leaves the model
        # half-configured (e.g. an optimizer set without a loss).
        new_loss = resolve_loss(loss) if loss is not None else self.loss_fn
        new_optimizer = resolve_optimizer(optimizer) if optimizer is not None else self.optimizer
        if new_loss is None:
            raise ValueError("compile() requires a loss function")
        if new_optimizer is None:
            raise ValueError("compile() requires an optimizer")
        l1 = check_nonnegative_finite(l1, "l1")
        l2 = check_nonnegative_finite(l2, "l2")
        self.loss_fn = new_loss
        self.optimizer = new_optimizer
        self.l1 = l1
        self.l2 = l2
        self.metrics = metrics
        return self

    def _require_compiled(self):
        if self.loss_fn is None:
            raise RuntimeError(
                f"{type(self).__name__} has no loss configured. "
                "Call model.compile(optimizer=..., loss=...) first."
            )
        if self.optimizer is None:
            raise RuntimeError(
                f"{type(self).__name__} has no optimizer configured. "
                "Call model.compile(optimizer=..., loss=...) first."
            )

    # ------------------------------------------------------------ loss / aux
    def compute_loss(self, pred, y):
        """Return ``(loss, grad_pred)`` for a batch. Overridable for custom objectives."""
        if self.loss_fn is None:
            raise RuntimeError(
                f"{type(self).__name__} has no loss configured. "
                "Call model.compile(optimizer=..., loss=...) first."
            )
        return self.loss_fn(pred, y)

    def total_auxiliary_loss(self) -> float:
        """Sum of auxiliary loss contributions from all submodules (e.g. MoE load balancing)."""
        total = 0.0
        for m in self.modules():
            total += float(m.auxiliary_loss())
        return total

    def regularization_loss(self, add_grads: bool = False) -> float:
        """L1 + L2 penalty over parameters with ``decay=True``.

        If ``add_grads`` is true the corresponding gradients are accumulated
        into each parameter.
        """
        if self.l1 == 0.0 and self.l2 == 0.0:
            return 0.0
        total = 0.0
        for p in self.parameters():
            if not p.requires_grad or not p.decay:
                continue
            if self.l1 > 0.0:
                total += self.l1 * float(np.sum(np.abs(p.data)))
                if add_grads:
                    p.grad += self.l1 * np.sign(p.data)
            if self.l2 > 0.0:
                total += 0.5 * self.l2 * float(np.sum(p.data * p.data))
                if add_grads:
                    p.grad += self.l2 * p.data
        return total

    # --------------------------------------------------------------- forward
    def forward(self, x, training=None):
        raise NotImplementedError(f"{type(self).__name__} does not implement forward()")

    def backward(self, grad):
        raise NotImplementedError(f"{type(self).__name__} does not implement backward()")

    # ---------------------------------------------------------- train / eval
    def loss_and_gradients(self, x, y, training: bool = True) -> dict:
        """Run one forward/backward pass and return losses and output.

        Gradients are zeroed first and then populated for the given batch.
        L1/L2 penalties (if configured) and auxiliary losses (MoE) are added
        to the returned ``loss``.
        """
        self._require_compiled()
        self.zero_grad()
        output = self.forward(x, training=training)
        data_loss, grad = self.compute_loss(output, y)
        self.backward(grad)
        aux = self.total_auxiliary_loss()
        reg = self.regularization_loss(add_grads=True)
        return {
            "loss": float(data_loss) + aux + reg,
            "data_loss": float(data_loss),
            "aux_loss": aux,
            "reg_loss": reg,
            "output": output,
        }

    def train_step(self, x, y) -> float:
        """Perform one optimizer step on a single batch and return the loss."""
        self._require_compiled()
        self.zero_grad()
        output = self.forward(x, training=True)
        data_loss, grad = self.compute_loss(output, y)
        self.backward(grad)
        total = float(data_loss) + self.total_auxiliary_loss() + self.regularization_loss(add_grads=True)
        self.optimizer.step(self)
        return total

    # --------------------------------------------------------------- predict
    def _restore_modes(self, modes):
        for m, mode in modes:
            object.__setattr__(m, "_training", mode)

    def predict(self, x, batch_size: int | None = None) -> np.ndarray:
        """Run inference in eval mode (dropout off, BatchNorm uses running stats)."""
        arr = np.asarray(x)
        if arr.ndim == 0:
            raise ValueError("predict input must have at least one dimension")
        if not np.issubdtype(arr.dtype, np.floating):
            float_ok = np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_
            if not float_ok:
                raise TypeError(f"predict input must be numeric, got dtype {arr.dtype}")
            arr = arr.astype(np.float64)
        if batch_size is not None:
            batch_size = check_positive_int(batch_size, "batch_size")
        modes = [(m, m.training) for m in self.modules()]
        self.eval()
        try:
            if batch_size is None or batch_size >= arr.shape[0]:
                return self.forward(arr, training=False)
            chunks = []
            for start in range(0, arr.shape[0], batch_size):
                chunks.append(self.forward(arr[start : start + batch_size], training=False))
            return np.concatenate(chunks, axis=0)
        finally:
            self._restore_modes(modes)

    def evaluate(
        self,
        x,
        y,
        batch_size: int | None = None,
        return_metrics: bool = False,
        metrics=None,
    ):
        """Evaluate the loss on ``(x, y)`` in eval mode.

        Returns the mean loss (float) by default, or a dictionary with
        ``loss`` plus the configured metrics when ``return_metrics=True``.
        """
        self._require_compiled()
        from ..training.metrics import evaluate_predictions

        return evaluate_predictions(
            self,
            x,
            y,
            batch_size=batch_size,
            metrics=self.metrics if metrics is None else metrics,
            return_dict=return_metrics,
        )

    # ------------------------------------------------------------------- fit
    def fit(
        self,
        X,
        y=None,
        epochs: int = 100,
        batch_size: int = 32,
        val=None,
        log_every: int = 10,
        *,
        validation_split: float = 0.0,
        shuffle: bool = True,
        callbacks=None,
        scheduler=None,
        early_stopping=None,
        clipnorm: float | None = None,
        clipvalue: float | None = None,
        gradient_accumulation_steps: int = 1,
        seed=None,
        verbose: int = 1,
        restore_best_weights: bool = True,
        validation_freq: int = 1,
        parallel=None,
    ):
        """Train the model with mini-batches.  Delegates to :class:`Trainer`.

        ``parallel`` may be a :class:`~numpyforge.parallel.DataParallelRunner`
        wrapping this model to compute mini-batch gradients across worker
        replicas.  Returns a :class:`~numpyforge.training.History` object,
        which behaves like a list of per-epoch training losses for backwards
        compatibility.
        """
        from ..training.trainer import Trainer

        trainer = Trainer(
            self,
            epochs=epochs,
            batch_size=batch_size,
            shuffle=shuffle,
            validation_data=val,
            validation_split=validation_split,
            callbacks=callbacks,
            scheduler=scheduler,
            early_stopping=early_stopping,
            clip_norm=clipnorm,
            clip_value=clipvalue,
            gradient_accumulation_steps=gradient_accumulation_steps,
            seed=seed,
            log_every=log_every,
            verbose=verbose,
            restore_best_weights=restore_best_weights,
            validation_freq=validation_freq,
            parallel=parallel,
        )
        return trainer.train(X, y)

    # --------------------------------------------------------------- summary
    def _summary_modules(self):
        """Return the modules listed in ``summary()``."""
        if hasattr(self, "layers") and isinstance(self.layers, ModuleList):
            return list(self.layers)
        return list(self._modules.values())

    def summary(self, input_shape=None, print_fn=print) -> str:
        """Return (and print) a text summary of layers and parameter counts."""
        lines = []
        title = f"Model: {self.name or type(self).__name__}"
        lines.append(title)
        lines.append("=" * 70)
        lines.append(f"{'Layer':<34}{'Output Shape':<18}{'Param #':>12}")
        lines.append("-" * 70)
        shapes = None
        if input_shape is not None and hasattr(self, "layers") and isinstance(self.layers, ModuleList):
            probe = np.zeros((1,) + tuple(input_shape), dtype=np.float64)
            shapes = []
            try:
                modes = [(m, m.training) for m in self.modules()]
                self.eval()
                for layer in self.layers:
                    probe = layer(probe, training=False)
                    shapes.append(tuple(probe.shape))
            finally:
                if shapes is not None:
                    self._restore_modes(modes)
        total = 0
        counted = set()
        for i, (name, module) in enumerate(zip(self._module_summary_names(), self._summary_modules())):
            # Count every parameter reachable from this row, but only once
            # across all rows, so a module/parameter shared between rows is not
            # double-counted (matching the footer's count_params()).
            direct = 0
            for _, p in module.named_parameters():
                if id(p) in counted:
                    continue
                counted.add(id(p))
                direct += p.size
            total += direct
            shape_str = str(shapes[i]) if shapes is not None and i < len(shapes) else ""
            lines.append(f"{name + ' (' + type(module).__name__ + ')':<34}{shape_str:<18}{direct:>12,}")
        lines.append("=" * 70)
        trainable = self.count_params(trainable_only=True)
        all_params = self.count_params(trainable_only=False)
        lines.append(f"Total params: {all_params:,}")
        lines.append(f"Trainable params: {trainable:,}")
        lines.append(f"Non-trainable params: {all_params - trainable:,}")
        text = "\n".join(lines)
        if print_fn is not None:
            print_fn(text)
        return text

    def _module_summary_names(self):
        if hasattr(self, "layers") and isinstance(self.layers, ModuleList):
            return list(self.layers._modules.keys())
        return list(self._modules.keys())

    # ---------------------------------------------------------- persistence
    def save(self, path, include_optimizer: bool = True):
        """Save weights, buffers, optional optimizer state and config metadata."""
        from .serialization import save_model

        return save_model(self, path, include_optimizer=include_optimizer)

    def load(self, path, strict: bool = True, load_optimizer: bool = True):
        """Load weights (and optimizer state when present) from a file."""
        from .serialization import load_model_weights

        return load_model_weights(self, path, strict=strict, load_optimizer=load_optimizer)

    def export(self, path, include_optimizer: bool = False):
        """Alias of :meth:`save` for exporting a self-contained model archive."""
        return self.save(path, include_optimizer=include_optimizer)

    # ---------------------------------------------------------------- pruning
    def prune(
        self,
        amount: float,
        dim: int | None = None,
        method: str = "magnitude",
        include_bias: bool = False,
        accumulate: bool = True,
    ) -> dict:
        """Prune trainable weights in place and return sparsity statistics.

        See :func:`numpyforge.utils.pruning.apply_pruning` for the semantics
        of ``amount``, ``dim`` (``None`` = unstructured, integer = structured
        along that axis) and ``method``.  Masks are stored on parameters and
        honoured by optimizers and by model save/load.
        """
        from ..utils.pruning import apply_pruning

        return apply_pruning(
            self,
            amount,
            dim=dim,
            method=method,
            include_bias=include_bias,
            accumulate=accumulate,
        )

    @classmethod
    def from_config(cls, config: dict):
        raise NotImplementedError(f"{cls.__name__} does not implement from_config()")

    def get_config(self) -> dict:
        raise NotImplementedError(f"{type(self).__name__} does not provide get_config()")


class Sequential(Model):
    """Linear stack of layers executed in order."""

    def __init__(self, layers=None, loss=None, optimizer=None, name: str | None = None):
        super().__init__(loss=loss, optimizer=optimizer, name=name)
        self.layers = ModuleList(list(layers) if layers is not None else [])

    def add(self, layer: Module) -> "Sequential":
        self.layers.append(layer)
        return self

    def forward(self, x, training=None):
        training = self._resolve_training(training)
        for layer in self.layers:
            x = layer(x, training=training)
        return x

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def get_config(self) -> dict:
        from .serialization import layer_to_config

        return {
            "name": self.name or None,
            "layers": [layer_to_config(layer) for layer in self.layers],
        }

    @classmethod
    def from_config(cls, config: dict):
        from .serialization import layers_from_config

        model = cls(layers_from_config(config.get("layers", [])), name=config.get("name"))
        return model


class NeuralNetwork(Sequential):
    """Backwards-compatible model defined by an explicit list of layers.

    ``NeuralNetwork(layers, loss, optimizer)`` mirrors the original
    ``legacy/neural_network.py`` API.  Loss and optimizer may be supplied here
    or later through :meth:`compile`.
    """

    def __init__(self, layers, loss=None, optimizer=None, name: str | None = None):
        if layers is None:
            raise TypeError("NeuralNetwork requires a list of layers")
        if loss is not None and optimizer is None:
            # The original ``NeuralNetwork`` defaulted to Adam when an
            # optimizer was omitted alongside a loss.
            from ..optimizers import Adam

            optimizer = Adam()
        super().__init__(list(layers), loss=loss, optimizer=optimizer, name=name)

    @classmethod
    def from_config(cls, config: dict):
        from .serialization import layers_from_config

        return cls(layers_from_config(config.get("layers", [])), name=config.get("name"))


__all__ = ["Model", "Sequential", "NeuralNetwork"]

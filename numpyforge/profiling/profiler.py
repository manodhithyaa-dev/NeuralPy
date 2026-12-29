"""Model profiler: per-layer and end-to-end timing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.layer import ModuleList
from ..utils.validation import check_positive_int
from .benchmarks import (
    TimingResult,
    benchmark_forward,
    benchmark_forward_backward,
    benchmark_inference,
    benchmark_training_step,
    restore_model_state,
    snapshot_model_state,
)
from .memory import estimate_training_memory, parameter_memory


@dataclass
class LayerProfile:
    """Timing and shape information for one layer of a sequential model."""

    name: str
    layer_type: str
    output_shape: tuple[int, ...]
    params: int
    timing: TimingResult

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "layer_type": self.layer_type,
            "output_shape": list(self.output_shape),
            "params": self.params,
            "mean_ms": self.timing.mean_ms,
            "min_ms": self.timing.min_ms,
            "max_ms": self.timing.max_ms,
            "std_ms": self.timing.std_ms,
        }


class Profiler:
    """Measure forward, backward, training-step and per-layer latency of a model.

    All benchmark helpers that execute training operations restore parameter,
    buffer and optimizer state afterwards; random number generator streams
    are not restored.
    """

    def __init__(self, model):
        if model is None:
            raise TypeError("Profiler requires a model")
        self.model = model

    # ------------------------------------------------------------------ layers
    def profile_layers(
        self,
        x,
        training: bool = False,
        repeats: int = 5,
        warmup: int = 1,
    ) -> list[LayerProfile]:
        """Time each layer of a sequential model (``model.layers`` ModuleList).

        Inputs and output shapes are captured from one probe pass.  Each layer
        is then timed on its captured input.  Buffers (e.g. BatchNorm running
        statistics) are restored after profiling.  Per-layer timings exclude
        the Python loop overhead between layers, so they need not sum exactly
        to the end-to-end forward time.
        """
        layers = getattr(self.model, "layers", None)
        if not isinstance(layers, ModuleList):
            raise ValueError(
                f"{type(self.model).__name__} is not a sequential 'layers' model; "
                "per-layer profiling requires model.layers to be a ModuleList. "
                "Use profile_forward/profile_inference/profile_training_step instead."
            )
        repeats = check_positive_int(repeats, "repeats")
        if isinstance(warmup, (bool, np.bool_)) or not isinstance(warmup, (int, np.integer)) or warmup < 0:
            raise ValueError(f"warmup must be a non-negative integer, got {warmup!r}")
        arr = np.asarray(x)
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)

        buffer_snapshot = [(buf, buf.copy()) for _, buf in self.model.named_buffers()]
        try:
            inputs = []
            outputs = []
            h = arr
            for layer in layers:
                inputs.append(h)
                h = layer(h, training=training)
                outputs.append(h)
            profiles = []
            names = list(layers._modules.keys())
            for i, layer in enumerate(layers):
                inp = inputs[i]
                timing = _time_layer(layer, inp, training, repeats, warmup, names[i])
                direct = sum(p.size for _, p in layer.named_parameters())
                profiles.append(
                    LayerProfile(
                        name=names[i],
                        layer_type=type(layer).__name__,
                        output_shape=tuple(outputs[i].shape),
                        params=int(direct),
                        timing=timing,
                    )
                )
            return profiles
        finally:
            for buf, value in buffer_snapshot:
                buf[...] = value

    # ------------------------------------------------------------- end-to-end
    def profile_forward(
        self, x, training: bool = False, repeats: int = 10, warmup: int = 1
    ) -> TimingResult:
        return benchmark_forward(self.model, x, training=training, repeats=repeats, warmup=warmup)

    def profile_inference(
        self, x, batch_size: int | None = None, repeats: int = 10, warmup: int = 1
    ) -> TimingResult:
        return benchmark_inference(self.model, x, batch_size=batch_size, repeats=repeats, warmup=warmup)

    def profile_backward(
        self, x, y=None, repeats: int = 5, warmup: int = 1
    ) -> TimingResult:
        """Time forward + loss + backward (weights/grads restored, grads left populated)."""
        return benchmark_forward_backward(self.model, x, y, repeats=repeats, warmup=warmup)

    def profile_training_step(
        self, x, y=None, repeats: int = 5, warmup: int = 1
    ) -> TimingResult:
        """Time full training steps (state restored afterwards)."""
        return benchmark_training_step(self.model, x, y, repeats=repeats, warmup=warmup)

    # ------------------------------------------------------------------ report
    def report(
        self,
        x,
        y=None,
        repeats: int = 5,
        warmup: int = 1,
        batch_size: int | None = None,
        include_layers: bool = False,
        include_training: bool = True,
    ) -> dict:
        """Collect memory, latency and throughput measurements into one dict."""
        out = {
            "model": type(self.model).__name__,
            "params": int(self.model.count_params(trainable_only=False)),
            "trainable_params": int(self.model.count_params(trainable_only=True)),
            "parameter_memory": parameter_memory(self.model),
            "estimated_training_memory": estimate_training_memory(self.model),
            "forward": self.profile_forward(x, training=False, repeats=repeats, warmup=warmup).to_dict(),
            "inference": self.profile_inference(
                x, batch_size=batch_size, repeats=repeats, warmup=warmup
            ).to_dict(),
        }
        if include_training and y is not None and self.model.loss_fn is not None and self.model.optimizer is not None:
            snapshot = snapshot_model_state(self.model)
            try:
                out["forward_backward"] = self.profile_backward(
                    x, y, repeats=repeats, warmup=warmup
                ).to_dict()
            finally:
                restore_model_state(self.model, snapshot)
            out["training_step"] = self.profile_training_step(
                x, y, repeats=repeats, warmup=warmup
            ).to_dict()
        if include_layers:
            try:
                out["layers"] = [
                    lp.to_dict() for lp in self.profile_layers(x, repeats=repeats, warmup=warmup)
                ]
            except ValueError as exc:
                out["layers"] = {"error": str(exc)}
        return out


def _time_layer(layer, inp, training, repeats, warmup, name):
    from .benchmarks import time_function

    return time_function(
        lambda: layer(inp, training=training),
        repeats=repeats,
        warmup=warmup,
        name=f"layer:{name}",
        samples=int(inp.shape[0]) if inp.ndim > 0 else None,
    )


def format_layer_profiles(profiles) -> str:
    """Render :class:`LayerProfile` objects as a text table."""
    header = f"{'Layer':<18}{'Type':<20}{'Output Shape':<20}{'Params':>10}{'Mean ms':>11}"
    lines = [header, "-" * len(header)]
    for lp in profiles:
        lines.append(
            f"{lp.name:<18}{lp.layer_type:<20}{str(lp.output_shape):<20}"
            f"{lp.params:>10,}{lp.timing.mean_ms:>11.3f}"
        )
    return "\n".join(lines)


__all__ = ["LayerProfile", "Profiler", "format_layer_profiles", "TimingResult"]

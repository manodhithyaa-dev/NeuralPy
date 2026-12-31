"""Stochastic gradient descent with optional momentum and Nesterov acceleration."""

from __future__ import annotations

import numpy as np

from .base import Optimizer, _validate_nonnegative_finite


class SGD(Optimizer):
    """SGD with (Nesterov) momentum and coupled L2 weight decay."""

    def __init__(
        self,
        lr: float = 0.1,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        dampening: float = 0.0,
        nesterov: bool = False,
    ):
        super().__init__(lr=lr, weight_decay=weight_decay)
        momentum = _validate_nonnegative_finite(momentum, "momentum")
        dampening = _validate_nonnegative_finite(dampening, "dampening")
        if dampening > 1.0:
            raise ValueError(f"dampening must be in [0, 1], got {dampening}")
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum requires momentum > 0 and dampening == 0")
        self.momentum = momentum
        self.dampening = dampening
        self.nesterov = bool(nesterov)

    def _update(self, name, param, grad, state):
        data = param.data
        chunk = max(1024, (1 << 20) // max(1, getattr(grad, "dtype", np.float64).itemsize))
        buf = state.get("momentum_buffer") if self.momentum != 0.0 else None
        use_chunked = (
            getattr(grad, "dtype", None) is not None
            and np.issubdtype(grad.dtype, np.floating)
            and isinstance(data, np.ndarray)
            and isinstance(grad, np.ndarray)
            and data.shape == grad.shape
            and data.flags.c_contiguous
            and grad.flags.c_contiguous
            and (buf is None or (isinstance(buf, np.ndarray) and buf.shape == data.shape and buf.flags.c_contiguous))
            and data.size >= chunk
        )
        if use_chunked:
            size = data.size
            pf = data.reshape(-1)
            gf = grad.reshape(-1)
            lr = self.lr
            if self.momentum != 0.0:
                if buf is None:
                    buf = np.empty_like(grad)
                    bf = buf.reshape(-1)
                    tmp = np.empty(min(chunk, size), dtype=grad.dtype)
                    momentum = self.momentum
                    nesterov = self.nesterov
                    for start in range(0, size, chunk):
                        stop = min(start + chunk, size)
                        tc = tmp[: stop - start]
                        gs = gf[start:stop]
                        bs = bf[start:stop]
                        ps = pf[start:stop]
                        # First momentum step stores a copy of the gradient.
                        np.copyto(bs, gs)
                        if nesterov:
                            np.multiply(bs, momentum, out=tc)
                            tc += gs
                            if lr == 1.0:
                                ps -= tc
                            else:
                                tc *= lr
                                ps -= tc
                        elif lr == 1.0:
                            ps -= bs
                        else:
                            np.multiply(bs, lr, out=tc)
                            ps -= tc
                else:
                    bf = buf.reshape(-1)
                    tmp = np.empty(min(chunk, size), dtype=grad.dtype)
                    momentum = self.momentum
                    nesterov = self.nesterov
                    dampening = self.dampening
                    one_minus_dampening = 1.0 - dampening
                    for start in range(0, size, chunk):
                        stop = min(start + chunk, size)
                        tc = tmp[: stop - start]
                        gs = gf[start:stop]
                        bs = bf[start:stop]
                        ps = pf[start:stop]
                        bs *= momentum
                        if dampening == 0.0:
                            bs += gs
                        else:
                            np.multiply(gs, one_minus_dampening, out=tc)
                            bs += tc
                        if nesterov:
                            np.multiply(bs, momentum, out=tc)
                            tc += gs
                            if lr == 1.0:
                                ps -= tc
                            else:
                                tc *= lr
                                ps -= tc
                        elif lr == 1.0:
                            ps -= bs
                        else:
                            np.multiply(bs, lr, out=tc)
                            ps -= tc
                if state.get("momentum_buffer") is None:
                    state["momentum_buffer"] = buf
                return
            else:
                tmp = np.empty(min(chunk, size), dtype=grad.dtype)
                for start in range(0, size, chunk):
                    stop = min(start + chunk, size)
                    tc = tmp[: stop - start]
                    gs = gf[start:stop]
                    ps = pf[start:stop]
                    if lr == 1.0:
                        ps -= gs
                    else:
                        np.multiply(gs, lr, out=tc)
                        ps -= tc
                return

        if self.momentum != 0.0:
            buf = state.get("momentum_buffer")
            if buf is None:
                buf = grad.copy()
            else:
                buf *= self.momentum
                if self.dampening == 0.0:
                    buf += grad
                else:
                    buf += (1.0 - self.dampening) * grad
            state["momentum_buffer"] = buf
            if self.nesterov:
                update = buf * self.momentum
                update += grad
            else:
                update = buf
        else:
            update = grad
        if self.lr == 1.0:
            param.data -= update
        else:
            param.data -= self.lr * update

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"momentum": self.momentum, "dampening": self.dampening, "nesterov": self.nesterov})
        return cfg

    @property
    def state_slots(self) -> int:
        return 1 if self.momentum != 0.0 else 0


__all__ = ["SGD"]

"""RMSProp optimizer."""

from __future__ import annotations

import numpy as np

from .base import Optimizer, _validate_nonnegative_finite, _validate_positive_finite


class RMSProp(Optimizer):
    """RMSProp with optional momentum and centered variance estimate."""

    def __init__(
        self,
        lr: float = 0.01,
        alpha: float = 0.99,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum: float = 0.0,
        centered: bool = False,
    ):
        super().__init__(lr=lr, weight_decay=weight_decay)
        alpha = _validate_nonnegative_finite(alpha, "alpha")
        if alpha >= 1.0:
            raise ValueError(f"alpha must be in [0, 1), got {alpha}")
        eps = _validate_positive_finite(eps, "eps")
        momentum = _validate_nonnegative_finite(momentum, "momentum")
        self.alpha = alpha
        self.eps = eps
        self.momentum = momentum
        self.centered = bool(centered)

    def _update(self, name, param, grad, state):
        alpha = self.alpha
        sq = state.get("square_avg")
        if sq is None:
            sq = np.zeros_like(param.data)
        state["square_avg"] = sq
        grad_avg = None
        if self.centered:
            grad_avg = state.get("grad_avg")
            if grad_avg is None:
                grad_avg = np.zeros_like(param.data)
            state["grad_avg"] = grad_avg
        buf = None
        if self.momentum > 0.0:
            buf = state.get("momentum_buffer")
            if buf is None:
                buf = np.zeros_like(param.data)
            state["momentum_buffer"] = buf

        data = param.data
        chunk = max(1024, (1 << 20) // max(1, getattr(grad, "dtype", np.float64).itemsize))
        arrays = [data, grad, sq]
        if grad_avg is not None:
            arrays.append(grad_avg)
        if buf is not None:
            arrays.append(buf)
        use_chunked = (
            getattr(grad, "dtype", None) is not None
            and np.issubdtype(grad.dtype, np.floating)
            and all(isinstance(a, np.ndarray) for a in arrays)
            and all(a.shape == data.shape for a in arrays)
            and all(a.flags.c_contiguous for a in arrays)
            and data.size >= chunk
        )
        if use_chunked:
            size = data.size
            tmp = np.empty(min(chunk, size), dtype=grad.dtype)
            pf = data.reshape(-1)
            gf = grad.reshape(-1)
            sqf = sq.reshape(-1)
            gaf = None if grad_avg is None else grad_avg.reshape(-1)
            bf = None if buf is None else buf.reshape(-1)
            one_minus_alpha = 1.0 - alpha
            momentum = self.momentum
            eps = self.eps
            lr = self.lr
            for start in range(0, size, chunk):
                stop = min(start + chunk, size)
                tc = tmp[: stop - start]
                gs = gf[start:stop]
                sqs = sqf[start:stop]
                ps = pf[start:stop]
                np.multiply(gs, one_minus_alpha, out=tc)
                tc *= gs
                sqs *= alpha
                sqs += tc
                if gaf is not None:
                    gas = gaf[start:stop]
                    gas *= alpha
                    np.multiply(gs, one_minus_alpha, out=tc)
                    gas += tc
                    np.multiply(gas, gas, out=tc)
                    np.subtract(sqs, tc, out=tc)
                    np.maximum(tc, 0.0, out=tc)
                    np.sqrt(tc, out=tc)
                    tc += eps
                else:
                    np.sqrt(sqs, out=tc)
                    tc += eps
                if bf is not None:
                    bs = bf[start:stop]
                    bs *= momentum
                    np.divide(gs, tc, out=tc)
                    bs += tc
                    np.multiply(bs, lr, out=tc)
                else:
                    np.divide(gs, tc, out=tc)
                    tc *= lr
                ps -= tc
            return

        tmp = np.multiply(grad, 1.0 - alpha)
        tmp *= grad
        sq *= alpha
        sq += tmp
        if self.centered:
            grad_avg *= alpha
            np.multiply(grad, 1.0 - alpha, out=tmp)
            grad_avg += tmp
            np.multiply(grad_avg, grad_avg, out=tmp)
            np.subtract(sq, tmp, out=tmp)
            np.maximum(tmp, 0.0, out=tmp)
            np.sqrt(tmp, out=tmp)
            tmp += self.eps
        else:
            np.sqrt(sq, out=tmp)
            tmp += self.eps
        if self.momentum > 0.0:
            buf *= self.momentum
            np.divide(grad, tmp, out=tmp)
            buf += tmp
            np.multiply(buf, self.lr, out=tmp)
        else:
            np.divide(grad, tmp, out=tmp)
            tmp *= self.lr
        param.data -= tmp

    def get_config(self):
        cfg = super().get_config()
        cfg.update(
            {"alpha": self.alpha, "eps": self.eps, "momentum": self.momentum, "centered": self.centered}
        )
        return cfg

    @property
    def state_slots(self) -> int:
        # square_avg (+ grad_avg when centered) (+ momentum_buffer when momentum > 0).
        return 1 + (1 if self.centered else 0) + (1 if self.momentum > 0.0 else 0)


__all__ = ["RMSProp"]

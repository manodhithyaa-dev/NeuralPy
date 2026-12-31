"""Adam optimizer (Kingma & Ba, 2015) with optional AMSGrad."""

from __future__ import annotations

import numpy as np

from .base import Optimizer, _validate_positive_finite


class Adam(Optimizer):
    """Adam with coupled L2 weight decay.

    Use :class:`AdamW` for decoupled weight decay.
    """

    def __init__(
        self,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
    ):
        super().__init__(lr=lr, weight_decay=weight_decay)
        if isinstance(betas, (str, bytes, bool, np.bool_)):
            raise ValueError(f"betas must be a pair of floats, got {betas!r}")
        try:
            if len(betas) != 2:
                raise ValueError(f"betas must be a pair of floats, got {betas!r}")
            raw_beta1, raw_beta2 = betas[0], betas[1]
        except (TypeError, KeyError, IndexError) as exc:
            raise ValueError(f"betas must be a pair of floats, got {betas!r}") from exc
        parsed = []
        for raw_beta in (raw_beta1, raw_beta2):
            if isinstance(raw_beta, (bool, np.bool_)):
                raise TypeError(f"betas must contain real numbers, got {betas!r}")
            try:
                parsed.append(float(raw_beta))
            except (TypeError, ValueError) as exc:
                raise TypeError(f"betas must contain real numbers, got {betas!r}") from exc
        beta1, beta2 = parsed
        if not (np.isfinite(beta1) and np.isfinite(beta2) and 0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError(f"betas must be in [0, 1), got {betas!r}")
        eps = _validate_positive_finite(eps, "eps")
        self.betas = (beta1, beta2)
        self.eps = eps
        self.amsgrad = bool(amsgrad)

    def _update(self, name, param, grad, state):
        self._adam_update(name, param, grad, state, decay_factor=1.0)

    def _adam_update(self, name, param, grad, state, decay_factor: float = 1.0):
        beta1, beta2 = self.betas
        step = int(state.get("step", 0)) + 1
        state["step"] = step
        m = state.get("exp_avg")
        v = state.get("exp_avg_sq")
        if m is None:
            m = np.zeros_like(param.data)
            v = np.zeros_like(param.data)
        state["exp_avg"] = m
        state["exp_avg_sq"] = v
        bias1 = 1.0 - beta1 ** step
        bias2 = 1.0 - beta2 ** step
        sqrt_bias2 = np.sqrt(bias2)
        offset = self.eps * sqrt_bias2
        scale = self.lr * sqrt_bias2 / bias1

        vmax = None
        update_max = False
        if self.amsgrad:
            vmax = state.get("max_exp_avg_sq")
            update_max = vmax is not None

        data = param.data
        # Cache-blocked elementwise updates: processing ~1 MiB slices keeps
        # all five working arrays hot in L2/L3, avoids a full-size temporary
        # allocation and is bit-for-bit identical to the full-array pass
        # sequence because every operation is elementwise.
        chunk = max(1024, (1 << 20) // max(1, getattr(grad, "dtype", np.float64).itemsize))
        use_chunked = (
            getattr(grad, "dtype", None) is not None
            and np.issubdtype(grad.dtype, np.floating)
            and isinstance(data, np.ndarray)
            and isinstance(grad, np.ndarray)
            and isinstance(m, np.ndarray)
            and isinstance(v, np.ndarray)
            and (vmax is None or isinstance(vmax, np.ndarray))
            and data.shape == grad.shape == m.shape == v.shape
            and (vmax is None or vmax.shape == data.shape)
            and data.flags.c_contiguous
            and grad.flags.c_contiguous
            and m.flags.c_contiguous
            and v.flags.c_contiguous
            and (vmax is None or vmax.flags.c_contiguous)
            and data.size >= chunk
        )
        if use_chunked:
            if self.amsgrad and vmax is None:
                vmax = np.empty_like(v)
                state["max_exp_avg_sq"] = vmax
            size = data.size
            tmp = np.empty(min(chunk, size), dtype=grad.dtype)
            pf = data.reshape(-1)
            mf = m.reshape(-1)
            vf = v.reshape(-1)
            gf = grad.reshape(-1)
            vmaxf = None if vmax is None else vmax.reshape(-1)
            one_minus_beta1 = 1.0 - beta1
            one_minus_beta2 = 1.0 - beta2
            use_decay = decay_factor != 1.0
            for start in range(0, size, chunk):
                stop = min(start + chunk, size)
                tc = tmp[: stop - start]
                gs = gf[start:stop]
                ms = mf[start:stop]
                vs = vf[start:stop]
                ps = pf[start:stop]
                np.multiply(gs, one_minus_beta1, out=tc)
                ms *= beta1
                ms += tc
                np.multiply(gs, one_minus_beta2, out=tc)
                tc *= gs
                vs *= beta2
                vs += tc
                if vmaxf is not None:
                    vmaxs = vmaxf[start:stop]
                    if update_max:
                        np.maximum(vmaxs, vs, out=vmaxs)
                    else:
                        np.copyto(vmaxs, vs)
                    np.sqrt(vmaxs, out=tc)
                else:
                    np.sqrt(vs, out=tc)
                tc += offset
                np.divide(ms, tc, out=tc)
                tc *= scale
                if use_decay:
                    ps *= decay_factor
                ps -= tc
            return

        # General fallback (small arrays, non-contiguous views or unusual
        # dtypes): same math with one full-size scratch buffer.
        tmp = np.multiply(grad, 1.0 - beta1)
        m *= beta1
        m += tmp
        np.multiply(grad, 1.0 - beta2, out=tmp)
        tmp *= grad
        v *= beta2
        v += tmp
        if self.amsgrad:
            if vmax is None:
                vmax = v.copy()
                state["max_exp_avg_sq"] = vmax
            else:
                np.maximum(vmax, v, out=vmax)
            np.sqrt(vmax, out=tmp)
        else:
            np.sqrt(v, out=tmp)
        # (m / bias1) / (sqrt(v) / sqrt(bias2) + eps)
        #   == m * (lr * sqrt(bias2) / bias1) / (sqrt(v) + eps * sqrt(bias2))
        tmp += offset
        np.divide(m, tmp, out=tmp)
        tmp *= scale
        if decay_factor != 1.0:
            param.data *= decay_factor
        param.data -= tmp

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"betas": list(self.betas), "eps": self.eps, "amsgrad": self.amsgrad})
        return cfg

    @property
    def state_slots(self) -> int:
        # exp_avg + exp_avg_sq (+ max_exp_avg_sq when amsgrad).
        return 3 if self.amsgrad else 2


__all__ = ["Adam"]

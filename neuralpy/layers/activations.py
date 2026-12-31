"""Element-wise activation layers and an activation factory."""

from __future__ import annotations

import numpy as np

from ..backends.base import UnsupportedOperationError
from ..core.layer import Layer
from ..core.operations import sigmoid, softmax
from ..utils.validation import check_finite_number, check_int


def _as_float(x, name="activation input"):
    arr = np.asarray(x)
    if arr.dtype == object:
        raise TypeError(f"{name} must be numeric")
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)
    return arr


class ReLU(Layer):
    def forward(self, x, training=None):
        arr = _as_float(x)
        backend = self.execution_backend
        if backend.prefers_native_ops:
            try:
                out, mask = backend.relu_forward(arr)
                self.mask = mask
                return out
            except UnsupportedOperationError:
                pass
        self.mask = arr > 0
        return arr * self.mask

    def backward(self, grad):
        backend = self.execution_backend
        if backend.prefers_native_ops:
            try:
                return backend.relu_backward(grad, self.mask)
            except UnsupportedOperationError:
                pass
        return grad * self.mask

    def get_config(self):
        return {}


class LeakyReLU(Layer):
    def __init__(self, alpha: float = 0.01):
        super().__init__()
        self.alpha = check_finite_number(alpha, "alpha")

    def forward(self, x, training=None):
        arr = _as_float(x)
        backend = self.execution_backend
        if backend.prefers_native_ops:
            try:
                out, slope = backend.leaky_relu_forward(arr, self.alpha)
                self.slope = slope
                return out
            except UnsupportedOperationError:
                pass
        self.slope = np.where(arr > 0, 1.0, self.alpha)
        return arr * self.slope

    def backward(self, grad):
        backend = self.execution_backend
        if backend.prefers_native_ops:
            try:
                return backend.leaky_relu_backward(grad, self.slope)
            except UnsupportedOperationError:
                pass
        return grad * self.slope

    def get_config(self):
        return {"alpha": self.alpha}


class Sigmoid(Layer):
    def forward(self, x, training=None):
        arr = _as_float(x)
        backend = self.execution_backend
        if backend.prefers_native_ops:
            try:
                self.out = backend.sigmoid_forward(arr)
                return self.out
            except UnsupportedOperationError:
                pass
        self.out = sigmoid(arr)
        return self.out

    def backward(self, grad):
        backend = self.execution_backend
        if backend.prefers_native_ops:
            try:
                return backend.sigmoid_backward(grad, self.out)
            except UnsupportedOperationError:
                pass
        return grad * self.out * (1.0 - self.out)

    def get_config(self):
        return {}


class Tanh(Layer):
    def forward(self, x, training=None):
        arr = _as_float(x)
        backend = self.execution_backend
        if backend.prefers_native_ops:
            try:
                self.out = backend.tanh_forward(arr)
                return self.out
            except UnsupportedOperationError:
                pass
        self.out = np.tanh(arr)
        return self.out

    def backward(self, grad):
        out = self.out
        backend = self.execution_backend
        if backend.prefers_native_ops:
            try:
                return backend.tanh_backward(grad, out)
            except UnsupportedOperationError:
                pass
        # ``grad * (1 - out**2)`` allocates two large temporaries.  Chunking
        # the same elementwise operation keeps the scratch buffer in cache and
        # avoids those full-size intermediates while preserving every value.
        if (
            isinstance(grad, np.ndarray)
            and grad.shape == out.shape
            and grad.flags.c_contiguous
            and out.flags.c_contiguous
            and out.size > 65536
        ):
            res = np.empty(grad.shape, dtype=np.result_type(grad, out))
            gf = grad.reshape(-1)
            of = out.reshape(-1)
            rf = res.reshape(-1)
            size = gf.size
            chunk = 65536
            tmp = np.empty(chunk, dtype=out.dtype)
            for start in range(0, size, chunk):
                stop = min(start + chunk, size)
                tc = tmp[: stop - start]
                oslice = of[start:stop]
                np.multiply(oslice, oslice, out=tc)
                np.subtract(1.0, tc, out=tc)
                np.multiply(gf[start:stop], tc, out=rf[start:stop])
            return res
        return grad * (1.0 - self.out ** 2)

    def get_config(self):
        return {}


class Softmax(Layer):
    """Softmax over the last axis.

    Note: :class:`~neuralpy.losses.CrossEntropy` expects *logits*, so do not
    place a Softmax layer before it.
    """

    def __init__(self, axis: int = -1):
        super().__init__()
        self.axis = check_int(axis, "axis")

    def forward(self, x, training=None):
        arr = _as_float(x)
        backend = self.execution_backend
        if backend.prefers_native_ops:
            try:
                self.out = backend.softmax_forward(arr, axis=self.axis)
                return self.out
            except UnsupportedOperationError:
                pass
        self.out = softmax(arr, axis=self.axis)
        return self.out

    def backward(self, grad):
        backend = self.execution_backend
        if backend.prefers_native_ops:
            try:
                return backend.softmax_backward(grad, self.out, axis=self.axis)
            except UnsupportedOperationError:
                pass
        return self.out * (grad - np.sum(grad * self.out, axis=self.axis, keepdims=True))

    def get_config(self):
        return {"axis": self.axis}


class GELU(Layer):
    """Gaussian Error Linear Unit (tanh approximation)."""

    _C = np.sqrt(2.0 / np.pi)
    _A = 0.044715

    def forward(self, x, training=None):
        arr = _as_float(x)
        self.x = arr
        backend = self.execution_backend
        if backend.prefers_native_ops:
            try:
                out, tanh_u = backend.gelu_forward(arr)
                self.tanh_u = tanh_u
                return out
            except UnsupportedOperationError:
                pass
        chunk = max(4096, (1 << 19) // max(8, arr.dtype.itemsize))
        if arr.flags.c_contiguous and arr.size > chunk * 2:
            # Probe the exact promotion rules of the installed NumPy release
            # (pre-2.0 value-based scalar casting differs from NEP 50), so the
            # chunked path returns the same dtypes/values as the direct path.
            probe = arr.reshape(-1)[:1]
            probe_raw = probe + self._A * probe ** 3
            probe_u = self._C * probe_raw
            probe_t = np.tanh(probe_u)
            probe_half = 0.5 * probe
            probe_sum = 1.0 + probe_t
            probe_out = probe_half * probe_sum
            out_dtype = probe_out.dtype
            out = np.empty(arr.shape, dtype=out_dtype)
            tanh_out = np.empty(arr.shape, dtype=probe_t.dtype)
            af = arr.reshape(-1)
            of = out.reshape(-1)
            tf = tanh_out.reshape(-1)
            size = arr.size
            raw = np.empty(min(chunk, size), dtype=probe_raw.dtype)
            u = np.empty(min(chunk, size), dtype=probe_u.dtype)
            half = np.empty(min(chunk, size), dtype=probe_half.dtype)
            total = np.empty(min(chunk, size), dtype=probe_sum.dtype)
            for start in range(0, size, chunk):
                stop = min(start + chunk, size)
                n = stop - start
                rc = raw[:n]
                uc = u[:n]
                hc = half[:n]
                sc = total[:n]
                ac = af[start:stop]
                tslice = tf[start:stop]
                np.power(ac, 3, out=rc)
                np.multiply(rc, self._A, out=rc)
                np.add(rc, ac, out=rc)
                np.multiply(rc, self._C, out=uc)
                np.tanh(uc, out=tslice)
                np.multiply(ac, 0.5, out=hc)
                np.add(tslice, 1.0, out=sc)
                np.multiply(hc, sc, out=of[start:stop])
            self.tanh_u = tanh_out
            return out
        u = self._C * (arr + self._A * arr ** 3)
        self.tanh_u = np.tanh(u)
        return 0.5 * arr * (1.0 + self.tanh_u)

    def backward(self, grad):
        x = self.x
        t = self.tanh_u
        backend = self.execution_backend
        if backend.prefers_native_ops:
            try:
                return backend.gelu_backward(grad, x, t)
            except UnsupportedOperationError:
                pass
        if (
            isinstance(grad, np.ndarray)
            and grad.shape == x.shape
            and grad.flags.c_contiguous
            and x.flags.c_contiguous
            and t.flags.c_contiguous
            and x.size > 131072
        ):
            out_dtype = np.result_type(grad, t)
            res = np.empty(grad.shape, dtype=out_dtype)
            xf = x.reshape(-1)
            tf = t.reshape(-1)
            gf = grad.reshape(-1)
            rf = res.reshape(-1)
            size = xf.size
            chunk = 32768
            xbuf = np.empty(min(chunk, size), dtype=x.dtype)
            dbuf = np.empty(min(chunk, size), dtype=t.dtype)
            rbuf = np.empty(min(chunk, size), dtype=t.dtype)
            coef = 3.0 * self._A
            for start in range(0, size, chunk):
                stop = min(start + chunk, size)
                n = stop - start
                xc = xf[start:stop]
                tc = tf[start:stop]
                gc = gf[start:stop]
                xb = xbuf[:n]
                db = dbuf[:n]
                rb = rbuf[:n]
                # du_dx = C * (1 + 3*A*x**2), matching the original dtype
                # promotion (intermediate in x.dtype, product in float64).
                np.multiply(xc, xc, out=xb)
                xb *= coef
                xb += 1.0
                np.multiply(xb, self._C, out=db)
                # one_minus = 1 - t**2
                np.multiply(tc, tc, out=rb)
                np.subtract(1.0, rb, out=rb)
                # right = (0.5 * x) * one_minus * du_dx
                np.multiply(xc, 0.5, out=xb)
                np.multiply(xb, rb, out=rb)
                rb *= db
                # left = 0.5 * (1 + t), dy_dx = left + right
                np.add(tc, 1.0, out=db)
                db *= 0.5
                db += rb
                np.multiply(gc, db, out=rf[start:stop])
            return res
        du_dx = self._C * (1.0 + 3.0 * self._A * x ** 2)
        dy_dx = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t ** 2) * du_dx
        return grad * dy_dx

    def get_config(self):
        return {}


class Identity(Layer):
    """No-op activation (useful as a linear output activation)."""

    def forward(self, x, training=None):
        return _as_float(x)

    def backward(self, grad):
        return grad

    def get_config(self):
        return {}


_ACTIVATIONS = {
    "relu": ReLU,
    "leaky_relu": lambda: LeakyReLU(0.01),
    "sigmoid": Sigmoid,
    "tanh": Tanh,
    "softmax": Softmax,
    "gelu": GELU,
    "linear": Identity,
    "identity": Identity,
    "none": lambda: None,
}


def get_activation(spec):
    """Resolve an activation specification to a layer instance.

    ``spec`` may be ``None``/``"linear"``/``"none"`` (identity), a string
    (``"relu"``, ``"leaky_relu"``, ``"sigmoid"``, ``"tanh"``, ``"softmax"``,
    ``"gelu"``) or an already constructed :class:`Layer` instance.
    """
    if spec is None:
        return None
    if isinstance(spec, Layer):
        return spec
    if isinstance(spec, str):
        key = spec.strip().lower().replace("-", "_").replace(" ", "_")
        if key not in _ACTIVATIONS:
            raise ValueError(
                f"Unknown activation '{spec}'. Available: {sorted(_ACTIVATIONS)}"
            )
        return _ACTIVATIONS[key]()
    raise TypeError(f"activation must be a string, Layer or None, got {type(spec).__name__}")


__all__ = [
    "ReLU",
    "LeakyReLU",
    "Sigmoid",
    "Tanh",
    "Softmax",
    "GELU",
    "Identity",
    "get_activation",
]

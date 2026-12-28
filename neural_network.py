"""A small, general neural network library in pure NumPy.

Data layout: X is (batch, features).
"""
import numpy as np

rng = np.random.default_rng(42)


# ---------------------------------------------------------------- Layers
class Layer:
    """Base class. Trainable layers fill self.params and self.grads."""

    def __init__(self):
        self.params, self.grads = {}, {}

    def forward(self, x, training=False):
        raise NotImplementedError

    def backward(self, grad):
        """Take dLoss/dOutput, return dLoss/dInput."""
        raise NotImplementedError


class Dense(Layer):
    def __init__(self, n_in, n_out, init="he"):
        super().__init__()
        scale = {"he": np.sqrt(2 / n_in),
                 "xavier": np.sqrt(2 / (n_in + n_out))}[init]
        self.params = {"W": rng.standard_normal((n_in, n_out)) * scale,
                       "b": np.zeros(n_out)}

    def forward(self, x, training=False):
        self.x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, grad):
        self.grads["W"] = self.x.T @ grad
        self.grads["b"] = grad.sum(axis=0)
        return grad @ self.params["W"].T


class Dropout(Layer):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x, training=False):
        self.mask = 1.0
        if training:
            self.mask = (rng.random(x.shape) >= self.p) / (1 - self.p)
        return x * self.mask

    def backward(self, grad):
        return grad * self.mask


class BatchNorm(Layer):
    def __init__(self, n, momentum=0.9, eps=1e-5):
        super().__init__()
        self.params = {"gamma": np.ones(n), "beta": np.zeros(n)}
        self.momentum, self.eps = momentum, eps
        self.running_mean, self.running_var = np.zeros(n), np.ones(n)

    def forward(self, x, training=False):
        self.training = training
        if training:
            mean, var = x.mean(axis=0), x.var(axis=0)
            m = self.momentum
            self.running_mean = m * self.running_mean + (1 - m) * mean
            self.running_var = m * self.running_var + (1 - m) * var
        else:
            mean, var = self.running_mean, self.running_var
        self.std = np.sqrt(var + self.eps)
        self.x_hat = (x - mean) / self.std
        return self.params["gamma"] * self.x_hat + self.params["beta"]

    def backward(self, grad):
        self.grads["gamma"] = (grad * self.x_hat).sum(axis=0)
        self.grads["beta"] = grad.sum(axis=0)
        g = grad * self.params["gamma"]
        if self.training:  # mean and var depend on the input
            g = g - g.mean(axis=0) - self.x_hat * (g * self.x_hat).mean(axis=0)
        return g / self.std


# ---------------------------------------------------------------- Activations
def sigmoid(x):
    return np.exp(-np.logaddexp(0, -x))  # overflow-safe


def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class ReLU(Layer):
    def forward(self, x, training=False):
        self.mask = x > 0
        return x * self.mask

    def backward(self, grad):
        return grad * self.mask


class LeakyReLU(Layer):
    def __init__(self, alpha=0.01):
        super().__init__()
        self.alpha = alpha

    def forward(self, x, training=False):
        self.d = np.where(x > 0, 1.0, self.alpha)
        return x * self.d

    def backward(self, grad):
        return grad * self.d


class Sigmoid(Layer):
    def forward(self, x, training=False):
        self.out = sigmoid(x)
        return self.out

    def backward(self, grad):
        return grad * self.out * (1 - self.out)


class Tanh(Layer):
    def forward(self, x, training=False):
        self.out = np.tanh(x)
        return self.out

    def backward(self, grad):
        return grad * (1 - self.out ** 2)


class Softmax(Layer):
    """Don't put this before CrossEntropy, which already applies softmax."""

    def forward(self, x, training=False):
        self.out = softmax(x)
        return self.out

    def backward(self, grad):
        return self.out * (grad - (grad * self.out).sum(axis=1, keepdims=True))


# ---------------------------------------------------------------- Losses
# Each returns (loss, dLoss/dPrediction).
class MSE:
    def __call__(self, pred, y):
        diff = pred - y
        return np.mean(diff ** 2), 2 * diff / diff.size


class BinaryCrossEntropy:
    """Takes raw logits; y is 0/1 with the same shape."""

    def __call__(self, z, y):
        loss = np.mean(np.logaddexp(0, z) - y * z)
        return loss, (sigmoid(z) - y) / z.size


class CrossEntropy:
    """Takes raw logits; y holds integer class labels."""

    def __call__(self, z, y):
        n = len(y)
        shifted = z - z.max(axis=1, keepdims=True)
        log_p = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        grad = np.exp(log_p)
        grad[np.arange(n), y] -= 1
        return -log_p[np.arange(n), y].mean(), grad / n


# ---------------------------------------------------------------- Optimizers
class Optimizer:
    def __init__(self, lr, weight_decay=0.0):
        self.lr, self.weight_decay = lr, weight_decay
        self.state = {}

    def step(self, layers):
        for i, layer in enumerate(layers):
            for name, p in layer.params.items():
                g = layer.grads[name]
                if name == "W":  # decoupled decay, weights only
                    p *= 1 - self.lr * self.weight_decay
                p -= self.lr * self.direction((i, name), g)  # in place

    def direction(self, key, g):
        raise NotImplementedError


class SGD(Optimizer):
    def __init__(self, lr=0.1, momentum=0.0, **kw):
        super().__init__(lr, **kw)
        self.momentum = momentum

    def direction(self, key, g):
        v = self.momentum * self.state.get(key, 0) + g
        self.state[key] = v
        return v


class RMSProp(Optimizer):
    def __init__(self, lr=0.001, beta=0.9, eps=1e-8, **kw):
        super().__init__(lr, **kw)
        self.beta, self.eps = beta, eps

    def direction(self, key, g):
        s = self.beta * self.state.get(key, 0) + (1 - self.beta) * g ** 2
        self.state[key] = s
        return g / (np.sqrt(s) + self.eps)


class Adam(Optimizer):
    """With weight_decay > 0 this is AdamW."""

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, **kw):
        super().__init__(lr, **kw)
        self.b1, self.b2, self.eps = beta1, beta2, eps

    def direction(self, key, g):
        m, v, t = self.state.get(key, (0, 0, 0))
        t += 1
        m = self.b1 * m + (1 - self.b1) * g
        v = self.b2 * v + (1 - self.b2) * g ** 2
        self.state[key] = (m, v, t)
        m_hat = m / (1 - self.b1 ** t)
        v_hat = v / (1 - self.b2 ** t)
        return m_hat / (np.sqrt(v_hat) + self.eps)


# ---------------------------------------------------------------- Model
class NeuralNetwork:
    def __init__(self, layers, loss, optimizer=None):
        self.layers, self.loss_fn = layers, loss
        self.optimizer = optimizer or Adam()

    def forward(self, x, training=False):
        for layer in self.layers:
            x = layer.forward(x, training)
        return x

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def train_step(self, x, y):
        loss, grad = self.loss_fn(self.forward(x, training=True), y)
        self.backward(grad)
        self.optimizer.step(self.layers)
        return loss

    def fit(self, X, y, epochs=100, batch_size=32, val=None, log_every=10):
        history = []
        for epoch in range(1, epochs + 1):
            order = rng.permutation(len(X))
            total = 0.0
            for start in range(0, len(X), batch_size):
                idx = order[start:start + batch_size]
                total += self.train_step(X[idx], y[idx]) * len(idx)
            history.append(total / len(X))
            if log_every and epoch % log_every == 0:
                msg = f"epoch {epoch:4d}  loss {history[-1]:.4f}"
                if val is not None:
                    msg += f"  val_loss {self.evaluate(*val):.4f}"
                print(msg)
        return history

    def predict(self, X):
        """Raw outputs (logits for the cross-entropy losses)."""
        return self.forward(X, training=False)

    def evaluate(self, X, y):
        return self.loss_fn(self.predict(X), y)[0]

    def _arrays(self):
        for i, layer in enumerate(self.layers):
            for name, p in layer.params.items():
                yield f"{i}_{name}", p
            if isinstance(layer, BatchNorm):
                yield f"{i}_mean", layer.running_mean
                yield f"{i}_var", layer.running_var

    def save(self, path):
        np.savez(path, **dict(self._arrays()))

    def load(self, path):
        data = np.load(path)
        for key, array in self._arrays():
            array[...] = data[key]


# ---------------------------------------------------------------- Demo
def make_spirals(n=300, classes=3):
    X, y = [], np.repeat(np.arange(classes), n)
    for c in range(classes):
        r = np.linspace(0.05, 1, n)
        t = np.linspace(c * 4, (c + 1) * 4, n) + rng.standard_normal(n) * 0.2
        X.append(np.c_[r * np.sin(t), r * np.cos(t)])
    return np.vstack(X), y


if __name__ == "__main__":
    X, y = make_spirals()
    order = rng.permutation(len(X))
    train, test = order[:720], order[720:]

    model = NeuralNetwork(
        [Dense(2, 64), BatchNorm(64), ReLU(),
         Dense(64, 64), ReLU(), Dropout(0.1),
         Dense(64, 3, init="xavier")],
        loss=CrossEntropy(),
        optimizer=Adam(lr=0.01, weight_decay=1e-3),
    )
    model.fit(X[train], y[train], epochs=200, batch_size=64,
              val=(X[test], y[test]), log_every=20)
    acc = (model.predict(X[test]).argmax(axis=1) == y[test]).mean()
    print(f"test accuracy: {acc:.2%}")
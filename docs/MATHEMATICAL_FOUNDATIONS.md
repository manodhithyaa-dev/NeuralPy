# Mathematical Foundations

This document collects the notation and the core equations that the rest of
the NumPyForge documentation refers to. Everything here is implemented in
plain NumPy under `numpyforge/`; there is no automatic differentiation, so
each equation below is paired with the gradient that the corresponding
`backward` method computes by hand.

See also: [Neural Networks](NEURAL_NETWORKS.md), [Layers](LAYERS.md),
[Activations](ACTIVATIONS.md), [Loss Functions](LOSS_FUNCTIONS.md),
[Optimizers](OPTIMIZERS.md), [Backpropagation](BACKPROPAGATION.md),
[Initialization](INITIALIZATION.md), [Regularization](REGULARIZATION.md).

## Notation and shapes

| Symbol | Meaning |
| --- | --- |
| $N$ | batch size (leading axis) |
| $d_{in}, d_{out}$ | input / output feature counts |
| $C$ | number of channels (last axis of an NHWC tensor) |
| $H, W$ | spatial height / width |
| $x$ | input tensor |
| $W, b$ | weight and bias parameters |
| $z$ | pre-activation (logits) |
| $a$ | activation |
| $\hat{y}, p$ | model prediction |
| $y, t$ | target |
| $L$ | scalar loss |

NumPyForge is **channels-last** for images: a convolution input is
`(N, H, W, C)`. Dense layers apply an affine map to the *last* axis and
preserve all leading axes, so an input `(batch, seq, d_in)` becomes
`(batch, seq, d_out)`.

## The affine map

A `Dense` layer computes

$$ y = xW + b, \qquad x \in \mathbb{R}^{N \times d_{in}},\; W \in \mathbb{R}^{d_{in} \times d_{out}},\; b \in \mathbb{R}^{d_{out}}. $$

For a scalar loss $L$ with upstream gradient $\partial L / \partial y$, the
parameter gradients are

$$ \frac{\partial L}{\partial W} = x^{\top} \frac{\partial L}{\partial y}, \qquad
   \frac{\partial L}{\partial b} = \sum_{n} \frac{\partial L}{\partial y_n}, \qquad
   \frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} W^{\top}. $$

These are exactly the three lines in `Dense.backward`
(`numpyforge/layers/dense.py`): `x2d.T @ g2d`, `g2d.sum(axis=0)` and
`g2d @ W.data.T`.

## The chain rule

Every layer is a function $a = f(x)$ with a local Jacobian. Given the
gradient of the loss with respect to the output, the input gradient is the
vector–Jacobian product

$$ \frac{\partial L}{\partial x} = \left(\frac{\partial a}{\partial x}\right)^{\top} \frac{\partial L}{\partial a}. $$

`Sequential.backward` walks the layer list in reverse and feeds each layer's
input gradient into the previous layer:

$$ \frac{\partial L}{\partial x_0} = J_1^{\top} J_2^{\top} \cdots J_k^{\top} \frac{\partial L}{\partial x_k}. $$

Because NumPyForge has no autograd, these Jacobian products are written out
by hand in each layer's `backward` method. See
[Backpropagation](BACKPROPAGATION.md).

## Element-wise activations

For an element-wise activation $a = f(z)$ the backward pass is a Hadamard
product `grad * f'(z)`:

| Activation | $f(z)$ | $f'(z)$ |
| --- | --- | --- |
| ReLU | $\max(0, z)$ | $\mathbb{1}[z > 0]$ |
| LeakyReLU | $\max(z, \alpha z)$ | $1$ if $z>0$ else $\alpha$ |
| Sigmoid | $\sigma(z) = \dfrac{1}{1+e^{-z}}$ | $\sigma(z)(1-\sigma(z))$ |
| Tanh | $\tanh(z)$ | $1-\tanh^2(z)$ |
| GELU (tanh approx.) | $\tfrac12 z\,(1+\tanh(u))$, $u = \sqrt{2/\pi}\,(z+0.044715 z^3)$ | see [Activations](ACTIVATIONS.md) |

The logistic sigmoid is evaluated in an overflow-safe split
(`numpyforge/core/operations.py`): for $z \ge 0$ it uses
$1/(1+e^{-z})$ and for $z < 0$ it uses $e^{z}/(1+e^{z})$.

## Softmax and log-softmax

For a vector $z$,

$$ \text{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}. $$

The implementation subtracts the row maximum before exponentiating
(`softmax(x, axis=-1)`), which is algebraically identical but avoids
overflow. Rows whose maximum is `-inf` (every entry masked) are defined as
all zeros rather than `NaN`. The log form is

$$ \log\text{softmax}(z)_i = z_i - \text{logsumexp}(z). $$

The Jacobian–vector product used by `Softmax.backward` is

$$ \frac{\partial L}{\partial z} = p \odot \left( g - \sum_j g_j p_j \right), \qquad p = \text{softmax}(z). $$

## Convolution

A 2-D convolution with square kernel $(k_h, k_w)$, stride $s$, padding $p$
and dilation $\delta$ computes

$$ y_{n,i,j,o} = \sum_{u=0}^{k_h-1}\sum_{v=0}^{k_w-1}\sum_{c} x_{n,\,is+u\delta,\,js+v\delta,\,c}\, W_{u,v,c,o} + b_o. $$

The output spatial size is

$$ H_{out} = \left\lfloor \frac{H + 2p - \delta(k_h-1) - 1}{s} \right\rfloor + 1, $$

computed by `conv_output_size` in `numpyforge/core/operations.py`. The
weight shape is `(k_h, k_w, in_channels // groups, out_channels)`. The
forward pass materializes patches with `im2col` and performs a matrix
multiply; `conv2d_backward` reverses this with `col2im` (a scatter-add).
Grouped convolution splits channels into `groups` independent blocks.

## Normalization

BatchNorm normalizes over all axes except the last for a batch of shape
`(N, C)`:

$$ \hat{x} = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad
   \mu = \frac{1}{N}\sum_n x_n, \qquad \sigma^2 = \frac{1}{N}\sum_n (x_n-\mu)^2. $$

The variance is the **biased** estimate (`ddof=0`, `x2d.var(axis=0)`).
Running statistics are exponential moving averages

$$ \text{running} \leftarrow m \cdot \text{running} + (1-m) \cdot \text{batch}, $$

with default momentum $m = 0.9$. LayerNorm normalizes over the trailing
`normalized_shape` axes independently for each leading position, using the
same formula with per-position statistics.

## Losses

**Mean squared error** over $M$ elements:

$$ L = \frac{1}{M}\sum (p-t)^2, \qquad \frac{\partial L}{\partial p} = \frac{2(p-t)}{M}. $$

**Mean absolute error:**

$$ L = \frac{1}{M}\sum |p-t|, \qquad \frac{\partial L}{\partial p} = \frac{\operatorname{sign}(p-t)}{M}. $$

**Huber** (with threshold $\delta$):

$$ \ell(d) = \begin{cases} \tfrac12 d^2 & |d| \le \delta \\ \delta(|d| - \tfrac12\delta) & |d| > \delta \end{cases}, \qquad
   \frac{\partial \ell}{\partial p} = \begin{cases} d & |d| \le \delta \\ \delta\,\operatorname{sign}(d) & |d| > \delta \end{cases}. $$

Note the gradients are divided by the number of elements $M$ because the
loss is a *mean*.

**Softmax cross-entropy** on raw logits $z$ with target distribution $t$:

$$ L = -\sum_c t_c \log p_c, \qquad p = \text{softmax}(z), \qquad \frac{\partial L}{\partial z} = p - t. $$

This is why `CrossEntropy` expects logits and must not be preceded by a
`Softmax` layer. **Binary cross-entropy** on logits $z$ and targets $t \in [0,1]$:

$$ L = \frac{1}{M}\sum \log\!\left(1 + e^{z}\right) - t z, \qquad \frac{\partial L}{\partial z} = \frac{\sigma(z) - t}{M}. $$

## Optimizer updates

SGD with momentum $m$ and learning rate $\eta$:

$$ v \leftarrow m v + (1-\text{dampening})\,g, \qquad \theta \leftarrow \theta - \eta\,v. $$

Adam keeps first and second moment estimates $m_t, v_t$ with bias
correction:

$$ \theta \leftarrow \theta - \eta\, \frac{m_t/(1-\beta_1^t)}{\sqrt{v_t/(1-\beta_2^t)} + \epsilon}. $$

AdamW decouples the weight decay: $\theta \leftarrow \theta(1 - \eta\lambda)$
before the adaptive step. See [Optimizers](OPTIMIZERS.md) for the exact
update rules and defaults.

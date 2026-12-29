# Mixture-of-Experts Guide

NumPyForge implements sparse, dense and soft Mixture-of-Experts (MoE) layers in
`numpyforge/moe/`. A linear-gated `Router` produces per-expert probabilities and
the layer combines expert outputs as
`y = sum_{e in top-k(x)} g_e(x) * Expert_e(x)`.

See also: [Layers](LAYERS.md), [Training Guide](TRAINING_GUIDE.md),
[Parallel Processing](PARALLEL_PROCESSING.md), [Backpropagation](BACKPROPAGATION.md),
[Optimizers](OPTIMIZERS.md), [Checkpoints and Serialization](CHECKPOINTS_AND_SERIALIZATION.md).

## Quick start

```python
import numpy as np
import numpyforge as nf

rng = np.random.default_rng(0)
X = rng.normal(size=(64, 8))
y = (X[:, 0] > 0).astype(int)

layer = nf.MoELayer(
    input_dim=8,
    output_dim=4,
    num_experts=4,
    hidden_dims=(32,),
    top_k=2,
    strategy="topk",
    dispatch="sparse",
    aux_loss_weight=0.01,
    seed=0,
)
out = layer(X, training=False)          # shape (64, 4)
stats = layer.routing_stats()           # expert_counts, entropy, aux_loss, ...
print(out.shape, stats["expert_counts"])
# Output: (64, 4) followed by four per-expert assignment counts summing to 64 * top_k.
```

## `MoELayer`

```python
MoELayer(input_dim, output_dim=None, num_experts=4, hidden_dims=128,
         top_k=1, strategy="topk", dispatch="sparse",
         normalize_gates=None, aux_loss_weight=0.01, activation="relu",
         dropout=0.0, init="he", expert_factory=None, expert_parallel=None,
         router_temperature=1.0, router_bias=True, seed=None)
```

- `output_dim` defaults to `input_dim`. `hidden_dims` accepts an int or a
  sequence; `None` means one hidden layer of width `max(input_dim, output_dim)`.
- `strategy="topk"` selects `top_k` experts per token (`top_k <= num_experts`
  is enforced). `strategy="soft"` evaluates every expert and weights it by the
  full router distribution; it always uses the dense dispatch path.
- `dispatch="sparse"` calls only experts that received assigned tokens;
  `dispatch="dense"` runs every expert on the full batch and masks outputs with
  zero gates. `dispatch` only matters for top-k routing.
- `normalize_gates`: when `None` (the default) it is `True` for top-k routing
  with `top_k > 1` and `False` for top-1 (Switch-style) routing and soft routing.
  When enabled, selected gates are divided by their per-token sum; a zero sum
  raises `ValueError`.
- `aux_loss_weight` defaults to `0.01`. The Switch-style auxiliary loss
  `E * sum_e f_e * P_e` is only added for `strategy="topk"` with
  `aux_loss_weight > 0`; soft/dense routing reports `0.0`.
- `expert_parallel` requires `strategy="topk"` and `dispatch="sparse"`
  (otherwise `ValueError`). It receives `forward(x, indices, gates, experts,
  training)` / `backward(grad, cache, experts)`, e.g.
  `ExpertParallelExecutor`.
- `seed` spawns `num_experts + 1` `SeedSequence` children: one for the router
  and one per expert (the default factory forwards `seed=` to `Expert`).
- `get_config()` round-trips through `from_config()`, but it does **not** store
  `seed`, `expert_factory` or `expert_parallel`.

`forward(x, training=None)` accepts inputs whose last axis is `input_dim`
(e.g. `(tokens, features)` or `(batch, tokens, features)`) and raises on an
empty batch. It stores forward state in `self._cache` and diagnostics in
`self.last_routing`, so a single `MoELayer` instance must **not** be used
concurrently from multiple threads.

### Memory and compute

Sparse dispatch skips inactive experts computationally, but **all expert
parameters are stored in memory regardless**; MoE does not reduce parameter
storage.

### Auxiliary loss and gradients

`auxiliary_loss()` returns the most recent `aux_loss_weight * load_balancing_loss`.
During `backward`, the load-balancing gradient
`aux_loss_weight * load_balancing_grad` is added to the router probabilities, so
the router receives it in the same pass. `Model.total_auxiliary_loss()` sums
auxiliary losses over submodules; `Model.loss_and_gradients`/`Trainer` add that
scalar to the reported loss. `compute_dprobs(grad)` returns `(dx, dprobs)` and
`backward(grad)` also backpropagates through the router.

### Introspection

- `routing_stats()`: returns `routing_statistics(...)` for the most recent
  forward; raises `RuntimeError` if no forward has run.
- `specialization(labels)`: per-class expert choice fractions, NMI and
  dominance for the most recent batch.
- `visualization_data(num_bins=10)`: confidence, entropy, top-1 expert,
  expert counts and confidence histogram.
- `reset_routing_stats()`: clears `last_routing` and resets `_aux_loss` to 0.

## `Router`, `Expert`, and routing helpers

```python
Router(input_dim, num_experts, bias=True, init="xavier",
       temperature=1.0, rng=None, seed=None)
Expert(input_dim, output_dim, hidden_dims=(128,), activation="relu",
       dropout=0.0, init="he", rng=None, seed=None)
build_expert_factory(input_dim, output_dim, hidden_dims, activation="relu",
                     dropout=0.0, init="he")
```

- `Router` computes `softmax(x @ W + b) / temperature` over experts and caches
  its last forward for backward. Its gradient accumulates into `W`/`b`.
- `Expert` is a feed-forward MLP: each hidden layer is
  `Dense -> activation -> optional Dropout`, ending in a `Dense` with `xavier`
  initialization. It accepts both `rng=` and `seed=` (`seed` creates a private
  generator). If `activation` is a `Layer` **instance**, `Expert` deep-copies it
  for each hidden layer so stateful activations do not share forward masks.
- `build_expert_factory(...)` returns a callable `factory(index, seed=None)`
  that builds `Expert`s with the given settings.
- A custom `expert_factory(index, seed=None)` must return a `Module` that
  accepts and returns 2-D `(tokens, features)` arrays. If the factory does not
  accept a `seed` keyword (and has no `**kwargs`), it is called as
  `factory(index)`.

Routing helpers in `numpyforge.moe`:

| Function | Behaviour |
| --- | --- |
| `top_k_routing(probs, k)` | Stable descending sort; ties prefer the lower expert index. Returns `(N, k)` int64 indices and raw gates. |
| `top1_routing(probs)` / `top2_routing(probs)` | Convenience wrappers for `k=1` / `k=2`. |
| `normalize_gates(gates)` | Per-row normalization; raises if a row sums to zero. |
| `gate_grad_to_raw_grad(grad_gates, raw_gates)` | Exact backward through `normalize_gates`. |
| `soft_routing(probs)` | Assigns every expert to every token; `gates == probs`. |
| `route(probs, strategy="topk", top_k=1, normalize=False)` | Dispatch helper; raises on an unknown strategy. |

Dispatch helpers (`group_assignments`, `sparse_dispatch_forward/backward`,
`dense_dispatch_forward/backward`) operate on 2-D token matrices. Sparse
dispatch groups `(token, slot)` assignments per active expert in ascending
expert order and accumulates gradients only for tokens an expert processed.

## Balancing and diagnostics

- `load_balancing_loss(probs, topk_indices, num_experts=None)` returns
  `E * sum_e f_e * P_e`; it is `1.0` for perfectly uniform routing and its
  gradient treats assignment fractions `f_e` as constants.
- `load_balancing_grad(probs, topk_indices, num_experts=None)` returns
  `(E / N) * f_e` broadcast to every token.
- `assignment_counts(topk_indices, num_experts)`, `router_entropy(probs,
  normalize=False)` and `router_confidence(probs)` provide additional metrics.
- Metrics module: `expert_load(probs=None, topk_indices=None)`,
  `expert_utilization(...)`, `load_imbalance(...)`,
  `normalized_mutual_information(labels, clusters)`,
  `expert_specialization(probs, labels)`, `routing_statistics(probs,
  topk_indices=None, topk_gates=None, aux_loss=0.0)`,
  `token_specialization_split(probs, features=None)` and
  `routing_visualization_data(probs, topk_indices=None, num_bins=10)`.

## High-level MoE architectures

`SparseMoE`, `DenseMoE` (`strategy="soft"`, `dispatch="dense"`), `Top1MoE`
(`top_k=1` only), `Top2MoE` (`top_k=2` only), `ResidualMoE`,
`HierarchicalMoE` and `CNNMoE` wrap a `MoELayer` and add a linear head or
convolutional trunk. They expose `model.moe` (the layer), `model.routing_stats()`
and are registered (for example `create_architecture("sparse_moe", ...)`). See
`examples/moe_demo.py`.

## Limitations and parity notes

- Sparse MoE saves compute, not parameter memory.
- Auxiliary loss is not applied to soft/dense routing.
- With `expert_parallel`, expert-parallel parity caveats apply; see
  [Parallel Processing](PARALLEL_PROCESSING.md).
- `MoELayer` caches activations on `self`; do not share one layer instance
  across concurrent threads. Use one layer replica per thread.
- `aux_loss_weight=0.0` disables both the reported auxiliary loss and its
  router gradient.

# Benchmarks

All numbers below were measured on this machine with the scripts in
`benchmarks/`:

- **Date:** 2026-12-28 (UTC)
- **Environment:** Python 3.14.4, NumPy 2.5.5, Linux x86_64 (OpenBLAS), 16 logical CPUs
- **Commands:**
  - `.venv/bin/python benchmarks/run_all.py` (10.8 s total)
  - `.venv/bin/python benchmarks/bench_pytorch_baseline.py` (skipped: PyTorch is not installed)
- **Raw results:** `benchmarks/results/all_benchmarks.json` (reproducible by
  re-running the scripts; timings vary with machine load and BLAS threading).

The benchmark suite measures real wall-clock time and real parameter/memory
counts. FLOPs are intentionally not reported because BLAS does not expose an
exact count. BLAS threads are **not** pinned, so parallel backend runs may
oversubscribe cores; treat the parallel numbers as indicative for this
environment rather than universal speedups.

## 1. Data-parallel MLP training

Model: `MLP(32 -> 256 -> 128 -> 2)`, ReLU, Adam(lr=1e-3), MSE, 41,602 params.
Data: 4,096 synthetic regression samples, batch size 64, 4 epochs, shuffle
disabled so every configuration performs identical arithmetic.

| Backend | Workers | Pool setup (s) | Time per epoch (s) | Samples/s | Train loss | Test MSE | Max \|dW\| vs sequential |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sequential | 1 | 0.000 | 0.072 | 56,863 | 0.07028 | 0.08998 | 0 |
| thread | 2 | 0.000 | 0.057 | 72,038 | 0.07028 | 0.08998 | 6.9e-16 |
| thread | 4 | 0.000 | 0.085 | 48,114 | 0.07028 | 0.08998 | 2.7e-16 |
| process | 2 | 0.264 | 0.114 | 35,834 | 0.07028 | 0.08998 | 6.9e-16 |
| process | 4 | 0.206 | 0.249 | 16,442 | 0.07028 | 0.08998 | 2.7e-16 |

Observations:

- All backends converge to the same weights (max difference <= 7e-16) and
  identical test MSE: data-parallel gradient accumulation preserves the
  sequential math for deterministic per-sample losses.
- With this small model, 2 threads gave ~1.27x throughput; 4 threads did not
  improve further (shard overhead and BLAS/GIL contention). Process pools pay
  a ~0.2-0.3 s startup and per-batch pickling cost that dominates for short
  epochs, making them slower than sequential here.

## 2. Single-process inference latency

Model: `MLP(64 -> 512 -> 256 -> 10)`, ReLU, 167,178 parameters, 2,048 samples,
3 timed repeats after 1 warm-up.

| Batch size | Mean total (ms) | Per-sample (ms) | Throughput (samples/s) |
| ---: | ---: | ---: | ---: |
| 1 | 67.66 | 0.0330 | 30,271 |
| 16 | 10.57 | 0.0052 | 193,786 |
| 128 | 7.63 | 0.0037 | 268,301 |
| 2048 | 9.04 | 0.0044 | 226,592 |

Batching from 1 to 128 improves throughput ~8.9x.

## 3. Parallel inference (`InferenceParallel`)

Same model and 2,048-sample input, `batch_size=128`, 3 timed repeats after
warm-up. `max|dPred|` is relative to plain `model.predict`.

| Backend | Workers | Pool setup (s) | Mean total (ms) | Throughput (samples/s) | Max \|dPred\| |
| --- | ---: | ---: | ---: | ---: | ---: |
| sequential | 1 | 0.000 | 5.98 | 342,630 | 0 |
| thread | 2 | 0.000 | 8.84 | 231,787 | 0 |
| thread | 4 | 0.000 | 15.98 | 128,189 | 0 |
| process | 2 | 0.277 | 405.80 | 5,047 | 0 |
| process | 4 | 0.263 | 568.83 | 3,600 | 0 |

Observations:

- Prediction outputs are bit-identical across all configurations.
- For this moderate model, thread overhead exceeds the benefit (each shard
  already uses efficient BLAS matmuls). Process workers are much slower here
  because every call serialises model weights and input batches to workers and
  results back; they are only worthwhile for heavier per-sample compute or
  when the pool is long-lived and data transfer is amortised.

## 4. Raw backend overhead

500 trivial Python tasks (`lambda value: value + 1`) per call, 3 timed
repeats after 1 warm-up. This isolates scheduling/serialization overhead.

| Backend | Workers | Mean total (ms) | Tasks/s |
| --- | ---: | ---: | ---: |
| sequential | 1 | 0.02 | 28,495,441 |
| thread | 2 | 1.62 | 308,218 |
| thread | 4 | 1.80 | 277,617 |
| process | 2 | 22.67 | 22,060 |
| process | 4 | 20.16 | 24,806 |

Thread submission costs microseconds per task; process round-trips cost tens of
microseconds per task. Parallel backends only pay off when each task does
meaningful NumPy work.

## 5. MoE dispatch: sparse vs dense

One `MoELayer`: 8 experts, each `64 -> 128 -> 128 -> 64`, 265,224 total
parameters (all experts stored in every configuration), 256 tokens, forward
in eval mode, then forward + backward including the Switch-style auxiliary
loss. 5 timed repeats after 2 warm-ups.

| Config | Top-k | Dispatch | Forward (ms) | Forward+backward (ms) | Tokens/s (fwd+bwd) | Aux loss | Max \|out diff\| vs dense |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| sparse top-1 | 1 | sparse | 0.66 | 1.92 | 133,232 | 0.0103 | 0 |
| sparse top-2 | 2 | sparse | 1.19 | 3.26 | 78,482 | 0.0102 | 0 |
| dense top-1 | 1 | dense | 2.24 | 10.68 | 23,964 | 0.0103 | - |
| dense top-2 | 2 | dense | 2.14 | 9.81 | 26,098 | 0.0102 | - |
| soft (all experts) | 8 | dense | 3.89 | 8.59 | 29,796 | 0.0000 | - |

Measured speedups (forward+backward wall time):

- sparse top-1 vs dense top-1: **5.56x**
- sparse top-2 vs dense top-2: **3.01x**
- sparse top-1 vs soft dense: **4.47x**

Sparse and dense dispatch with the same routing produce identical outputs
(max difference 0.0). Sparse dispatch skips inactive experts per token, which
is where the speedup comes from. **Parameter memory is identical (2,121,792
bytes of float64 parameters in all rows)** — MoE does not reduce storage.
Note dense top-1 was slower than dense top-2 in this run because dense
dispatch evaluates all experts and applies masks; the exact cost depends on
masking/stacking overhead and on BLAS shapes.

Router statistics for the same 256-token batch (counts per expert):

| Config | Expert counts | Max share |
| --- | --- | ---: |
| sparse top-1 / dense top-1 | [36, 26, 42, 35, 22, 24, 26, 45] | 0.18 |
| sparse top-2 / dense top-2 | [64, 57, 76, 73, 59, 51, 60, 72] | 0.15 |
| soft (all experts) | [256, 256, 256, 256, 256, 256, 256, 256] | 0.125 |

## 6. Expert-parallel MoE

Top-2 sparse `MoELayer`, 8 experts, 256 tokens, 4 executor workers, 3 timed
repeats after 2 warm-ups. Outputs and gradients are compared against the plain
layer without an executor.

| Config | Setup (s) | Forward+backward (ms) | Tokens/s | Max \|dOut\| | Max \|dGrad\| |
| --- | ---: | ---: | ---: | ---: | ---: |
| plain (no executor) | 0.000 | 3.49 | 73,278 | 0 | 0 |
| executor: sequential | 0.000 | 4.07 | 62,931 | 0 | 0 |
| executor: thread | 0.000 | 2.87 | 89,267 | 0 | 0 |
| executor: process | 0.138 | 15.02 | 17,044 | 0 | 0 |

Thread-based expert parallelism gave ~1.22x throughput over plain execution
with exact output/gradient parity. Process mode was dominated by serialization
of token shards and gradients.

## 7. MoE convergence comparison

Architectures: input 8 -> MoE (3 experts, hidden 32, model_dim 24) -> head 4;
3,367 parameters each. Synthetic 4-class Gaussian clusters, 768 train / 256
test samples, 20 epochs, batch 32, Adam(lr=0.01), identical data/seed
(`seed=0` for model init, `seed=0` for shuffling), cross-entropy + routing aux
loss (weight 0.01 for sparse models).

| Model | Train time (s) | Final train loss | Test loss | Test accuracy | Expert counts (test) | Imbalance | Routing aux loss |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| sparse top-1 | 0.211 | 0.0120 | 0.0120 | 1.0000 | [36, 65, 27] | 0.3800 | 0.0106 |
| sparse top-2 | 0.224 | 0.0094 | 0.0093 | 1.0000 | [122, 79, 55] | 0.3248 | 0.0091 |
| dense soft | 0.180 | 0.0003 | 0.0003 | 1.0000 | [128, 128, 128] | 0.0000 | 0.0000 |

On this small, easy synthetic task all three reach 100% test accuracy; dense
soft routing fits the training loss more tightly, while sparse models carry
the load-balancing auxiliary term in their reported loss and show mild expert
imbalance. This is a functional convergence check, not a claim that any
variant is universally better.

## 8. Optimization benchmark for v1.0.2

These measurements isolate the benchmark-driven optimization work on the
required wide-output handwritten-character workload and supporting kernels.
The baseline artifact `benchmarks/results/optimization_baseline.json` is kept
immutable; the final run is in `benchmarks/results/optimization_final.json`.
Timings vary with machine load and BLAS threading.

- **Environment:** Python 3.14.4, NumPy 2.5.5 (OpenBLAS), Linux x86_64,
  16 logical CPUs.
- **Workload:** `3072 -> (1024, 512, 256, 128) -> 117797`, Adam, batch sizes
  16/32/64/128, controlled synthetic input.
- **Reproduce:**

  ```bash
  .venv/bin/python benchmarks/bench_optimization.py --label final
  ```

### Required workload (baseline → final)

| Batch | Step (ms) | Speedup | Loss (ms) | Fwd+Bwd (ms) | Optimizer (ms) | Samples/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 310.1 → 138.6 | 2.24× | 18.2 → 4.2 | 178.1 → 54.8 | 162.4 → 65.5 | 51.6 → 115.5 |
| 32 | 331.3 → 139.9 | 2.37× | 43.6 → 8.9 | 161.7 → 69.6 | 159.1 → 64.6 | 96.6 → 228.8 |
| 64 | 437.2 → 247.8 | 1.76× | 93.9 → 18.9 | 275.4 → 99.5 | 165.7 → 66.3 | 146.4 → 258.3 |
| 128 | 594.2 → 230.9 | 2.57× | 182.0 → 38.1 | 421.6 → 210.6 | 161.1 → 65.9 | 215.4 → 554.3 |

Fresh-process memory (first-step peak / steady peak, MB):

| Batch | Baseline | Final | Reduction |
| ---: | ---: | ---: | ---: |
| 16 | 662.5 / 373.9 | 320.1 / 29.9 | 51.7% / 92.0% |
| 32 | 691.3 / 402.6 | 348.9 / 58.9 | 49.5% / 85.4% |
| 64 | 748.9 / 460.1 | 406.5 / 117.0 | 45.7% / 74.6% |
| 128 | 864.0 / 692.1 | 521.6 / 234.1 | 39.6% / 66.2% |

### Kernel and secondary benchmarks

| Benchmark | Baseline | Final | Speedup |
| --- | ---: | ---: | ---: |
| Adam `1024×1024` step | 6.91 ms | 3.35 ms | 2.06× |
| AdamW step | 7.59 ms | 3.49 ms | 2.17× |
| Adam AMSGrad step | 7.51 ms | 3.86 ms | 1.95× |
| RMSProp step | 4.94 ms | 2.83 ms | 1.75× |
| RMSProp centered+momentum | 8.43 ms | 4.64 ms | 1.82× |
| SGD momentum / Nesterov | 2.24 / 3.22 ms | 1.29 / 1.47 ms | 1.74× / 2.19× |
| Dense `128→117797` forward | 47.57 ms | 20.53 ms | 2.32× |
| Dense `128→117797` fwd+bwd | 144.47 ms | 72.20 ms | 2.00× |
| Training benchmark | 0.0603 s (101.9k samples/s) | 0.0545 s (112.7k samples/s) | 1.11× |
| MoE `group_assignments` | 1.50 ms | 0.345 ms | 4.34× |

MoE sparse forward+backward and threaded parallel benchmarks showed no
consistent additional speedup and are reported in the JSON artifacts rather
than claimed as gains. Optimizer transient peak allocation dropped from
8–32 MB to about 1 MB for all tested optimizers. Full-scale handwriting
training (330,396 rows × 117,797 classes) was not executed because a single
full prediction matrix would require roughly 39 GB; loader equivalence,
memory-saving shuffle and mini-dataset end-to-end checks were used instead.

## Optional PyTorch baseline

`benchmarks/bench_pytorch_baseline.py` builds the same `32 -> 256 -> 128 -> 2`
MLP in PyTorch (float64, CPU), trains for 4 epochs with Adam(lr=1e-3) and
batch 64 on the same deterministic regression data, and writes
`benchmarks/results/pytorch_baseline.json` only if PyTorch is installed.

In this environment PyTorch is **not installed**, so the script printed:

```
PyTorch is not installed in this environment; baseline skipped (no results written).
```

No PyTorch numbers are reported. NeuralPy itself never imports PyTorch.

## Reproducing

```bash
cd /path/to/neuralpy
.venv/bin/python benchmarks/run_all.py
# Individual scripts:
.venv/bin/python benchmarks/bench_parallel.py
.venv/bin/python benchmarks/bench_moe.py
.venv/bin/python benchmarks/bench_pytorch_baseline.py
```

`bench_parallel.py` and `bench_moe.py` are standalone and also called by
`run_all.py`; each writes a JSON report under `benchmarks/results/`.

"""Expert parallelism for sparse top-k mixture-of-experts layers.

:class:`ExpertParallelExecutor` implements the executor protocol expected by
:class:`~numpyforge.moe.MoELayer` (``expert_parallel=...``)::

    forward(x, indices, gates, experts, training=False) -> (out, cache)
    backward(grad, cache, experts)                    -> (dx, dgates)

Only experts that receive tokens are run (the same sparse dispatch semantics
as the default single-process path), but active experts execute concurrently.
"""

from __future__ import annotations

import pickle

import numpy as np

from ..moe.dispatch import group_assignments
from ..utils.validation import check_positive_int
from .backend import SequentialBackend, ThreadBackend, MultiprocessingBackend
from .worker import expert_backward_task, expert_forward_task


class ExpertParallelExecutor:
    """Execute sparse MoE experts in parallel across tokens assigned to them.

    Parameters
    ----------
    num_workers : int, optional
        Worker count (defaults to CPU count; capped by the number of active
        experts).  With ``backend="sequential"`` no pool is created.
    backend : {"sequential", "thread", "process"}
        * ``"sequential"`` — active experts run inline (useful for testing).
        * ``"thread"`` — experts are shared with the caller and run on a
          thread pool.  Each active expert runs at most once per forward, so
          expert caches are not touched concurrently.  NumPy/BLAS releases the
          GIL for large matrix products, so threads can give real speedups for
          sufficiently large experts.
        * ``"process"`` — active experts are pickled and sent to a spawn-based
          worker pool.  Forward is stateless: the worker returns the expert
          *after* its forward pass (including the cache needed for backward),
          and backward ships that state back to a (possibly different) worker.
          The worker returns ``dL/dx`` and the expert's parameter gradients,
          which :meth:`backward` accumulates onto the caller's local expert
          modules.  Buffer updates made inside workers (for example
          BatchNorm running statistics) are **not** copied back to the local
          experts, and each forward cache supports only one backward pass.
          This mode is therefore exact for stateless experts (the common
          Dense/MLP experts) and approximate for experts with buffers.
    """

    def __init__(self, num_workers: int | None = None, backend: str = "thread"):
        if not isinstance(backend, str):
            raise TypeError(f"backend must be a string, got {type(backend).__name__}")
        key = backend.strip().lower().replace("-", "_")
        aliases = {
            "sequential": "sequential",
            "serial": "sequential",
            "single": "sequential",
            "thread": "thread",
            "threads": "thread",
            "threading": "thread",
            "process": "process",
            "processes": "process",
            "multiprocessing": "process",
            "mp": "process",
        }
        if key not in aliases:
            raise ValueError(f"Unknown backend {backend!r}. Use 'sequential', 'thread' or 'process'.")
        self.backend_name = aliases[key]
        if num_workers is not None:
            num_workers = check_positive_int(num_workers, "num_workers")
        self._closed = False
        if self.backend_name == "sequential":
            self._backend = SequentialBackend(1)
            self.num_workers = 1
        elif self.backend_name == "thread":
            self._backend = ThreadBackend(num_workers)
            self.num_workers = self._backend.num_workers
        else:
            self._backend = MultiprocessingBackend(num_workers)
            self.num_workers = self._backend.num_workers

    # ------------------------------------------------------------------ forward
    def forward(self, x, indices, gates, experts, training: bool = False):
        """Run active experts on their gathered token sub-batches.

        Returns ``(output, cache)`` where ``output`` has shape ``(N, D_out)``.
        """
        if self._closed:
            raise RuntimeError("ExpertParallelExecutor is closed")
        x = np.asarray(x)
        if x.ndim != 2:
            raise ValueError(f"x must be 2-D (tokens, features), got shape {x.shape}")
        idx = np.asarray(indices)
        if idx.ndim != 2:
            raise ValueError(f"topk_indices must be 2-D (tokens, top_k), got shape {idx.shape}")
        if not np.issubdtype(idx.dtype, np.integer):
            raise ValueError("topk_indices must have an integer dtype")
        gates_arr = np.asarray(gates, dtype=np.float64)
        if idx.shape != gates_arr.shape:
            raise ValueError(
                f"topk_indices shape {idx.shape} does not match topk_gates shape {gates_arr.shape}"
            )
        n, num_experts = x.shape[0], len(experts)
        if idx.shape[0] != n:
            raise ValueError(f"topk_indices has {idx.shape[0]} rows but x has {n} tokens")
        experts = list(experts)
        groups = group_assignments(idx, num_experts)
        if not groups:
            raise RuntimeError("no tokens were routed to any expert")

        process = self.backend_name == "process"
        if process:
            items = []
            for expert_id, tok, _slot in groups:
                try:
                    expert_bytes = pickle.dumps(experts[expert_id])
                except Exception as exc:
                    raise RuntimeError(
                        f"backend='process' requires picklable experts (expert {expert_id} "
                        f"of type {type(experts[expert_id]).__name__} failed: {exc}). "
                        "Use backend='thread' or 'sequential'."
                    ) from exc
                items.append((expert_bytes, x[tok], training))
            raw_results = self._backend.execute(expert_forward_task, items)
            results = [r["out"] for r in raw_results]
            states = [r["state"] for r in raw_results]
        else:

            def run_group(group):
                expert_id, tok, _slot = group
                return np.asarray(experts[expert_id](x[tok], training=training))

            results = self._backend.execute(run_group, groups)
            states = [None] * len(groups)

        out = None
        entries = []
        for (expert_id, tok, slot), e_out, state in zip(groups, results, states):
            e_out = np.asarray(e_out)
            if e_out.ndim != 2 or e_out.shape[0] != tok.size:
                raise ValueError(
                    f"expert {expert_id} returned shape {e_out.shape} for {tok.size} tokens"
                )
            if out is None:
                out = np.zeros((n, e_out.shape[1]), dtype=np.result_type(e_out, np.float64))
            elif e_out.shape[1] != out.shape[1]:
                raise ValueError(
                    f"expert {expert_id} output width {e_out.shape[1]} differs from {out.shape[1]}"
                )
            g = gates_arr[tok, slot]
            out[tok] += g[:, None] * e_out
            entry = {
                "expert": int(expert_id),
                "tok": tok,
                "slot": slot,
                "out": e_out,
                "gates": g,
            }
            if process:
                entry["state"] = state
            entries.append(entry)
        cache = {
            "mode": "sparse",
            "entries": entries,
            "x_shape": x.shape,
            "num_experts": num_experts,
            "num_tokens": n,
            "top_k": idx.shape[1],
            "_expert_parallel": True,
        }
        return out, cache

    # ----------------------------------------------------------------- backward
    def backward(self, grad, cache, experts):
        """Backpropagate through active experts; returns ``(dx, dgates)``.

        For ``backend="process"`` the worker-computed expert parameter
        gradients are accumulated onto the local ``experts`` before returning.
        """
        if self._closed:
            raise RuntimeError("ExpertParallelExecutor is closed")
        if not isinstance(cache, dict) or cache.get("mode") != "sparse":
            raise ValueError("ExpertParallelExecutor.backward requires a sparse dispatch cache")
        if cache.get("_backward_done"):
            raise RuntimeError(
                "expert-parallel backward was already performed for this cache; "
                "run a new forward pass before calling backward again"
            )
        grad = np.asarray(grad)
        n, k = cache["num_tokens"], cache["top_k"]
        if grad.shape[0] != n:
            raise ValueError(f"grad has {grad.shape[0]} rows but forward saw {n} tokens")
        x_shape = cache["x_shape"]
        experts = list(experts)
        entries = cache["entries"]
        dx = np.zeros(x_shape, dtype=np.result_type(grad, np.float64))
        dgates = np.zeros((n, k), dtype=np.result_type(grad, np.float64))

        if self.backend_name == "process":
            items = []
            for entry in entries:
                tok, slot, g = entry["tok"], entry["slot"], entry["gates"]
                g_tok = grad[tok]
                dgates[tok, slot] = np.sum(g_tok * entry["out"], axis=1)
                items.append((entry["state"], g[:, None] * g_tok))
            results = self._backend.execute(expert_backward_task, items)
            for entry, result in zip(entries, results):
                dx_sub = np.asarray(result["dx"])
                if dx_sub.shape != (entry["tok"].size, x_shape[1]):
                    raise ValueError(
                        f"expert {entry['expert']} returned input gradient shape {dx_sub.shape}, "
                        f"expected {(entry['tok'].size, x_shape[1])}"
                    )
                dx[entry["tok"]] += dx_sub
                expert = experts[entry["expert"]]
                local_params = dict(expert.named_parameters())
                for pname, pgrad in result["grads"].items():
                    if pname not in local_params:
                        raise RuntimeError(
                            f"worker returned gradient for unknown expert parameter {pname!r}"
                        )
                    local_params[pname].grad += pgrad
                # Release the serialized expert state now that backward is done.
                entry.pop("state", None)
            cache["_backward_done"] = True
            return dx, dgates

        def run_backward(entry):
            tok, slot, g = entry["tok"], entry["slot"], entry["gates"]
            g_tok = grad[tok]
            dx_sub = np.asarray(experts[entry["expert"]].backward(g[:, None] * g_tok))
            if dx_sub.shape != (tok.size, x_shape[1]):
                raise ValueError(
                    f"expert {entry['expert']} returned input gradient shape {dx_sub.shape}, "
                    f"expected {(tok.size, x_shape[1])}"
                )
            return dx_sub

        dx_subs = self._backend.execute(run_backward, entries)
        for entry, dx_sub in zip(entries, dx_subs):
            tok, slot, g = entry["tok"], entry["slot"], entry["gates"]
            g_tok = grad[tok]
            dgates[tok, slot] = np.sum(g_tok * entry["out"], axis=1)
            dx[tok] += dx_sub
        cache["_backward_done"] = True
        return dx, dgates

    def close(self) -> None:
        if not self._closed:
            self._backend.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


__all__ = ["ExpertParallelExecutor"]

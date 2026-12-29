"""Top-level worker functions for process-based parallelism (spawn-safe).

Everything in this module must remain importable by spawned child processes
and all arguments/return values must be picklable.  Models are sent to a
process pool once (via the pool initializer) and their weights are refreshed
from the master model on every call, so results always reflect the current
master parameters.
"""

from __future__ import annotations

import pickle

import numpy as np

_WORKER_MODEL = None


# ------------------------------------------------------------------ models
def init_worker_model(model_bytes: bytes) -> None:
    """Process-pool initializer: unpickle the model once per worker process."""
    global _WORKER_MODEL
    _WORKER_MODEL = pickle.loads(model_bytes)


def _require_worker_model():
    if _WORKER_MODEL is None:
        raise RuntimeError(
            "Process worker was not initialised with a model; use the backend's initializer."
        )
    return _WORKER_MODEL


def worker_shard_gradients(task):
    """Compute loss and gradients on one data shard.

    Parameters
    ----------
    task : (state, x, y)
        ``state`` is a model ``state_dict()`` used to refresh the worker copy.

    Returns
    -------
    dict
        ``{"data_loss": float, "aux_loss": float, "grads": {name: array}}``.
        Regularisation is *not* included here; the master adds it once.
    """
    state, x, y = task
    model = _require_worker_model()
    model.load_state_dict(state, strict=True)
    model.zero_grad()
    output = model.forward(x, training=True)
    data_loss, grad = model.compute_loss(output, y)
    model.backward(grad)
    aux_loss = float(model.total_auxiliary_loss())
    grads = {name: p.grad.copy() for name, p in model.named_parameters()}
    return {"data_loss": float(data_loss), "aux_loss": aux_loss, "grads": grads}


def worker_predict_shard(task):
    """Run eval-mode prediction on one data shard: ``task = (state, x, batch_size)``."""
    state, x, batch_size = task
    model = _require_worker_model()
    model.load_state_dict(state, strict=True)
    return np.asarray(model.predict(x, batch_size=batch_size))


# ------------------------------------------------------------------ experts
# Expert-parallel tasks are stateless with respect to the worker: the expert
# (together with its forward cache) is carried as pickled bytes so backward is
# not required to land on the worker process that ran forward.
def expert_forward_task(task):
    """Run one expert on its token sub-batch inside a worker process.

    ``task = (expert_bytes, x_sub, training)``.  Returns
    ``{"out": output, "state": expert_bytes_after_forward}``; the returned
    bytes contain the expert together with the cache needed for backward.
    """
    expert_bytes, x_sub, training = task
    expert = pickle.loads(expert_bytes)
    out = np.asarray(expert(x_sub, training=training))
    return {"out": out, "state": pickle.dumps(expert)}


def expert_backward_task(task):
    """Backpropagate through a pickled expert: ``(state_bytes, grad_sub)``.

    Returns ``{"dx": dL/dx_sub, "grads": {param_name: dL/dparam}}`` so the
    caller can accumulate the worker-computed parameter gradients onto its
    local expert modules (which live in a different process).
    """
    state_bytes, grad_sub = task
    expert = pickle.loads(state_bytes)
    dx = np.asarray(expert.backward(grad_sub))
    grads = {name: param.grad.copy() for name, param in expert.named_parameters()}
    return {"dx": dx, "grads": grads}


__all__ = [
    "init_worker_model",
    "worker_shard_gradients",
    "worker_predict_shard",
    "expert_forward_task",
    "expert_backward_task",
]

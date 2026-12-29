"""Mixture-of-Experts: router, experts, dispatch, balancing and metrics."""

from .balancing import (
    assignment_counts,
    load_balancing_grad,
    load_balancing_loss,
    router_confidence,
    router_entropy,
)
from .dispatch import (
    dense_dispatch_backward,
    dense_dispatch_forward,
    group_assignments,
    sparse_dispatch_backward,
    sparse_dispatch_forward,
)
from .expert import Expert, build_expert_factory
from .metrics import (
    expert_load,
    expert_specialization,
    expert_utilization,
    load_imbalance,
    normalized_mutual_information,
    routing_statistics,
    routing_visualization_data,
    token_specialization_split,
)
from .moe import MoELayer
from .router import Router
from .routing import (
    gate_grad_to_raw_grad,
    normalize_gates,
    route,
    soft_routing,
    top1_routing,
    top2_routing,
    top_k_routing,
)

__all__ = [
    "Router",
    "Expert",
    "build_expert_factory",
    "MoELayer",
    "group_assignments",
    "sparse_dispatch_forward",
    "sparse_dispatch_backward",
    "dense_dispatch_forward",
    "dense_dispatch_backward",
    "assignment_counts",
    "load_balancing_loss",
    "load_balancing_grad",
    "router_entropy",
    "router_confidence",
    "top_k_routing",
    "top1_routing",
    "top2_routing",
    "normalize_gates",
    "gate_grad_to_raw_grad",
    "soft_routing",
    "route",
    "expert_load",
    "expert_utilization",
    "load_imbalance",
    "normalized_mutual_information",
    "expert_specialization",
    "routing_statistics",
    "token_specialization_split",
    "routing_visualization_data",
]

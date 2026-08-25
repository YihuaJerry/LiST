from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import torch


@dataclass
class LocalSimplexArtifacts:
    task_order: List[str]
    similarity_metric: str
    local_neighbor_k: int
    local_set_size: int
    target_prior_mass: float
    neighbor_temperature: float
    covariance_eps: float
    task_repr_matrix: torch.Tensor
    similarity_matrix: torch.Tensor
    local_index_matrix: torch.Tensor
    prior_weight_matrix: torch.Tensor
    local_covariance_matrices: torch.Tensor
    local_precision_matrices: torch.Tensor

    def to_state(self) -> Dict[str, Any]:
        return {
            "task_order": list(self.task_order),
            "similarity_metric": str(self.similarity_metric),
            "local_neighbor_k": int(self.local_neighbor_k),
            "local_set_size": int(self.local_set_size),
            "target_prior_mass": float(self.target_prior_mass),
            "neighbor_temperature": float(self.neighbor_temperature),
            "covariance_eps": float(self.covariance_eps),
            "task_repr_matrix": self.task_repr_matrix.detach().cpu(),
            "similarity_matrix": self.similarity_matrix.detach().cpu(),
            "local_index_matrix": self.local_index_matrix.detach().cpu(),
            "prior_weight_matrix": self.prior_weight_matrix.detach().cpu(),
            "local_covariance_matrices": self.local_covariance_matrices.detach().cpu(),
            "local_precision_matrices": self.local_precision_matrices.detach().cpu(),
        }

    @classmethod
    def from_state(cls, state: Dict[str, Any]) -> "LocalSimplexArtifacts":
        return cls(
            task_order=list(state["task_order"]),
            similarity_metric=str(state["similarity_metric"]),
            local_neighbor_k=int(state["local_neighbor_k"]),
            local_set_size=int(state["local_set_size"]),
            target_prior_mass=float(state["target_prior_mass"]),
            neighbor_temperature=float(state["neighbor_temperature"]),
            covariance_eps=float(state["covariance_eps"]),
            task_repr_matrix=state["task_repr_matrix"].detach().cpu(),
            similarity_matrix=state["similarity_matrix"].detach().cpu(),
            local_index_matrix=state["local_index_matrix"].detach().cpu(),
            prior_weight_matrix=state["prior_weight_matrix"].detach().cpu(),
            local_covariance_matrices=state["local_covariance_matrices"].detach().cpu(),
            local_precision_matrices=state["local_precision_matrices"].detach().cpu(),
        )


def build_task_repr_matrix(anchor_matrix: torch.Tensor, task_vector_matrix: torch.Tensor) -> torch.Tensor:
    anchors = anchor_matrix.detach().to(dtype=torch.float32)
    task_vectors = task_vector_matrix.detach().to(device=anchors.device, dtype=torch.float32)
    if anchors.ndim != 2 or task_vectors.ndim != 2:
        raise ValueError("anchor_matrix and task_vector_matrix must both be 2D.")
    if anchors.size(0) != task_vectors.size(0):
        raise ValueError(f"Task count mismatch: {anchors.size(0)} vs {task_vectors.size(0)}")
    return torch.cat([anchors, task_vectors], dim=-1)


def cosine_similarity_matrix(matrix: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    features = matrix.detach().to(dtype=torch.float32)
    if features.ndim != 2:
        raise ValueError(f"matrix must be 2D, got {tuple(features.shape)}")
    norms = torch.linalg.vector_norm(features, dim=-1, keepdim=True).clamp_min(eps)
    normalized = features / norms
    return normalized @ normalized.transpose(0, 1)


def build_local_simplex_artifacts(
    task_order: List[str],
    anchor_matrix: torch.Tensor,
    task_vector_matrix: torch.Tensor,
    *,
    similarity_metric: str = "cosine",
    local_neighbor_k: int = 2,
    target_prior_mass: float = 0.75,
    neighbor_temperature: float = 0.35,
    covariance_eps: float = 1.0e-3,
) -> LocalSimplexArtifacts:
    metric_name = str(similarity_metric).strip().lower()
    if metric_name != "cosine":
        raise ValueError(f"Unsupported similarity_metric={similarity_metric!r}. Only 'cosine' is currently supported.")

    anchors = anchor_matrix.detach().to(dtype=torch.float32)
    if anchors.ndim != 2:
        raise ValueError(f"anchor_matrix must be 2D, got {tuple(anchors.shape)}")
    if anchors.size(0) != len(task_order):
        raise ValueError(f"task_order size mismatch: {len(task_order)} vs {anchors.size(0)}")

    task_repr_matrix = build_task_repr_matrix(anchor_matrix=anchors, task_vector_matrix=task_vector_matrix)
    similarity = cosine_similarity_matrix(task_repr_matrix)

    num_tasks = int(anchors.size(0))
    anchor_dim = int(anchors.size(1))
    neighbor_k = max(0, min(int(local_neighbor_k), max(num_tasks - 1, 0)))
    local_set_size = 1 + neighbor_k

    safe_target_prior_mass = float(target_prior_mass)
    if num_tasks <= 1:
        safe_target_prior_mass = 1.0
    safe_target_prior_mass = min(max(safe_target_prior_mass, 1.0e-6), 1.0)
    safe_temperature = max(float(neighbor_temperature), 1.0e-6)
    safe_covariance_eps = max(float(covariance_eps), 1.0e-8)

    local_index_matrix = torch.empty(num_tasks, local_set_size, dtype=torch.long, device=anchors.device)
    prior_weight_matrix = torch.empty(num_tasks, local_set_size, dtype=torch.float32, device=anchors.device)
    covariance_matrices = torch.empty(num_tasks, anchor_dim, anchor_dim, dtype=torch.float32, device=anchors.device)
    precision_matrices = torch.empty(num_tasks, anchor_dim, anchor_dim, dtype=torch.float32, device=anchors.device)
    identity = torch.eye(anchor_dim, dtype=torch.float32, device=anchors.device)

    for task_index in range(num_tasks):
        sim_row = similarity[task_index].clone()
        sim_row[task_index] = float("-inf")

        if neighbor_k > 0:
            neighbor_indices = torch.topk(sim_row, k=neighbor_k).indices.to(dtype=torch.long)
            local_indices = torch.cat(
                [
                    torch.tensor([task_index], dtype=torch.long, device=anchors.device),
                    neighbor_indices,
                ],
                dim=0,
            )
        else:
            local_indices = torch.tensor([task_index], dtype=torch.long, device=anchors.device)

        local_index_matrix[task_index] = local_indices

        if int(local_indices.numel()) == 1:
            prior_weight_matrix[task_index] = torch.tensor([1.0], dtype=torch.float32, device=anchors.device)
        else:
            neighbor_sims = similarity[task_index, local_indices[1:]]
            neighbor_logits = neighbor_sims / safe_temperature
            neighbor_weights = torch.softmax(neighbor_logits, dim=0)
            weights = torch.empty(local_set_size, dtype=torch.float32, device=anchors.device)
            weights[0] = safe_target_prior_mass
            weights[1:] = (1.0 - safe_target_prior_mass) * neighbor_weights
            prior_weight_matrix[task_index] = weights

        local_anchors = anchors.index_select(0, local_indices)
        if int(local_anchors.size(0)) <= 1:
            covariance = safe_covariance_eps * identity
        else:
            centered = local_anchors - local_anchors.mean(dim=0, keepdim=True)
            covariance = (centered.transpose(0, 1) @ centered) / max(int(local_anchors.size(0)) - 1, 1)
            covariance = covariance + safe_covariance_eps * identity

        covariance_matrices[task_index] = covariance
        precision_matrices[task_index] = torch.linalg.pinv(covariance)

    return LocalSimplexArtifacts(
        task_order=list(task_order),
        similarity_metric=metric_name,
        local_neighbor_k=int(neighbor_k),
        local_set_size=int(local_set_size),
        target_prior_mass=float(safe_target_prior_mass),
        neighbor_temperature=float(safe_temperature),
        covariance_eps=float(safe_covariance_eps),
        task_repr_matrix=task_repr_matrix,
        similarity_matrix=similarity,
        local_index_matrix=local_index_matrix,
        prior_weight_matrix=prior_weight_matrix,
        local_covariance_matrices=covariance_matrices,
        local_precision_matrices=precision_matrices,
    )


def alpha_from_delta(delta: torch.Tensor, prior_weights: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    delta_tensor = delta.detach().to(dtype=torch.float32)
    squeeze_output = False
    if delta_tensor.ndim == 1:
        delta_tensor = delta_tensor.unsqueeze(0)
        squeeze_output = True
    elif delta_tensor.ndim != 2:
        raise ValueError(f"delta must be 1D or 2D, got {tuple(delta_tensor.shape)}")

    prior = prior_weights.detach().to(device=delta_tensor.device, dtype=torch.float32)
    if prior.ndim == 1:
        prior = prior.unsqueeze(0).expand(delta_tensor.size(0), -1)
    elif prior.ndim != 2:
        raise ValueError(f"prior_weights must be 1D or 2D, got {tuple(prior.shape)}")
    if prior.size(0) != delta_tensor.size(0) or prior.size(1) != delta_tensor.size(1):
        raise ValueError(
            f"delta/prior shape mismatch: delta={tuple(delta_tensor.shape)} prior={tuple(prior.shape)}"
        )

    logits = torch.log(prior.clamp_min(eps)) + delta_tensor
    alpha = torch.softmax(logits, dim=-1)
    return alpha.squeeze(0) if squeeze_output else alpha


def kl_to_prior(alpha: torch.Tensor, prior_weights: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    weights = alpha.detach().to(dtype=torch.float32)
    squeeze_output = False
    if weights.ndim == 1:
        weights = weights.unsqueeze(0)
        squeeze_output = True
    elif weights.ndim != 2:
        raise ValueError(f"alpha must be 1D or 2D, got {tuple(weights.shape)}")

    prior = prior_weights.detach().to(device=weights.device, dtype=torch.float32)
    if prior.ndim == 1:
        prior = prior.unsqueeze(0).expand(weights.size(0), -1)
    if prior.size() != weights.size():
        raise ValueError(f"alpha/prior shape mismatch: alpha={tuple(weights.shape)} prior={tuple(prior.shape)}")

    safe_weights = weights.clamp_min(eps)
    safe_prior = prior.clamp_min(eps)
    values = torch.sum(safe_weights * (torch.log(safe_weights) - torch.log(safe_prior)), dim=-1)
    return values.squeeze(0) if squeeze_output else values


def local_barycenters(alpha: torch.Tensor, local_anchor_matrix: torch.Tensor) -> torch.Tensor:
    weights = alpha.detach().to(dtype=torch.float32)
    squeeze_output = False
    if weights.ndim == 1:
        weights = weights.unsqueeze(0)
        squeeze_output = True
    elif weights.ndim != 2:
        raise ValueError(f"alpha must be 1D or 2D, got {tuple(weights.shape)}")

    anchors = local_anchor_matrix.detach().to(device=weights.device, dtype=torch.float32)
    if anchors.ndim != 2:
        raise ValueError(f"local_anchor_matrix must be 2D, got {tuple(anchors.shape)}")
    if weights.size(1) != anchors.size(0):
        raise ValueError(f"alpha/anchor mismatch: {weights.size(1)} vs {anchors.size(0)}")

    barycenters = weights @ anchors
    return barycenters.squeeze(0) if squeeze_output else barycenters


def mahalanobis_to_target(
    barycenters: torch.Tensor,
    target_anchor: torch.Tensor,
    precision_matrix: torch.Tensor,
) -> torch.Tensor:
    points = barycenters.detach().to(dtype=torch.float32)
    squeeze_output = False
    if points.ndim == 1:
        points = points.unsqueeze(0)
        squeeze_output = True
    elif points.ndim != 2:
        raise ValueError(f"barycenters must be 1D or 2D, got {tuple(points.shape)}")

    center = target_anchor.detach().to(device=points.device, dtype=torch.float32).reshape(1, -1)
    precision = precision_matrix.detach().to(device=points.device, dtype=torch.float32)
    if precision.ndim != 2:
        raise ValueError(f"precision_matrix must be 2D, got {tuple(precision.shape)}")

    diff = points - center
    values = torch.einsum("bi,ij,bj->b", diff, precision, diff)
    return values.squeeze(0) if squeeze_output else values

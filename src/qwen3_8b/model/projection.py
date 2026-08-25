from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import torch


@dataclass
class TaskVectorProjection:
    task_order: List[str]
    use_projection: bool
    original_dim: int
    projected_dim: int
    effective_rank: int
    mean: torch.Tensor
    basis: torch.Tensor
    explained_variance: torch.Tensor
    projected_matrix: torch.Tensor

    def to_state(self) -> Dict[str, Any]:
        return {
            "task_order": list(self.task_order),
            "use_projection": bool(self.use_projection),
            "original_dim": int(self.original_dim),
            "projected_dim": int(self.projected_dim),
            "effective_rank": int(self.effective_rank),
            "mean": self.mean.detach().cpu(),
            "basis": self.basis.detach().cpu(),
            "explained_variance": self.explained_variance.detach().cpu(),
            "projected_matrix": self.projected_matrix.detach().cpu(),
        }

    @classmethod
    def from_state(cls, state: Dict[str, Any]) -> "TaskVectorProjection":
        return cls(
            task_order=list(state["task_order"]),
            use_projection=bool(state["use_projection"]),
            original_dim=int(state["original_dim"]),
            projected_dim=int(state["projected_dim"]),
            effective_rank=int(state["effective_rank"]),
            mean=state["mean"].detach().cpu(),
            basis=state["basis"].detach().cpu(),
            explained_variance=state["explained_variance"].detach().cpu(),
            projected_matrix=state["projected_matrix"].detach().cpu(),
        )


def _pad_to_dim(matrix: torch.Tensor, target_dim: int) -> torch.Tensor:
    if int(matrix.size(-1)) == int(target_dim):
        return matrix
    if int(matrix.size(-1)) > int(target_dim):
        return matrix[..., :target_dim]
    padding_shape = list(matrix.shape[:-1]) + [int(target_dim) - int(matrix.size(-1))]
    padding = torch.zeros(*padding_shape, dtype=matrix.dtype, device=matrix.device)
    return torch.cat([matrix, padding], dim=-1)


def build_task_vector_projection(
    task_order: List[str],
    raw_matrix: torch.Tensor,
    use_projection: bool = False,
    projected_dim: int = 256,
) -> TaskVectorProjection:
    raw = raw_matrix.detach().to(dtype=torch.float32)
    if raw.ndim != 2:
        raise ValueError(f"raw_matrix must be 2D, got {tuple(raw.shape)}")
    if raw.size(0) != len(task_order):
        raise ValueError(f"task_order size mismatch: {len(task_order)} vs {raw.size(0)}")

    num_tasks, original_dim = raw.shape
    if not use_projection:
        return TaskVectorProjection(
            task_order=list(task_order),
            use_projection=False,
            original_dim=int(original_dim),
            projected_dim=int(original_dim),
            effective_rank=int(original_dim),
            mean=torch.zeros(original_dim, dtype=torch.float32, device=raw.device),
            basis=torch.empty(0, original_dim, dtype=torch.float32, device=raw.device),
            explained_variance=torch.empty(0, dtype=torch.float32, device=raw.device),
            projected_matrix=raw.clone(),
        )

    if projected_dim <= 0:
        raise ValueError(f"projected_dim must be positive when task vector projection is enabled, got {projected_dim}")

    mean = raw.mean(dim=0)
    centered = raw - mean
    if num_tasks < 2 or torch.allclose(centered, torch.zeros_like(centered)):
        projected = torch.zeros(num_tasks, projected_dim, dtype=torch.float32, device=raw.device)
        basis = torch.empty(0, original_dim, dtype=torch.float32, device=raw.device)
        explained_variance = torch.empty(0, dtype=torch.float32, device=raw.device)
        effective_rank = 0
    else:
        _, singular_values, vh = torch.linalg.svd(centered, full_matrices=False)
        raw_rank = int((singular_values > 1e-8).sum().item())
        effective_rank = min(raw_rank, int(vh.size(0)), int(projected_dim))
        basis = vh[:effective_rank].to(torch.float32)
        if effective_rank > 0:
            projected = centered @ basis.transpose(0, 1)
            projected = _pad_to_dim(projected, projected_dim)
            denom = max(num_tasks - 1, 1)
            explained_variance = (singular_values[:effective_rank] ** 2) / denom
        else:
            projected = torch.zeros(num_tasks, projected_dim, dtype=torch.float32, device=raw.device)
            explained_variance = torch.empty(0, dtype=torch.float32, device=raw.device)

    return TaskVectorProjection(
        task_order=list(task_order),
        use_projection=True,
        original_dim=int(original_dim),
        projected_dim=int(projected_dim),
        effective_rank=int(effective_rank),
        mean=mean.to(torch.float32),
        basis=basis.to(torch.float32),
        explained_variance=explained_variance.to(torch.float32),
        projected_matrix=projected.to(torch.float32),
    )

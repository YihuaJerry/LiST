from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import torch


@dataclass
class LoRAManifold:
    task_order: List[str]
    use_pca: bool
    original_dim: int
    interface_dim: int
    effective_rank: int
    mean: torch.Tensor
    basis: torch.Tensor
    explained_variance: torch.Tensor
    anchor_matrix: torch.Tensor

    def to_state(self) -> Dict[str, Any]:
        return {
            "task_order": list(self.task_order),
            "use_pca": bool(self.use_pca),
            "original_dim": int(self.original_dim),
            "interface_dim": int(self.interface_dim),
            "effective_rank": int(self.effective_rank),
            "mean": self.mean.detach().cpu(),
            "basis": self.basis.detach().cpu(),
            "explained_variance": self.explained_variance.detach().cpu(),
            "anchor_matrix": self.anchor_matrix.detach().cpu(),
        }

    @classmethod
    def from_state(cls, state: Dict[str, Any]) -> "LoRAManifold":
        return cls(
            task_order=list(state["task_order"]),
            use_pca=bool(state["use_pca"]),
            original_dim=int(state["original_dim"]),
            interface_dim=int(state["interface_dim"]),
            effective_rank=int(state["effective_rank"]),
            mean=state["mean"].detach().cpu(),
            basis=state["basis"].detach().cpu(),
            explained_variance=state["explained_variance"].detach().cpu(),
            anchor_matrix=state["anchor_matrix"].detach().cpu(),
        )


def _pad_to_interface_dim(matrix: torch.Tensor, interface_dim: int) -> torch.Tensor:
    if matrix.size(-1) == interface_dim:
        return matrix
    if matrix.size(-1) > interface_dim:
        return matrix[..., :interface_dim]
    padding = torch.zeros(
        *matrix.shape[:-1],
        interface_dim - matrix.size(-1),
        dtype=matrix.dtype,
        device=matrix.device,
    )
    return torch.cat([matrix, padding], dim=-1)


def build_lora_manifold(
    task_order: List[str],
    flat_matrix: torch.Tensor,
    use_pca: bool = True,
    pca_dim: int = 64,
) -> LoRAManifold:
    flat_matrix = flat_matrix.detach().to(dtype=torch.float32)
    if flat_matrix.ndim != 2:
        raise ValueError(f"Expected flat_matrix to be 2D, got shape {tuple(flat_matrix.shape)}")

    num_tasks, original_dim = flat_matrix.shape
    if num_tasks != len(task_order):
        raise ValueError(f"task_order size mismatch: {len(task_order)} vs {num_tasks}")

    if not use_pca:
        mean = torch.zeros(original_dim, dtype=torch.float32, device=flat_matrix.device)
        basis = torch.empty(0, original_dim, dtype=torch.float32, device=flat_matrix.device)
        explained_variance = torch.empty(0, dtype=torch.float32, device=flat_matrix.device)
        anchor_matrix = flat_matrix.clone()
        return LoRAManifold(
            task_order=list(task_order),
            use_pca=False,
            original_dim=int(original_dim),
            interface_dim=int(original_dim),
            effective_rank=int(original_dim),
            mean=mean,
            basis=basis,
            explained_variance=explained_variance,
            anchor_matrix=anchor_matrix,
        )

    if pca_dim <= 0:
        raise ValueError(f"pca_dim must be positive when PCA is enabled, got {pca_dim}")

    mean = flat_matrix.mean(dim=0)
    centered = flat_matrix - mean

    if num_tasks < 2 or torch.allclose(centered, torch.zeros_like(centered)):
        basis = torch.empty(0, original_dim, dtype=torch.float32, device=flat_matrix.device)
        explained_variance = torch.empty(0, dtype=torch.float32, device=flat_matrix.device)
        effective_rank = 0
        anchor_matrix = torch.zeros(num_tasks, pca_dim, dtype=torch.float32, device=flat_matrix.device)
    else:
        _, singular_values, vh = torch.linalg.svd(centered, full_matrices=False)
        raw_rank = int((singular_values > 1e-8).sum().item())
        effective_rank = min(raw_rank, int(vh.size(0)), int(pca_dim))
        basis = vh[:effective_rank].to(torch.float32)
        if effective_rank > 0:
            anchor_matrix = centered @ basis.transpose(0, 1)
            anchor_matrix = _pad_to_interface_dim(anchor_matrix, pca_dim)
            denom = max(num_tasks - 1, 1)
            explained_variance = (singular_values[:effective_rank] ** 2) / denom
        else:
            anchor_matrix = torch.zeros(num_tasks, pca_dim, dtype=torch.float32, device=flat_matrix.device)
            explained_variance = torch.empty(0, dtype=torch.float32, device=flat_matrix.device)

    return LoRAManifold(
        task_order=list(task_order),
        use_pca=True,
        original_dim=int(original_dim),
        interface_dim=int(pca_dim),
        effective_rank=int(effective_rank),
        mean=mean.to(torch.float32),
        basis=basis.to(torch.float32),
        explained_variance=explained_variance.to(torch.float32),
        anchor_matrix=anchor_matrix.to(torch.float32),
    )


def project_flat_vector(vector: torch.Tensor, manifold: LoRAManifold) -> torch.Tensor:
    flat = vector.detach().to(device=manifold.mean.device, dtype=torch.float32).reshape(-1)
    if int(flat.numel()) != manifold.original_dim:
        raise ValueError(f"Vector dim mismatch: {flat.numel()} vs {manifold.original_dim}")

    if not manifold.use_pca:
        return flat

    if manifold.effective_rank == 0:
        return torch.zeros(manifold.interface_dim, dtype=torch.float32, device=manifold.mean.device)

    centered = flat - manifold.mean
    projected = centered @ manifold.basis.transpose(0, 1)
    return _pad_to_interface_dim(projected.unsqueeze(0), manifold.interface_dim).squeeze(0)


def lift_manifold_point(point: torch.Tensor, manifold: LoRAManifold) -> torch.Tensor:
    coords = point.detach().to(device=manifold.mean.device, dtype=torch.float32).reshape(-1)
    if int(coords.numel()) != manifold.interface_dim:
        raise ValueError(f"Point dim mismatch: {coords.numel()} vs {manifold.interface_dim}")

    if not manifold.use_pca:
        return coords

    if manifold.effective_rank == 0:
        return manifold.mean.clone()

    used = coords[: manifold.effective_rank]
    reconstructed = manifold.mean + used @ manifold.basis
    return reconstructed.to(torch.float32)

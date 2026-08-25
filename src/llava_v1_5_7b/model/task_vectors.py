from __future__ import annotations

import os
from dataclasses import dataclass
from glob import glob
from typing import Any, Dict, List, Optional

import torch

from .tasks import task_vector_name_candidates
from ..tools.io import resolve_path_from_dir_or_project, resolve_torch_device, safe_torch_load


def _project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


@dataclass
class TaskVectorBank:
    task_order: List[str]
    paths: Dict[str, str]
    raw_matrix: torch.Tensor

    def to_state(self) -> Dict[str, Any]:
        return {
            "task_order": list(self.task_order),
            "paths": dict(self.paths),
            "raw_matrix": self.raw_matrix.detach().cpu(),
        }

    @classmethod
    def from_state(cls, state: Dict[str, Any]) -> "TaskVectorBank":
        return cls(
            task_order=list(state["task_order"]),
            paths=dict(state["paths"]),
            raw_matrix=state["raw_matrix"].detach().cpu(),
        )


def resolve_task_vector_path(
    task_vectors_dir: str,
    task_name: str,
    merge_mnli_splits: bool = False,
    lora_rank: Optional[int] = None,
    task_vector_file_map: Optional[Dict[str, str]] = None,
) -> str:
    candidates = task_vector_name_candidates(task_name, merge_mnli_splits=merge_mnli_splits)

    if task_vector_file_map:
        project_root = _project_root()
        for candidate in candidates:
            mapped = task_vector_file_map.get(candidate)
            if not mapped:
                continue
            resolved_mapped = resolve_path_from_dir_or_project(
                str(mapped),
                base_dir=task_vectors_dir,
                project_root=project_root,
            )
            if os.path.isfile(resolved_mapped):
                return os.path.abspath(resolved_mapped)

    patterns: List[str] = []
    for candidate in candidates:
        patterns.append(os.path.join(task_vectors_dir, f"{candidate}_hidden_state.pth"))
        patterns.append(os.path.join(task_vectors_dir, candidate, "hidden_state.pth"))
        patterns.append(os.path.join(task_vectors_dir, f"{candidate}_vector_avg", "hidden_state.pth"))
        if lora_rank is not None:
            patterns.append(
                os.path.join(task_vectors_dir, f"{candidate}_vector_avg", f"lora_r={lora_rank}", "hidden_state.pth")
            )
            patterns.append(
                os.path.join(task_vectors_dir, candidate, f"lora_r={lora_rank}", "hidden_state.pth")
            )

    for path in patterns:
        if os.path.isfile(path):
            return os.path.abspath(path)

    recursive_patterns: List[str] = []
    for candidate in candidates:
        recursive_patterns.append(os.path.join(task_vectors_dir, "**", f"{candidate}_hidden_state.pth"))
        recursive_patterns.append(os.path.join(task_vectors_dir, "**", f"{candidate}_vector_avg", "**", "hidden_state.pth"))
        recursive_patterns.append(os.path.join(task_vectors_dir, "**", candidate, "**", "hidden_state.pth"))

    for pattern in recursive_patterns:
        matches = sorted(glob(pattern, recursive=True))
        if matches:
            return os.path.abspath(matches[0])

    raise FileNotFoundError(
        f"Could not find task vector for {task_name} in {task_vectors_dir}. "
        f"Tried candidates {candidates}"
    )


def load_task_vector_bank(
    task_order: List[str],
    task_vectors_dir: str,
    merge_mnli_splits: bool = False,
    lora_rank: Optional[int] = None,
    task_vector_file_map: Optional[Dict[str, str]] = None,
    device: Optional[Any] = None,
) -> TaskVectorBank:
    vectors: List[torch.Tensor] = []
    paths: Dict[str, str] = {}
    dim = None
    resolved_device = resolve_torch_device(device) if device is not None else torch.device("cpu")

    for task_name in task_order:
        path = resolve_task_vector_path(
            task_vectors_dir=task_vectors_dir,
            task_name=task_name,
            merge_mnli_splits=merge_mnli_splits,
            lora_rank=lora_rank,
            task_vector_file_map=task_vector_file_map,
        )
        tensor = safe_torch_load(path, map_location=resolved_device)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Task vector file did not contain a tensor: {path}")
        tensor = tensor.detach().to(device=resolved_device, dtype=torch.float32).reshape(-1)
        if dim is None:
            dim = int(tensor.numel())
        elif dim != int(tensor.numel()):
            raise ValueError(f"Task vector dim mismatch for {task_name}: {tensor.numel()} vs {dim}")
        vectors.append(tensor)
        paths[task_name] = path

    if not vectors:
        raise ValueError("No task vectors were loaded.")

    return TaskVectorBank(
        task_order=list(task_order),
        paths=paths,
        raw_matrix=torch.stack(vectors, dim=0),
    )

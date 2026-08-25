from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch

from .adapters import AdapterBank, AdapterRecord, build_adapter_bank, load_adapter_records
from .local_simplex import LocalSimplexArtifacts, build_local_simplex_artifacts
from .manifold import LoRAManifold, build_lora_manifold
from .prior_generate import ensure_task_vectors
from .projection import TaskVectorProjection, build_task_vector_projection
from .task_vectors import TaskVectorBank, load_task_vector_bank
from .tasks import infer_available_tasks, resolve_task_list
from ..tools.io import (
    ensure_dir,
    nested_config_diff,
    now_timestamp,
    resolve_path_from_dir_or_project,
    resolve_project_path,
    resolve_torch_device,
    save_json,
)


@dataclass
class OfflineArtifacts:
    format_version: str
    created_at: str
    config: Dict[str, Any]
    adapter_bank: AdapterBank
    manifold: LoRAManifold
    task_vectors: TaskVectorBank
    task_vector_projection: TaskVectorProjection
    local_simplex: LocalSimplexArtifacts

    def to_state(self) -> Dict[str, Any]:
        return {
            "format_version": self.format_version,
            "created_at": self.created_at,
            "config": self.config,
            "adapter_bank": self.adapter_bank.to_state(),
            "manifold": self.manifold.to_state(),
            "task_vectors": self.task_vectors.to_state(),
            "task_vector_projection": self.task_vector_projection.to_state(),
            "local_simplex": self.local_simplex.to_state(),
        }

    @classmethod
    def from_state(cls, state: Dict[str, Any]) -> "OfflineArtifacts":
        return cls(
            format_version=str(state["format_version"]),
            created_at=str(state["created_at"]),
            config=dict(state["config"]),
            adapter_bank=AdapterBank.from_state(state["adapter_bank"]),
            manifold=LoRAManifold.from_state(state["manifold"]),
            task_vectors=TaskVectorBank.from_state(state["task_vectors"]),
            task_vector_projection=TaskVectorProjection.from_state(state["task_vector_projection"]),
            local_simplex=LocalSimplexArtifacts.from_state(state["local_simplex"]),
        )


def _project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def resolve_artifacts_dir(config: Dict[str, Any]) -> str:
    project_root = _project_root()
    paths_cfg = config.get("paths", {})
    return resolve_project_path(str(paths_cfg.get("artifacts_dir", "artifacts")), project_root)


def resolve_offline_artifacts_path(config: Dict[str, Any]) -> str:
    project_root = _project_root()
    paths_cfg = config.get("paths", {})
    explicit = paths_cfg.get("offline_artifacts_path")
    artifacts_dir = resolve_artifacts_dir(config)
    if explicit:
        return resolve_path_from_dir_or_project(str(explicit), base_dir=artifacts_dir, project_root=project_root)
    return os.path.join(artifacts_dir, "offline_artifacts.pt")


def resolve_runtime_output_root(config: Dict[str, Any]) -> str:
    project_root = _project_root()
    paths_cfg = config.get("paths", {})
    explicit = paths_cfg.get("runtime_output_dir")
    if explicit:
        return resolve_project_path(str(explicit), project_root)
    experiment_name = str(config.get("experiment", {}).get("name") or "").strip()
    if experiment_name:
        return os.path.join(project_root, "results", experiment_name)
    return os.path.join(project_root, "results")


def _resolved_task_vector_file_map(config: Dict[str, Any]) -> Dict[str, str]:
    project_root = _project_root()
    paths_cfg = dict(config.get("paths", {}) or {})
    task_vectors_dir = resolve_project_path(str(paths_cfg.get("task_vectors_dir", "task_vectors")), project_root)
    return {
        str(task_name): resolve_path_from_dir_or_project(
            str(path),
            base_dir=task_vectors_dir,
            project_root=project_root,
        )
        for task_name, path in dict(paths_cfg.get("task_vector_file_map") or {}).items()
        if path
    }


def _resolve_offline_build_device(config: Dict[str, Any]) -> torch.device:
    runtime_cfg = dict(config.get("runtime", {}) or {})
    generation_cfg = dict(config.get("task_vector_generation", {}) or {})
    requested = runtime_cfg.get("device") or generation_cfg.get("device") or "cuda"
    return resolve_torch_device(requested)


def build_offline_config_snapshot(config: Dict[str, Any]) -> Dict[str, Any]:
    project_root = _project_root()
    paths_cfg = dict(config.get("paths", {}) or {})
    runtime_cfg = dict(config.get("runtime", {}) or {})
    representation_cfg = dict(config.get("representation", {}) or {})
    local_simplex_cfg = dict(config.get("local_simplex", {}) or {})
    resolved_base_model_path = None
    for key in ("deepseek_model_path", "base_model_path", "qwen_model_path"):
        if paths_cfg.get(key):
            resolved_base_model_path = resolve_project_path(str(paths_cfg[key]), project_root)
            break

    return {
        "experiment": {
            "name": config.get("experiment", {}).get("name"),
            "description": config.get("experiment", {}).get("description"),
        },
        "paths": {
            "checkpoints_root": resolve_project_path(str(paths_cfg.get("checkpoints_root", "checkpoints")), project_root),
            "task_vectors_dir": resolve_project_path(str(paths_cfg.get("task_vectors_dir", "task_vectors")), project_root),
            "task_config_dir": resolve_project_path(str(paths_cfg.get("task_config_dir", "configs/tasks")), project_root),
            "artifacts_dir": resolve_artifacts_dir(config),
            "offline_artifacts_path": resolve_offline_artifacts_path(config),
            "glue_data_root": resolve_project_path(str(paths_cfg["glue_data_root"]), project_root)
            if paths_cfg.get("glue_data_root")
            else None,
            "base_model_path": resolved_base_model_path,
            "deepseek_model_path": resolve_project_path(str(paths_cfg["deepseek_model_path"]), project_root)
            if paths_cfg.get("deepseek_model_path")
            else None,
            "qwen_model_path": resolve_project_path(str(paths_cfg["qwen_model_path"]), project_root)
            if paths_cfg.get("qwen_model_path")
            else None,
            "task_vector_file_map": _resolved_task_vector_file_map(config),
        },
        "adapter_bank": dict(config.get("adapter_bank", {}) or {}),
        "representation": {
            "use_lora_pca": bool(representation_cfg.get("use_lora_pca", True)),
            "lora_anchor_dim": int(representation_cfg.get("lora_anchor_dim", 32)),
            "use_task_vector_proj": bool(representation_cfg.get("use_task_vector_proj", False)),
            "task_vector_proj_dim": int(representation_cfg.get("task_vector_proj_dim", 256)),
        },
        "task_vector_generation": dict(config.get("task_vector_generation", {}) or {}),
        "local_simplex": {
            "similarity_metric": str(local_simplex_cfg.get("similarity_metric", "cosine")),
            "local_neighbor_k": int(local_simplex_cfg.get("local_neighbor_k", 2)),
            "target_prior_mass": float(local_simplex_cfg.get("target_prior_mass", 0.75)),
            "neighbor_temperature": float(local_simplex_cfg.get("neighbor_temperature", 0.35)),
            "covariance_eps": float(local_simplex_cfg.get("covariance_eps", 1.0e-3)),
        },
        "runtime_defaults": {
            "device": runtime_cfg.get("device"),
            "prefer_official_dataset": runtime_cfg.get("prefer_official_dataset"),
            "resolved_offline_build_device": str(_resolve_offline_build_device(config)),
        },
    }


def diff_offline_config(config: Dict[str, Any], artifacts: "OfflineArtifacts") -> List[str]:
    current_snapshot = build_offline_config_snapshot(config)
    artifact_snapshot = build_offline_config_snapshot(artifacts.config)
    return nested_config_diff(artifact_snapshot, current_snapshot)


def _validate_adapter_compatibility(records: List[AdapterRecord]) -> None:
    if not records:
        raise ValueError("No adapter records to validate.")

    reference = records[0]
    ref_cfg = reference.adapter_config
    ref_base = ref_cfg.get("base_model_name_or_path")
    ref_rank = ref_cfg.get("r")
    ref_alpha = ref_cfg.get("lora_alpha")
    ref_targets = sorted(ref_cfg.get("target_modules") or [])
    ref_keys = sorted(reference.combinable_state.keys())
    ref_shapes = {key: tuple(value.shape) for key, value in reference.combinable_state.items()}

    for record in records[1:]:
        cfg = record.adapter_config
        if cfg.get("base_model_name_or_path") != ref_base:
            raise ValueError(
                f"Backbone mismatch: {record.task_name} uses {cfg.get('base_model_name_or_path')} vs {ref_base}"
            )
        if cfg.get("r") != ref_rank:
            raise ValueError(f"LoRA rank mismatch: {record.task_name} uses {cfg.get('r')} vs {ref_rank}")
        if cfg.get("lora_alpha") != ref_alpha:
            raise ValueError(f"LoRA alpha mismatch: {record.task_name} uses {cfg.get('lora_alpha')} vs {ref_alpha}")
        if sorted(cfg.get("target_modules") or []) != ref_targets:
            raise ValueError(f"Target modules mismatch for task {record.task_name}")
        if sorted(record.combinable_state.keys()) != ref_keys:
            raise ValueError(f"Combinable state keys mismatch for task {record.task_name}")
        for key, value in record.combinable_state.items():
            if tuple(value.shape) != ref_shapes[key]:
                raise ValueError(f"Tensor shape mismatch for task {record.task_name} key {key}")


def _default_offline_artifact_path(config: Dict[str, Any]) -> str:
    return resolve_offline_artifacts_path(config)


def _build_summary(artifacts: OfflineArtifacts) -> Dict[str, Any]:
    experiment_cfg = dict(artifacts.config.get("experiment", {}) or {})
    local_sets = {
        task_name: [
            artifacts.local_simplex.task_order[int(index)]
            for index in artifacts.local_simplex.local_index_matrix[idx].tolist()
        ]
        for idx, task_name in enumerate(artifacts.local_simplex.task_order)
    }
    prior_weights = {
        task_name: {
            artifacts.local_simplex.task_order[int(index)]: float(weight)
            for index, weight in zip(
                artifacts.local_simplex.local_index_matrix[idx].tolist(),
                artifacts.local_simplex.prior_weight_matrix[idx].tolist(),
            )
        }
        for idx, task_name in enumerate(artifacts.local_simplex.task_order)
    }

    return {
        "format_version": artifacts.format_version,
        "created_at": artifacts.created_at,
        "build_device": str(artifacts.manifold.anchor_matrix.device),
        "experiment": {
            "name": experiment_cfg.get("name"),
            "description": experiment_cfg.get("description"),
        },
        "task_order": artifacts.adapter_bank.task_order,
        "num_tasks": len(artifacts.adapter_bank.task_order),
        "original_lora_dim": artifacts.manifold.original_dim,
        "anchor_dim": artifacts.manifold.interface_dim,
        "anchor_effective_rank": artifacts.manifold.effective_rank,
        "use_lora_pca": artifacts.manifold.use_pca,
        "task_vector_raw_dim": artifacts.task_vectors.raw_matrix.size(1),
        "task_vector_projected_dim": artifacts.task_vector_projection.projected_dim,
        "task_vector_projection_enabled": artifacts.task_vector_projection.use_projection,
        "task_vector_projection_rank": artifacts.task_vector_projection.effective_rank,
        "local_set_size": artifacts.local_simplex.local_set_size,
        "local_neighbor_k": artifacts.local_simplex.local_neighbor_k,
        "similarity_metric": artifacts.local_simplex.similarity_metric,
        "target_prior_mass": artifacts.local_simplex.target_prior_mass,
        "neighbor_temperature": artifacts.local_simplex.neighbor_temperature,
        "covariance_eps": artifacts.local_simplex.covariance_eps,
        "resolved_offline_config": build_offline_config_snapshot(artifacts.config),
        "checkpoint_dirs": artifacts.adapter_bank.checkpoint_dirs,
        "task_vector_paths": artifacts.task_vectors.paths,
        "local_sets": local_sets,
        "prior_weights": prior_weights,
    }


def save_offline_artifacts(artifacts: OfflineArtifacts, output_path: str) -> str:
    output_path = os.path.abspath(output_path)
    ensure_dir(os.path.dirname(output_path))
    torch.save(artifacts.to_state(), output_path)
    summary_path = os.path.splitext(output_path)[0] + "_summary.json"
    save_json(summary_path, _build_summary(artifacts))
    return output_path


def load_offline_artifacts(path: str) -> OfflineArtifacts:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(f"Offline artifact payload must be a dict: {path}")
    return OfflineArtifacts.from_state(payload)


def build_offline_artifacts(config: Dict[str, Any], output_path: Optional[str] = None) -> OfflineArtifacts:
    paths_cfg = dict(config.get("paths", {}) or {})
    adapter_cfg = dict(config.get("adapter_bank", {}) or {})
    representation_cfg = dict(config.get("representation", {}) or {})
    task_vector_generation_cfg = dict(config.get("task_vector_generation", {}) or {})
    local_simplex_cfg = dict(config.get("local_simplex", {}) or {})

    project_root = _project_root()
    checkpoints_root = resolve_project_path(str(paths_cfg.get("checkpoints_root", "checkpoints")), project_root)
    task_vectors_dir = resolve_project_path(str(paths_cfg.get("task_vectors_dir", "task_vectors")), project_root)
    build_device = _resolve_offline_build_device(config)
    merge_mnli_splits = False
    configured_tasks = adapter_cfg.get("tasks")
    raw_task_names = list(configured_tasks) if configured_tasks else infer_available_tasks(checkpoints_root)

    if bool(task_vector_generation_cfg.get("auto_generate_missing", False)):
        ensure_task_vectors(
            config=config,
            task_names=raw_task_names,
            overwrite=bool(task_vector_generation_cfg.get("overwrite", False)),
        )

    task_order = resolve_task_list(
        checkpoints_root=checkpoints_root,
        configured_tasks=configured_tasks,
        merge_mnli_splits=merge_mnli_splits,
    )

    records = load_adapter_records(
        checkpoints_root=checkpoints_root,
        task_names=task_order,
        merge_mnli_splits=merge_mnli_splits,
        selection_strategy="best_only",
        device=build_device,
    )
    _validate_adapter_compatibility(records)

    adapter_bank = build_adapter_bank(records)
    lora_anchor_dim = int(representation_cfg.get("lora_anchor_dim", 32))
    manifold = build_lora_manifold(
        task_order=adapter_bank.task_order,
        flat_matrix=adapter_bank.flat_matrix,
        use_pca=bool(representation_cfg.get("use_lora_pca", True)),
        pca_dim=lora_anchor_dim,
    )
    task_vectors = load_task_vector_bank(
        task_order=adapter_bank.task_order,
        task_vectors_dir=task_vectors_dir,
        merge_mnli_splits=merge_mnli_splits,
        lora_rank=int(records[0].adapter_config.get("r", 0)) if records else None,
        task_vector_file_map=dict(paths_cfg.get("task_vector_file_map") or {}),
        device=build_device,
    )
    task_vector_projection = build_task_vector_projection(
        task_order=adapter_bank.task_order,
        raw_matrix=task_vectors.raw_matrix,
        use_projection=bool(representation_cfg.get("use_task_vector_proj", False)),
        projected_dim=int(representation_cfg.get("task_vector_proj_dim", 256)),
    )
    local_simplex = build_local_simplex_artifacts(
        task_order=adapter_bank.task_order,
        anchor_matrix=manifold.anchor_matrix,
        task_vector_matrix=task_vector_projection.projected_matrix,
        similarity_metric=str(local_simplex_cfg.get("similarity_metric", "cosine")),
        local_neighbor_k=int(local_simplex_cfg.get("local_neighbor_k", 2)),
        target_prior_mass=float(local_simplex_cfg.get("target_prior_mass", 0.75)),
        neighbor_temperature=float(local_simplex_cfg.get("neighbor_temperature", 0.35)),
        covariance_eps=float(local_simplex_cfg.get("covariance_eps", 1.0e-3)),
    )

    artifacts = OfflineArtifacts(
        format_version="tector_v4_multi_objective_stable_tta",
        created_at=now_timestamp(),
        config=config,
        adapter_bank=adapter_bank,
        manifold=manifold,
        task_vectors=task_vectors,
        task_vector_projection=task_vector_projection,
        local_simplex=local_simplex,
    )

    final_output_path = output_path or _default_offline_artifact_path(config)
    save_offline_artifacts(artifacts, final_output_path)
    return artifacts

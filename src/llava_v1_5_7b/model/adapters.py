from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from .tasks import canonical_bank_task_name, normalize_task_name, task_output_dir
from ..tools.io import load_json, resolve_torch_device, safe_torch_load


LORA_KEY_MARKERS: Tuple[str, ...] = (
    "lora_A",
    "lora_B",
    "lora_embedding_A",
    "lora_embedding_B",
    "lora_magnitude_vector",
)


def _torch_dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).replace("torch.", "")


def _resolve_dtype(dtype_name: str) -> torch.dtype:
    if not hasattr(torch, dtype_name):
        raise ValueError(f"Unsupported torch dtype name: {dtype_name}")
    return getattr(torch, dtype_name)


@dataclass
class FlattenTemplate:
    ordered_keys: List[str]
    shapes: Dict[str, Tuple[int, ...]]
    lengths: Dict[str, int]
    offsets: Dict[str, Tuple[int, int]]
    dtypes: Dict[str, str]
    total_dim: int

    def to_state(self) -> Dict[str, Any]:
        return {
            "ordered_keys": list(self.ordered_keys),
            "shapes": {key: list(value) for key, value in self.shapes.items()},
            "lengths": dict(self.lengths),
            "offsets": {key: list(value) for key, value in self.offsets.items()},
            "dtypes": dict(self.dtypes),
            "total_dim": int(self.total_dim),
        }

    @classmethod
    def from_state(cls, state: Dict[str, Any]) -> "FlattenTemplate":
        return cls(
            ordered_keys=list(state["ordered_keys"]),
            shapes={key: tuple(value) for key, value in state["shapes"].items()},
            lengths={key: int(value) for key, value in state["lengths"].items()},
            offsets={key: (int(value[0]), int(value[1])) for key, value in state["offsets"].items()},
            dtypes={key: str(value) for key, value in state["dtypes"].items()},
            total_dim=int(state["total_dim"]),
        )


@dataclass
class AdapterRecord:
    task_name: str
    source_task_name: str
    checkpoint_dir: str
    adapter_config: Dict[str, Any]
    combinable_state: Dict[str, torch.Tensor]
    preserved_state: Dict[str, torch.Tensor]
    metadata: Dict[str, Any]


@dataclass
class AdapterBank:
    task_order: List[str]
    checkpoint_dirs: Dict[str, str]
    adapter_configs: Dict[str, Dict[str, Any]]
    metadata: Dict[str, Dict[str, Any]]
    flat_matrix: torch.Tensor
    template: FlattenTemplate

    def to_state(self) -> Dict[str, Any]:
        return {
            "task_order": list(self.task_order),
            "checkpoint_dirs": dict(self.checkpoint_dirs),
            "adapter_configs": self.adapter_configs,
            "metadata": self.metadata,
            "flat_matrix": self.flat_matrix.detach().cpu(),
            "template": self.template.to_state(),
        }

    @classmethod
    def from_state(cls, state: Dict[str, Any]) -> "AdapterBank":
        return cls(
            task_order=list(state["task_order"]),
            checkpoint_dirs=dict(state["checkpoint_dirs"]),
            adapter_configs=dict(state["adapter_configs"]),
            metadata=dict(state["metadata"]),
            flat_matrix=state["flat_matrix"].detach().cpu(),
            template=FlattenTemplate.from_state(state["template"]),
        )


def is_combinable_lora_key(key: str) -> bool:
    return any(marker in key for marker in LORA_KEY_MARKERS)


def split_state_dict(state_dict: Dict[str, torch.Tensor]) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    combinable: Dict[str, torch.Tensor] = {}
    preserved: Dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if not isinstance(value, torch.Tensor):
            continue
        if is_combinable_lora_key(key):
            combinable[key] = value.detach()
        else:
            preserved[key] = value.detach()
    if not combinable:
        raise ValueError("No combinable LoRA keys were found in adapter state_dict.")
    return combinable, preserved


def load_adapter_state_dict(checkpoint_dir: str, device: Optional[Any] = None) -> Dict[str, torch.Tensor]:
    resolved_device = resolve_torch_device(device) if device is not None else torch.device("cpu")
    safetensors_path = os.path.join(checkpoint_dir, "adapter_model.safetensors")
    bin_path = os.path.join(checkpoint_dir, "adapter_model.bin")

    if os.path.isfile(safetensors_path):
        try:
            from safetensors.torch import load_file  # type: ignore
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "safetensors is required to load adapter_model.safetensors in this environment."
            ) from exc
        state = load_file(safetensors_path, device=str(resolved_device))
        return {key: value.detach().to(device=resolved_device) for key, value in state.items()}

    if os.path.isfile(bin_path):
        state = safe_torch_load(bin_path, map_location=resolved_device)
        if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        if not isinstance(state, dict):
            raise TypeError(f"adapter_model.bin did not contain a state dict: {bin_path}")
        return {
            key: value.detach().to(device=resolved_device)
            for key, value in state.items()
            if isinstance(value, torch.Tensor)
        }

    raise FileNotFoundError(f"Could not find adapter_model.safetensors or adapter_model.bin in {checkpoint_dir}")


def _is_valid_checkpoint_dir(path: str) -> bool:
    return (
        os.path.isdir(path)
        and os.path.isfile(os.path.join(path, "adapter_config.json"))
        and (
            os.path.isfile(os.path.join(path, "adapter_model.safetensors"))
            or os.path.isfile(os.path.join(path, "adapter_model.bin"))
        )
    )


def _checkpoint_step(path: str) -> int:
    name = os.path.basename(path.rstrip("\\/"))
    if not name.startswith("checkpoint-"):
        return -1
    try:
        return int(name.split("-", 1)[1])
    except ValueError:
        return -1


def _cross_platform_leaf_name(raw_path: str) -> str:
    normalized = str(raw_path).rstrip("\\/")
    if not normalized:
        return ""
    return normalized.replace("\\", "/").split("/")[-1]


def _resolve_checkpoint_reference(task_dir: str, reference: str) -> Optional[str]:
    normalized_reference = str(reference).rstrip("\\/")
    if not normalized_reference:
        return None

    direct_candidate = normalized_reference
    if _is_valid_checkpoint_dir(direct_candidate):
        return direct_candidate

    leaf_name = _cross_platform_leaf_name(normalized_reference)
    if not leaf_name:
        return None
    joined_candidate = os.path.join(task_dir, leaf_name)
    return joined_candidate if _is_valid_checkpoint_dir(joined_candidate) else None


def _resolve_best_checkpoint_from_topk(task_dir: str) -> Optional[str]:
    topk_path = os.path.join(task_dir, "top_checkpoints.json")
    if not os.path.isfile(topk_path):
        return None

    payload = load_json(topk_path)
    checkpoints = payload.get("checkpoints") or []
    if not checkpoints:
        return None

    first = checkpoints[0]
    explicit_checkpoint = str(first.get("checkpoint", "")).rstrip("\\/")
    if explicit_checkpoint:
        candidate = os.path.join(task_dir, explicit_checkpoint)
        if _is_valid_checkpoint_dir(candidate):
            return candidate

    raw_path = str(first.get("path", "")).rstrip("\\/")
    if raw_path:
        resolved = _resolve_checkpoint_reference(task_dir, raw_path)
        if resolved is not None:
            return resolved
    return None


def _resolve_best_checkpoint_from_trainer_state(task_dir: str) -> Optional[str]:
    trainer_state_path = os.path.join(task_dir, "trainer_state.json")
    if not os.path.isfile(trainer_state_path):
        return None

    payload = load_json(trainer_state_path)
    raw_path = str(payload.get("best_model_checkpoint", "")).rstrip("\\/")
    if not raw_path:
        return None
    return _resolve_checkpoint_reference(task_dir, raw_path)


def _list_valid_nested_checkpoints(task_dir: str) -> List[str]:
    checkpoint_dirs = [
        os.path.join(task_dir, name)
        for name in os.listdir(task_dir)
        if name.startswith("checkpoint-")
    ] if os.path.isdir(task_dir) else []
    checkpoint_dirs = [path for path in checkpoint_dirs if _is_valid_checkpoint_dir(path)]
    checkpoint_dirs.sort(key=_checkpoint_step)
    return checkpoint_dirs


def _resolve_best_checkpoint(task_dir: str) -> Optional[str]:
    topk_best = _resolve_best_checkpoint_from_topk(task_dir)
    if topk_best is not None:
        return topk_best

    trainer_state_best = _resolve_best_checkpoint_from_trainer_state(task_dir)
    if trainer_state_best is not None:
        return trainer_state_best

    checkpoint_dirs = _list_valid_nested_checkpoints(task_dir)
    if checkpoint_dirs:
        return checkpoint_dirs[-1]

    if _is_valid_checkpoint_dir(task_dir):
        return task_dir
    return None


def resolve_checkpoint_dir(task_dir: str, selection_strategy: str = "best_only") -> str:
    selection_strategy = str(selection_strategy).strip().lower()
    root_is_valid = _is_valid_checkpoint_dir(task_dir)

    if selection_strategy == "root_only":
        if not root_is_valid:
            raise FileNotFoundError(f"Root adapter checkpoint is missing in {task_dir}")
        return task_dir

    if selection_strategy in {"best_only", "root_or_best"}:
        best_dir = _resolve_best_checkpoint(task_dir)
        if selection_strategy == "best_only":
            if best_dir is None:
                raise FileNotFoundError(
                    f"Could not resolve a best checkpoint in {task_dir} from top_checkpoints.json, "
                    "trainer_state.json, nested checkpoint-* dirs, or a valid root adapter."
                )
            return best_dir
        if root_is_valid:
            return task_dir
        if best_dir is not None:
            return best_dir

    checkpoint_dirs = _list_valid_nested_checkpoints(task_dir)
    if checkpoint_dirs:
        return checkpoint_dirs[-1]

    if root_is_valid:
        return task_dir
    raise FileNotFoundError(f"Could not resolve a usable adapter checkpoint under {task_dir}")


def _candidate_source_tasks(bank_task_name: str, merge_mnli_splits: bool) -> List[str]:
    if merge_mnli_splits and normalize_task_name(bank_task_name) == "mnli":
        return ["mnli_m", "mnli_mm"]
    return [normalize_task_name(bank_task_name)]


def _extract_metadata(
    task_name: str,
    source_task_name: str,
    checkpoint_dir: str,
    adapter_config: Dict[str, Any],
    preserved_state: Dict[str, torch.Tensor],
) -> Dict[str, Any]:
    return {
        "task_name": task_name,
        "source_task_name": source_task_name,
        "checkpoint_dir": checkpoint_dir,
        "base_model_name_or_path": adapter_config.get("base_model_name_or_path"),
        "rank": adapter_config.get("r"),
        "alpha": adapter_config.get("lora_alpha"),
        "target_modules": list(adapter_config.get("target_modules") or []),
        "modules_to_save": list(adapter_config.get("modules_to_save") or []),
        "num_preserved_tensors": len(preserved_state),
    }


def build_flatten_template(state_dicts: Sequence[Dict[str, torch.Tensor]]) -> FlattenTemplate:
    if not state_dicts:
        raise ValueError("At least one state_dict is required to build a flatten template.")

    ordered_keys = sorted(state_dicts[0].keys())
    shapes: Dict[str, Tuple[int, ...]] = {}
    lengths: Dict[str, int] = {}
    offsets: Dict[str, Tuple[int, int]] = {}
    dtypes: Dict[str, str] = {}

    offset = 0
    for key in ordered_keys:
        tensor = state_dicts[0][key]
        shapes[key] = tuple(tensor.shape)
        lengths[key] = int(tensor.numel())
        offsets[key] = (offset, offset + lengths[key])
        dtypes[key] = _torch_dtype_name(tensor.dtype)
        offset += lengths[key]

    for state in state_dicts[1:]:
        current_keys = sorted(state.keys())
        if current_keys != ordered_keys:
            missing = sorted(set(ordered_keys) - set(current_keys))
            extra = sorted(set(current_keys) - set(ordered_keys))
            raise ValueError(f"State dict keys are inconsistent. missing={missing} extra={extra}")
        for key in ordered_keys:
            if tuple(state[key].shape) != shapes[key]:
                raise ValueError(
                    f"Tensor shape mismatch for key {key}: {tuple(state[key].shape)} vs {shapes[key]}"
                )

    return FlattenTemplate(
        ordered_keys=ordered_keys,
        shapes=shapes,
        lengths=lengths,
        offsets=offsets,
        dtypes=dtypes,
        total_dim=offset,
    )


def flatten_state_dict(
    state_dict: Dict[str, torch.Tensor],
    template: FlattenTemplate,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    parts: List[torch.Tensor] = []
    for key in template.ordered_keys:
        if key not in state_dict:
            raise KeyError(f"Missing key while flattening LoRA state: {key}")
        parts.append(state_dict[key].detach().to(dtype=output_dtype).reshape(-1))
    if not parts:
        raise ValueError("No tensors found to flatten.")
    return torch.cat(parts, dim=0)


def unflatten_vector(vector: torch.Tensor, template: FlattenTemplate) -> Dict[str, torch.Tensor]:
    flat = vector.detach().reshape(-1)
    device = flat.device
    if int(flat.numel()) != template.total_dim:
        raise ValueError(f"Unflatten vector dim mismatch: {flat.numel()} vs {template.total_dim}")

    state_dict: Dict[str, torch.Tensor] = {}
    for key in template.ordered_keys:
        start, end = template.offsets[key]
        dtype = _resolve_dtype(template.dtypes[key])
        state_dict[key] = flat[start:end].reshape(template.shapes[key]).to(device=device, dtype=dtype)
    return state_dict


def load_adapter_records(
    checkpoints_root: str,
    task_names: Iterable[str],
    merge_mnli_splits: bool = False,
    selection_strategy: str = "best_only",
    device: Optional[Any] = None,
) -> List[AdapterRecord]:
    records: List[AdapterRecord] = []

    for configured_task_name in task_names:
        bank_task_name = canonical_bank_task_name(configured_task_name, merge_mnli_splits=merge_mnli_splits)
        source_task_name = None
        source_task_dir = None

        for candidate_task_name in _candidate_source_tasks(bank_task_name, merge_mnli_splits=merge_mnli_splits):
            candidate_dir = task_output_dir(checkpoints_root, candidate_task_name)
            if os.path.isdir(candidate_dir):
                source_task_name = candidate_task_name
                source_task_dir = candidate_dir
                break

        if source_task_name is None or source_task_dir is None:
            raise FileNotFoundError(f"Could not locate checkpoint directory for task {configured_task_name}")

        checkpoint_dir = resolve_checkpoint_dir(source_task_dir, selection_strategy=selection_strategy)
        adapter_config = load_json(os.path.join(checkpoint_dir, "adapter_config.json"))
        full_state_dict = load_adapter_state_dict(checkpoint_dir, device=device)
        combinable_state, preserved_state = split_state_dict(full_state_dict)
        metadata = _extract_metadata(
            task_name=bank_task_name,
            source_task_name=source_task_name,
            checkpoint_dir=checkpoint_dir,
            adapter_config=adapter_config,
            preserved_state=preserved_state,
        )
        records.append(
            AdapterRecord(
                task_name=bank_task_name,
                source_task_name=source_task_name,
                checkpoint_dir=checkpoint_dir,
                adapter_config=adapter_config,
                combinable_state=combinable_state,
                preserved_state=preserved_state,
                metadata=metadata,
            )
        )

    return records


def build_adapter_bank(records: Sequence[AdapterRecord]) -> AdapterBank:
    if not records:
        raise ValueError("No adapter records were provided.")

    template = build_flatten_template([record.combinable_state for record in records])
    flat_rows = [flatten_state_dict(record.combinable_state, template) for record in records]
    flat_matrix = torch.stack(flat_rows, dim=0)

    return AdapterBank(
        task_order=[record.task_name for record in records],
        checkpoint_dirs={record.task_name: record.checkpoint_dir for record in records},
        adapter_configs={record.task_name: record.adapter_config for record in records},
        metadata={record.task_name: record.metadata for record in records},
        flat_matrix=flat_matrix,
        template=template,
    )

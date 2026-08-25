from __future__ import annotations

import copy
from contextlib import contextmanager, nullcontext
import os
import types
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .llava_eval.path_utils import resolve_image_path
from .llava_eval.postprocess import normalize_answer

from ..model.adapters import load_adapter_state_dict, split_state_dict
from ..model.local_simplex import (
    alpha_from_delta,
    kl_to_prior,
    local_barycenters,
    mahalanobis_to_target,
)
from ..model.metrics import entropy_from_probs, mean_pairwise_js_divergence, probs_from_logits
from ..model.pipeline import (
    OfflineArtifacts,
    build_offline_config_snapshot,
    diff_offline_config,
    load_offline_artifacts,
    resolve_offline_artifacts_path,
    resolve_runtime_output_root,
)
from ..model.tasks import (
    apply_task_config_defaults,
    canonical_bank_task_name,
    get_task_info,
    is_multi_choice_task,
    normalize_task_name,
    resolve_task_config_path,
)
from ..model.cmaes import CMAESResult, optimize_cmaes
from ..tools.io import (
    append_jsonl_existing_parent,
    ensure_dir,
    load_config_file,
    load_json,
    remove_file_if_exists,
    resolve_project_path,
    save_json_existing_parent,
    to_serializable,
)
from ..tools.llava_loading import build_llava_base_model_and_tokenizer, build_llava_inputs, load_llava_libs
from ..tools.peft_loading import load_peft_model_like_version5
from ..tools.torch_compat import ensure_peft_torch_dtype_compat
from .llava_metrics import evaluate_predictions

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None


_DROPOUT_TYPE_NAMES = (
    "Dropout",
    "Dropout1d",
    "Dropout2d",
    "Dropout3d",
    "AlphaDropout",
    "FeatureAlphaDropout",
)
_DROPOUT_TYPES = tuple(
    getattr(torch.nn, type_name)
    for type_name in _DROPOUT_TYPE_NAMES
    if hasattr(torch.nn, type_name)
)
LORA_STATE_KEY_PARTS = {
    "lora_A",
    "lora_B",
    "lora_embedding_A",
    "lora_embedding_B",
    "lora_magnitude_vector",
}


def _project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def _progress_iter(iterable, **kwargs):
    if tqdm is None:
        return iterable
    return tqdm(iterable, **kwargs)


def _base_model(model: Any) -> Any:
    if hasattr(model, "get_base_model"):
        try:
            return model.get_base_model()
        except Exception:
            pass
    return model


def _first_floating_dtype(module: Any) -> Any:
    for parameter in module.parameters():
        if parameter.is_floating_point():
            return parameter.dtype
    return None


def _autocast_context(device: Any, dtype: Any):
    if getattr(device, "type", str(device)) != "cuda" or dtype not in (torch.float16, torch.bfloat16):
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)


def _generation_config_targets(model: Any, base: Any) -> List[Any]:
    targets: List[Any] = []
    for candidate in (
        model,
        getattr(model, "base_model", None),
        getattr(getattr(model, "base_model", None), "model", None),
        base,
    ):
        if candidate is not None and candidate not in targets:
            cfg = getattr(candidate, "generation_config", None)
            if cfg is not None:
                targets.append(candidate)
    return targets


def _disable_builtin_eos(model: Any, base: Any, pad_token_id: Optional[int]) -> List[Tuple[Any, Any, Any]]:
    originals: List[Tuple[Any, Any, Any]] = []
    for target in _generation_config_targets(model, base):
        cfg = getattr(target, "generation_config", None)
        originals.append((cfg, getattr(cfg, "eos_token_id", None), getattr(cfg, "pad_token_id", None)))
        cfg.eos_token_id = None
        if pad_token_id is not None:
            cfg.pad_token_id = pad_token_id
    return originals


def _restore_generation_configs(originals: List[Tuple[Any, Any, Any]]) -> None:
    for cfg, eos_token_id, pad_token_id in originals:
        cfg.eos_token_id = eos_token_id
        cfg.pad_token_id = pad_token_id


def _resolve_torch_dtype(dtype_name: str) -> Any:
    normalized = str(dtype_name or "auto").strip().lower()
    if normalized in {"", "auto"}:
        return "auto"
    if not hasattr(torch, normalized):
        raise ValueError(f"Unsupported torch dtype: {dtype_name}")
    return getattr(torch, normalized)


def _container_get(container: Any, key: str) -> Any:
    if container is None:
        return None
    if hasattr(container, "get"):
        try:
            value = container.get(key)
        except Exception:
            value = None
        if value is not None:
            return value
    try:
        return container[key]
    except Exception:
        return None


def _candidate_model_tensor_keys(template_key: str, adapter_name: str) -> List[str]:
    candidates = [template_key]
    parts = template_key.split(".")
    for idx, part in enumerate(parts):
        if part not in LORA_STATE_KEY_PARTS:
            continue
        if idx + 1 < len(parts) and parts[idx + 1] == adapter_name:
            break
        candidates.append(".".join(parts[: idx + 1] + [adapter_name] + parts[idx + 1 :]))
        break
    deduped: List[str] = []
    seen = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        deduped.append(candidate)
    return deduped


def _resolve_adapter_scaling(module: torch.nn.Module, adapter_name: str) -> float:
    scaling = getattr(module, "scaling", None)
    if scaling is None:
        return 1.0
    if isinstance(scaling, dict):
        return float(scaling.get(adapter_name, 1.0))
    try:
        return float(scaling[adapter_name])
    except Exception:
        try:
            return float(scaling)
        except Exception:
            return 1.0


def _mad_scale(values: torch.Tensor) -> float:
    tensor = values.detach().to(dtype=torch.float32).reshape(-1)
    if int(tensor.numel()) <= 1:
        return 0.0
    median = torch.median(tensor)
    mad = torch.median(torch.abs(tensor - median))
    return float((1.4826 * mad).item())


def _std_scale(values: torch.Tensor) -> float:
    tensor = values.detach().to(dtype=torch.float32).reshape(-1)
    if int(tensor.numel()) <= 1:
        return 0.0
    return float(torch.std(tensor, unbiased=False).item())


def _resolve_scale_from_values(values: torch.Tensor, *, mode: str, min_scale: float) -> float:
    normalized_mode = str(mode).strip().lower()
    if normalized_mode == "batch_mad":
        scale = _mad_scale(values)
    elif normalized_mode == "batch_std":
        scale = _std_scale(values)
    elif normalized_mode == "baseline_abs":
        baseline_value = float(values.reshape(-1)[0].item()) if int(values.numel()) > 0 else 0.0
        scale = abs(baseline_value)
    else:
        scale = max(_mad_scale(values), _std_scale(values))
    return max(float(scale), float(min_scale))


def _merge_online_task_overrides(online_cfg: Dict[str, Any], task_name: str) -> Dict[str, Any]:
    merged = dict(online_cfg or {})
    overrides_map = dict(merged.get("task_overrides", {}) or {})
    task_override = dict(overrides_map.get(normalize_task_name(task_name), {}) or {})
    merged.update(task_override)
    merged["task_overrides"] = overrides_map
    return merged


def _repeat_model_inputs(encoded: Dict[str, torch.Tensor], batch_size: int) -> Dict[str, torch.Tensor]:
    if batch_size <= 1:
        return dict(encoded)

    batch_first_keys = {
        "input_ids",
        "attention_mask",
        "labels",
        "token_type_ids",
    }
    vision_concat_keys = {
        "pixel_values",
        "pixel_values_videos",
        "image_grid_thw",
        "video_grid_thw",
    }
    sequence_concat_keys = {"second_per_grid_ts"}
    repeated: Dict[str, torch.Tensor] = {}
    for key, value in encoded.items():
        if not torch.is_tensor(value):
            if key == "image_sizes" and isinstance(value, (list, tuple)):
                repeated[key] = list(value) * batch_size
                continue
            if key in sequence_concat_keys and isinstance(value, (list, tuple)):
                repeated[key] = list(value) * batch_size
                continue
            repeated[key] = value
            continue
        if value.ndim == 0:
            repeated[key] = value
            continue
        if key in batch_first_keys:
            if int(value.size(0)) == batch_size:
                repeated[key] = value
                continue
            if int(value.size(0)) != 1:
                raise ValueError(
                    f"Cannot repeat batch-first tensor {key} with shape {tuple(value.shape)} to batch {batch_size}"
                )
            repeated[key] = value.repeat(batch_size, *([1] * (value.ndim - 1)))
            continue
        if key == "position_ids":
            if value.ndim < 2:
                raise ValueError(f"Unexpected position_ids shape: {tuple(value.shape)}")
            if int(value.size(1)) == batch_size:
                repeated[key] = value
                continue
            if int(value.size(1)) != 1:
                raise ValueError(
                    f"Cannot repeat position_ids tensor with shape {tuple(value.shape)} to batch {batch_size}"
                )
            repeated[key] = value.repeat(1, batch_size, *([1] * (value.ndim - 2)))
            continue
        if key in vision_concat_keys:
            repeated[key] = torch.cat([value] * batch_size, dim=0)
            continue
        if key in sequence_concat_keys:
            repeated[key] = torch.cat([value.reshape(-1)] * batch_size, dim=0)
            continue
        if int(value.size(0)) == batch_size:
            repeated[key] = value
            continue
        if int(value.size(0)) != 1:
            raise ValueError(f"Cannot repeat input tensor {key} with shape {tuple(value.shape)} to batch {batch_size}")
        repeated[key] = value.repeat(batch_size, *([1] * (value.ndim - 1)))
    return repeated


def _read_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read().strip()
    if not text:
        return []
    if text.startswith("["):
        payload = load_json(path)
        if isinstance(payload, list):
            return payload
        raise TypeError(f"Expected list JSON in {path}")
    rows: List[Dict[str, Any]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            rows.append(load_json_from_text(stripped))
    return rows


def _resolve_record_image_path(
    *,
    record: Dict[str, Any],
    image_folder: str,
    task_config: Dict[str, Any],
    question_file: str,
) -> Optional[str]:
    image_field = record.get("image")
    if not image_field:
        return None

    data_cfg = dict(task_config.get("data", {}) or {})
    candidate_data_paths = [
        str(data_cfg.get("data_path") or ""),
        str(question_file or ""),
    ]
    last_error: Optional[Exception] = None
    for candidate_data_path in candidate_data_paths:
        try:
            return resolve_image_path(
                str(image_field),
                image_folder=image_folder,
                data_path=candidate_data_path or None,
            )
        except FileNotFoundError as exc:
            last_error = exc
            continue
    if last_error is not None:
        raise last_error
    return None


def load_json_from_text(text: str) -> Dict[str, Any]:
    import json

    return json.loads(text)


def _configure_processor_pixels(processor: Any, task_config: Dict[str, Any]) -> None:
    data_cfg = dict(task_config.get("data", {}) or {})
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is None:
        return
    if data_cfg.get("min_pixels") is not None and hasattr(image_processor, "min_pixels"):
        image_processor.min_pixels = int(data_cfg["min_pixels"])
    if data_cfg.get("max_pixels") is not None and hasattr(image_processor, "max_pixels"):
        image_processor.max_pixels = int(data_cfg["max_pixels"])


def _lazy_import_runtime_libs():
    ensure_peft_torch_dtype_compat()
    from peft import PeftConfig, PeftModel  # type: ignore

    return {
        "PeftConfig": PeftConfig,
        "PeftModel": PeftModel,
    }


@contextmanager
def _temporary_dropout_enabled(model: torch.nn.Module):
    states: List[Tuple[torch.nn.Module, bool]] = []
    for module in model.modules():
        if isinstance(module, _DROPOUT_TYPES):
            states.append((module, bool(module.training)))
            module.train(True)
    try:
        yield
    finally:
        for module, state in states:
            module.train(state)


@dataclass
class WeightedLoRABranch:
    adapter_name: str
    task_name: str
    a_module: torch.nn.Module
    b_module: torch.nn.Module
    dropout_module: Optional[torch.nn.Module]
    scaling: float


@dataclass
class WeightedLoRAModuleSlot:
    module_name: str
    module: torch.nn.Module
    branches: List[WeightedLoRABranch]


@dataclass
class PreparedSample:
    sample_id: str
    prompt: str
    image_path: Optional[str]
    raw_record: Dict[str, Any]
    label: Optional[Any]


@dataclass
class SearchEvaluation:
    delta: torch.Tensor
    alpha: torch.Tensor
    task_energy: float
    normalized_task_energy: float
    cons_energy: float
    prior_energy: float
    dist_energy: float
    prior_violation: float
    dist_violation: float
    cons_violation: float
    total_energy: float
    baseline_total_energy: float
    max_constraint_violation: float


@dataclass
class SampleSearchResult:
    sample_id: str
    label: Optional[Any]
    prediction: str
    best_energy: float
    bank_task_name: str
    search_attempted: bool
    search_accepted: bool
    used_prior_fallback: bool
    accepted_search: bool
    energy_improvement: float
    delta: List[float]
    weights: Dict[str, float]
    prior_weights: Dict[str, float]
    alpha_shift_l2: float
    anchor_shift_l2: float
    task_energy: float
    normalized_task_energy: float
    cons_energy: float
    prior_energy: float
    dist_energy: float
    cons_violation: float
    prior_violation: float
    dist_violation: float
    total_energy: float
    max_constraint_violation: float
    dominant_task: str
    dominant_weight: float
    metadata: Dict[str, Any]


class TargetTaskRuntime:
    def __init__(
        self,
        *,
        config: Dict[str, Any],
        artifacts: OfflineArtifacts,
        task_name: str,
    ) -> None:
        self.config = config
        self.artifacts = artifacts
        self.requested_task_name = normalize_task_name(task_name)
        self.bank_task_name = canonical_bank_task_name(self.requested_task_name)
        self.task_info = get_task_info(self.requested_task_name)
        self.task_config = self._load_task_config()
        self.runtime_cfg = dict(config.get("runtime", {}) or {})
        self.online_cfg = _merge_online_task_overrides(dict(config.get("online", {}) or {}), self.requested_task_name)
        self._libs = _lazy_import_runtime_libs()
        self.llava_libs = load_llava_libs()

        requested_device = str(self.runtime_cfg.get("device") or self.online_cfg.get("device") or "cuda")
        if requested_device.startswith("cuda") and torch.cuda.is_available():
            self.device = torch.device(requested_device)
        else:
            self.device = torch.device("cpu")

        self.stochastic_passes = max(1, int(self.online_cfg.get("stochastic_passes", 4)))
        self.entropy_temperature = float(self.online_cfg.get("entropy_temperature", 1.0))
        self.candidate_batch_size = max(1, int(self.online_cfg.get("candidate_batch_size", 4)))
        self.seed = int(self.online_cfg.get("seed", 42))
        self.max_samples_per_task = max(0, int(self.online_cfg.get("max_samples_per_task", 0)))
        self.acceptance_margin = float(self.online_cfg.get("acceptance_margin", 0.02))
        self.feasibility_threshold = float(self.online_cfg.get("feasibility_threshold", 0.0))
        self.normalization_scale_mode = str(self.online_cfg.get("normalization_scale_mode", "batch_mad_or_std"))
        self.normalization_min_scale = float(self.online_cfg.get("normalization_min_scale", 1.0e-4))
        self.prior_constraint_threshold = float(self.online_cfg.get("prior_constraint_threshold", 0.25))
        self.dist_constraint_threshold = float(self.online_cfg.get("dist_constraint_threshold", 8.0))
        self.cons_constraint_threshold = float(self.online_cfg.get("cons_constraint_threshold", 0.10))
        self.lagrange_prior = float(self.online_cfg.get("lagrange_prior", 0.60))
        self.lagrange_dist = float(self.online_cfg.get("lagrange_dist", 0.60))
        self.lagrange_cons = float(self.online_cfg.get("lagrange_cons", 0.40))
        self.penalty_rho = float(self.online_cfg.get("penalty_rho", 0.50))

        self.stage1_sigma = float(self.online_cfg.get("stage1_sigma", 0.50))
        self.stage1_popsize = max(1, int(self.online_cfg.get("stage1_popsize", 12)))
        self.stage1_max_steps = max(0, int(self.online_cfg.get("stage1_max_steps", 8)))
        self.stage1_early_stop_patience = max(0, int(self.online_cfg.get("stage1_early_stop_patience", 4)))
        self.stage1_early_stop_min_delta = float(self.online_cfg.get("stage1_early_stop_min_delta", 1.0e-4))
        self.stage2_sigma = float(self.online_cfg.get("stage2_sigma", 0.10))
        self.stage2_popsize = max(1, int(self.online_cfg.get("stage2_popsize", 6)))
        self.stage2_max_steps = max(0, int(self.online_cfg.get("stage2_max_steps", 4)))
        self.stage2_early_stop_patience = max(0, int(self.online_cfg.get("stage2_early_stop_patience", 2)))
        self.stage2_early_stop_min_delta = float(self.online_cfg.get("stage2_early_stop_min_delta", 1.0e-4))

        self.generate_temperature = float(self.online_cfg.get("generate_temperature", 0.0))
        self.generate_top_p = self.online_cfg.get("generate_top_p", None)
        self.generate_num_beams = max(1, int(self.online_cfg.get("generate_num_beams", 1)))

        self.local_task_names, self.local_prior_weights, self.local_anchor_matrix, self.target_anchor, self.local_precision_matrix = (
            self._resolve_local_simplex()
        )
        self.model, self.tokenizer, self.image_processor, self.adapter_name_map = self._build_model()
        self.choice_token_ids = self._resolve_choice_token_ids()
        self.weighted_lora_slots = self._build_weighted_lora_slots()
        self.active_candidate_weights: Optional[torch.Tensor] = None
        self.output_dir = ensure_dir(os.path.join(resolve_runtime_output_root(config), self.requested_task_name))

    def _load_task_config(self) -> Dict[str, Any]:
        return apply_task_config_defaults(
            task_name=self.requested_task_name,
            task_config=load_config_file(resolve_task_config_path(self.config, self.requested_task_name)),
            global_config=self.config,
        )

    def _resolve_local_simplex(self) -> Tuple[List[str], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        task_order = list(self.artifacts.local_simplex.task_order)
        task_index = task_order.index(self.bank_task_name)
        local_indices = self.artifacts.local_simplex.local_index_matrix[task_index]
        local_task_names = [task_order[int(index)] for index in local_indices.tolist()]
        prior_weights = self.artifacts.local_simplex.prior_weight_matrix[task_index].to(self.device, dtype=torch.float32)
        local_anchor_matrix = self.artifacts.manifold.anchor_matrix.index_select(0, local_indices).to(
            self.device, dtype=torch.float32
        )
        target_anchor = self.artifacts.manifold.anchor_matrix[task_index].to(self.device, dtype=torch.float32)
        precision_matrix = self.artifacts.local_simplex.local_precision_matrices[task_index].to(
            self.device, dtype=torch.float32
        )
        return local_task_names, prior_weights, local_anchor_matrix, target_anchor, precision_matrix

    def _adapter_alias(self, task_name: str, local_index: int) -> str:
        return f"local_{local_index}_{normalize_task_name(task_name)}"

    def _load_neighbor_adapter_lora_only(self, peft_model: Any, checkpoint_dir: str, adapter_alias: str) -> None:
        peft_config_loader = self._libs["PeftConfig"]
        add_adapter = getattr(peft_model, "add_adapter", None)
        if add_adapter is None:
            raise AttributeError("Loaded PEFT model does not expose add_adapter; cannot register local simplex neighbors.")

        adapter_config = peft_config_loader.from_pretrained(checkpoint_dir)
        if hasattr(adapter_config, "modules_to_save"):
            setattr(adapter_config, "modules_to_save", None)
        try:
            add_adapter(
                adapter_alias,
                adapter_config,
                low_cpu_mem_usage=False,
                autocast_adapter_dtype=False,
            )
        except TypeError:
            try:
                add_adapter(adapter_alias, adapter_config, low_cpu_mem_usage=False)
            except TypeError:
                add_adapter(adapter_alias, adapter_config)

        full_state_dict = load_adapter_state_dict(checkpoint_dir, device=self.device)
        lora_state_dict, _ = split_state_dict(full_state_dict)
        model_tensors = peft_model.state_dict(keep_vars=True)
        unresolved_keys: List[str] = []
        with torch.no_grad():
            for template_key, tensor in lora_state_dict.items():
                resolved_tensor = None
                for candidate_name in _candidate_model_tensor_keys(template_key, adapter_alias):
                    candidate_tensor = model_tensors.get(candidate_name)
                    if candidate_tensor is None:
                        continue
                    if tuple(candidate_tensor.shape) != tuple(tensor.shape):
                        continue
                    resolved_tensor = candidate_tensor
                    break
                if resolved_tensor is None:
                    unresolved_keys.append(template_key)
                    continue
                resolved_tensor.copy_(tensor.to(device=resolved_tensor.device, dtype=resolved_tensor.dtype))
        if unresolved_keys:
            preview = ", ".join(unresolved_keys[:5])
            raise KeyError(f"Neighbor adapter keys could not be resolved for {adapter_alias}: {preview}")

    def _build_model(self) -> Tuple[Any, Any, Any, Dict[str, str]]:
        model_cfg = dict(self.task_config.get("model", {}) or {})
        base_model_path = str(model_cfg.get("model_name_or_path") or "")
        if not base_model_path:
            raise ValueError(f"Task {self.requested_task_name} is missing model.model_name_or_path")
        attn_impl = str(self.runtime_cfg.get("attn_implementation", "sdpa"))
        torch_dtype = _resolve_torch_dtype(self.runtime_cfg.get("model_dtype", "float16"))
        adapter_name_map: Dict[str, str] = {}
        primary_task = self.local_task_names[0]
        primary_dir = self.artifacts.adapter_bank.checkpoint_dirs[primary_task]
        requested_primary_alias = self._adapter_alias(primary_task, 0)
        base_model, tokenizer, image_processor, _ = build_llava_base_model_and_tokenizer(
            base_model_path=base_model_path,
            adapter_reference_dir=primary_dir,
            device=self.device,
            torch_dtype=torch_dtype,
            attn_impl=attn_impl,
            non_lora_checkpoint_dir=primary_dir,
        )
        image_aspect_ratio = dict(self.task_config.get("data", {}) or {}).get("image_aspect_ratio")
        if image_aspect_ratio is not None:
            setattr(base_model.config, "image_aspect_ratio", image_aspect_ratio)
        peft_model, primary_alias = load_peft_model_like_version5(
            self._libs["PeftModel"],
            base_model,
            primary_dir,
            adapter_name=requested_primary_alias,
            is_trainable=False,
        )
        adapter_name_map[primary_task] = primary_alias

        for local_index, local_task_name in enumerate(self.local_task_names[1:], start=1):
            checkpoint_dir = self.artifacts.adapter_bank.checkpoint_dirs[local_task_name]
            adapter_alias = self._adapter_alias(local_task_name, local_index)
            self._load_neighbor_adapter_lora_only(peft_model, checkpoint_dir, adapter_alias)
            adapter_name_map[local_task_name] = adapter_alias

        if hasattr(peft_model, "set_adapter"):
            try:
                peft_model.set_adapter(primary_alias)
            except Exception:
                pass
        peft_model.to(self.device)
        peft_model.eval()
        return peft_model, tokenizer, image_processor, adapter_name_map

    def _resolve_choice_token_ids(self) -> Optional[torch.Tensor]:
        if not is_multi_choice_task(self.requested_task_name):
            return None
        token_ids: List[int] = []
        for option in ["A", "B", "C", "D", "E"]:
            pieces = self.tokenizer.encode(option, add_special_tokens=False)
            if len(pieces) != 1:
                return None
            token_ids.append(int(pieces[0]))
        return torch.tensor(token_ids, device=self.device, dtype=torch.long)

    def _patch_weighted_lora_forward(self, slot: WeightedLoRAModuleSlot) -> None:
        module = slot.module
        if getattr(module, "_local_simplex_forward_patched", False):
            return
        original_forward = module.forward
        runtime = self

        def patched_forward(module_self, x, *args, **kwargs):
            active_weights = runtime.active_candidate_weights
            if active_weights is None:
                return original_forward(x, *args, **kwargs)
            result = module_self.base_layer(x, *args, **kwargs)
            total_delta = None
            for branch_idx, branch in enumerate(slot.branches):
                x_branch = branch.dropout_module(x) if branch.dropout_module is not None else x
                a_weight = getattr(branch.a_module, "weight", None)
                if a_weight is not None and x_branch.dtype != a_weight.dtype:
                    x_branch = x_branch.to(dtype=a_weight.dtype)
                hidden = branch.a_module(x_branch)
                b_weight = getattr(branch.b_module, "weight", None)
                if b_weight is not None and hidden.dtype != b_weight.dtype:
                    hidden = hidden.to(dtype=b_weight.dtype)
                branch_delta = branch.b_module(hidden)
                if branch.scaling != 1.0:
                    branch_delta = branch_delta * branch.scaling
                branch_weights = active_weights[:, branch_idx].to(device=branch_delta.device, dtype=branch_delta.dtype)
                while branch_weights.ndim < branch_delta.ndim:
                    branch_weights = branch_weights.unsqueeze(-1)
                weighted_delta = branch_delta * branch_weights
                total_delta = weighted_delta if total_delta is None else total_delta + weighted_delta
            if total_delta is None:
                return result
            return result + total_delta.to(dtype=result.dtype)

        module.forward = types.MethodType(patched_forward, module)
        module._local_simplex_forward_patched = True

    def _build_weighted_lora_slots(self) -> List[WeightedLoRAModuleSlot]:
        slots: List[WeightedLoRAModuleSlot] = []
        for module_name, module in self.model.named_modules():
            if not module_name:
                continue
            base_layer = getattr(module, "base_layer", None)
            lora_a_container = getattr(module, "lora_A", None)
            lora_b_container = getattr(module, "lora_B", None)
            if base_layer is None or lora_a_container is None or lora_b_container is None:
                continue
            branches: List[WeightedLoRABranch] = []
            missing_branch = False
            for local_task_name in self.local_task_names:
                adapter_name = self.adapter_name_map[local_task_name]
                lora_a_module = _container_get(lora_a_container, adapter_name)
                lora_b_module = _container_get(lora_b_container, adapter_name)
                if lora_a_module is None or lora_b_module is None:
                    missing_branch = True
                    break
                dropout_module = _container_get(getattr(module, "lora_dropout", None), adapter_name)
                branches.append(
                    WeightedLoRABranch(
                        adapter_name=adapter_name,
                        task_name=local_task_name,
                        a_module=lora_a_module,
                        b_module=lora_b_module,
                        dropout_module=dropout_module,
                        scaling=_resolve_adapter_scaling(module, adapter_name),
                    )
                )
            if missing_branch or not branches:
                continue
            slot = WeightedLoRAModuleSlot(module_name=module_name, module=module, branches=branches)
            self._patch_weighted_lora_forward(slot)
            slots.append(slot)
        if not slots:
            raise RuntimeError("Unable to resolve exact local simplex LoRA branches for any module.")
        return slots

    @contextmanager
    def _active_weights(self, alpha: torch.Tensor):
        previous = self.active_candidate_weights
        self.active_candidate_weights = alpha.detach().to(self.device, dtype=torch.float32)
        try:
            yield
        finally:
            self.active_candidate_weights = previous

    def _build_inputs(self, sample: PreparedSample) -> Dict[str, torch.Tensor]:
        checkpoint_eval_cfg = dict(self.task_config.get("checkpoint_eval", {}) or {})
        conv_mode = str(checkpoint_eval_cfg.get("conv_mode") or "vicuna_v1")
        image_dtype = getattr(self.model, "dtype", torch.float16)
        if not isinstance(image_dtype, torch.dtype):
            image_dtype = torch.float16
        return build_llava_inputs(
            tokenizer=self.tokenizer,
            image_processor=self.image_processor,
            model_config=self.model.config,
            libs=self.llava_libs,
            question_text=sample.prompt,
            image_path=sample.image_path,
            conv_mode=conv_mode,
            device=self.device,
            image_dtype=image_dtype,
        )

    def _prepare_samples(self) -> List[PreparedSample]:
        checkpoint_eval_cfg = dict(self.task_config.get("checkpoint_eval", {}) or {})
        question_file = str(checkpoint_eval_cfg.get("question_file") or "")
        image_folder = str(checkpoint_eval_cfg.get("image_folder") or "")
        if not os.path.isfile(question_file):
            raise FileNotFoundError(f"Question file does not exist: {question_file}")
        records = _read_json_or_jsonl(question_file)
        samples: List[PreparedSample] = []
        for index, record in enumerate(records):
            image_path = _resolve_record_image_path(
                record=record,
                image_folder=image_folder,
                task_config=self.task_config,
                question_file=question_file,
            )
            sample_id = str(record.get("question_id", index))
            label = record.get("answer") or record.get("answer_bbox")
            samples.append(
                PreparedSample(
                    sample_id=sample_id,
                    prompt=str(record.get("text") or ""),
                    image_path=image_path,
                    raw_record=record,
                    label=label,
                )
            )
            if self.max_samples_per_task > 0 and len(samples) >= self.max_samples_per_task:
                break
        return samples

    def _extract_next_token_probs(
        self,
        encoded: Dict[str, torch.Tensor],
        alpha_batch: torch.Tensor,
        *,
        stochastic_passes: int,
    ) -> List[torch.Tensor]:
        repeated = _repeat_model_inputs(encoded, int(alpha_batch.size(0)))
        passes: List[torch.Tensor] = []
        context_manager = _temporary_dropout_enabled(self.model) if stochastic_passes > 1 else nullcontext()
        with context_manager:
            with torch.inference_mode():
                for _ in range(stochastic_passes):
                    with self._active_weights(alpha_batch):
                        outputs = self.model(**repeated, return_dict=True, use_cache=False)
                    logits = outputs.logits[:, -1, :]
                    if self.choice_token_ids is not None:
                        logits = logits.index_select(-1, self.choice_token_ids)
                    passes.append(probs_from_logits(logits, temperature=self.entropy_temperature))
        return passes

    def _evaluate_raw_energies(
        self,
        encoded: Dict[str, torch.Tensor],
        alpha_batch: torch.Tensor,
        *,
        stochastic_passes: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        resolved_passes = max(1, self.stochastic_passes if stochastic_passes is None else int(stochastic_passes))
        total_candidates = int(alpha_batch.size(0))
        chunk_size = max(1, min(self.candidate_batch_size, total_candidates))

        if chunk_size >= total_candidates:
            prob_samples = self._extract_next_token_probs(encoded, alpha_batch, stochastic_passes=resolved_passes)
            entropies = [entropy_from_probs(prob) for prob in prob_samples]
            task_energy = torch.stack(entropies, dim=0).mean(dim=0)
            cons_energy = (
                mean_pairwise_js_divergence(prob_samples)
                if len(prob_samples) > 1
                else task_energy.new_zeros(task_energy.size(0))
            )
            prior_energy = kl_to_prior(alpha_batch, self.local_prior_weights)
            barycenters = local_barycenters(alpha_batch, self.local_anchor_matrix)
            dist_energy = mahalanobis_to_target(barycenters, self.target_anchor, self.local_precision_matrix)
            return {
                "task_energy": task_energy,
                "cons_energy": cons_energy,
                "prior_energy": prior_energy,
                "dist_energy": dist_energy,
                "barycenters": barycenters,
            }

        task_chunks: List[torch.Tensor] = []
        cons_chunks: List[torch.Tensor] = []
        prior_chunks: List[torch.Tensor] = []
        dist_chunks: List[torch.Tensor] = []
        barycenter_chunks: List[torch.Tensor] = []

        for start in range(0, total_candidates, chunk_size):
            end = min(start + chunk_size, total_candidates)
            alpha_chunk = alpha_batch[start:end]
            prob_samples = self._extract_next_token_probs(encoded, alpha_chunk, stochastic_passes=resolved_passes)
            entropies = [entropy_from_probs(prob) for prob in prob_samples]
            task_chunks.append(torch.stack(entropies, dim=0).mean(dim=0))
            cons_chunks.append(
                mean_pairwise_js_divergence(prob_samples)
                if len(prob_samples) > 1
                else task_chunks[-1].new_zeros(task_chunks[-1].size(0))
            )
            prior_chunks.append(kl_to_prior(alpha_chunk, self.local_prior_weights))
            barycenter_chunk = local_barycenters(alpha_chunk, self.local_anchor_matrix)
            barycenter_chunks.append(barycenter_chunk)
            dist_chunks.append(
                mahalanobis_to_target(barycenter_chunk, self.target_anchor, self.local_precision_matrix)
            )

        return {
            "task_energy": torch.cat(task_chunks, dim=0),
            "cons_energy": torch.cat(cons_chunks, dim=0),
            "prior_energy": torch.cat(prior_chunks, dim=0),
            "dist_energy": torch.cat(dist_chunks, dim=0),
            "barycenters": torch.cat(barycenter_chunks, dim=0),
        }

    def _score_candidate_batch(
        self,
        encoded: Dict[str, torch.Tensor],
        deltas: torch.Tensor,
        baseline_raw: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, List[SearchEvaluation], SearchEvaluation]:
        if deltas.ndim == 1:
            deltas = deltas.unsqueeze(0)
        delta_batch = deltas.to(self.device, dtype=torch.float32)
        alpha_batch = alpha_from_delta(delta_batch, self.local_prior_weights)
        raw = self._evaluate_raw_energies(encoded, alpha_batch, stochastic_passes=self.stochastic_passes)

        if baseline_raw is None:
            zero_delta = torch.zeros(1, delta_batch.size(1), device=self.device, dtype=torch.float32)
            baseline_raw = self._evaluate_raw_energies(
                encoded,
                alpha_from_delta(zero_delta, self.local_prior_weights),
                stochastic_passes=self.stochastic_passes,
            )
        baseline_alpha = alpha_from_delta(
            torch.zeros(1, delta_batch.size(1), device=self.device, dtype=torch.float32),
            self.local_prior_weights,
        )[0]
        baseline_delta = torch.zeros(delta_batch.size(1), device=self.device, dtype=torch.float32)

        task_scale = _resolve_scale_from_values(
            torch.cat([baseline_raw["task_energy"].reshape(-1), raw["task_energy"].reshape(-1)], dim=0),
            mode=self.normalization_scale_mode,
            min_scale=self.normalization_min_scale,
        )
        prior_scale = _resolve_scale_from_values(
            torch.cat(
                [
                    raw["prior_energy"].reshape(-1),
                    torch.tensor([self.prior_constraint_threshold], device=self.device, dtype=torch.float32),
                ],
                dim=0,
            ),
            mode=self.normalization_scale_mode,
            min_scale=self.normalization_min_scale,
        )
        dist_scale = _resolve_scale_from_values(
            torch.cat(
                [
                    raw["dist_energy"].reshape(-1),
                    torch.tensor([self.dist_constraint_threshold], device=self.device, dtype=torch.float32),
                ],
                dim=0,
            ),
            mode=self.normalization_scale_mode,
            min_scale=self.normalization_min_scale,
        )
        cons_scale = _resolve_scale_from_values(
            torch.cat(
                [
                    raw["cons_energy"].reshape(-1),
                    torch.tensor([self.cons_constraint_threshold], device=self.device, dtype=torch.float32),
                ],
                dim=0,
            ),
            mode=self.normalization_scale_mode,
            min_scale=self.normalization_min_scale,
        )

        def _build_eval(
            *,
            index: int,
            delta_value: torch.Tensor,
            alpha_value: torch.Tensor,
            task_energy_value: torch.Tensor,
            cons_energy_value: torch.Tensor,
            prior_energy_value: torch.Tensor,
            dist_energy_value: torch.Tensor,
            baseline_task_energy_value: torch.Tensor,
        ) -> SearchEvaluation:
            normalized_task_energy = float(((task_energy_value - baseline_task_energy_value) / task_scale).item())
            prior_violation = float(((prior_energy_value - self.prior_constraint_threshold) / prior_scale).item())
            dist_violation = float(((dist_energy_value - self.dist_constraint_threshold) / dist_scale).item())
            cons_violation = float(((cons_energy_value - self.cons_constraint_threshold) / cons_scale).item())
            total_energy = normalized_task_energy
            for lagrange, violation in (
                (self.lagrange_prior, prior_violation),
                (self.lagrange_dist, dist_violation),
                (self.lagrange_cons, cons_violation),
            ):
                positive = max(0.0, violation)
                total_energy += lagrange * positive + 0.5 * self.penalty_rho * (positive ** 2)
            max_violation = max(prior_violation, dist_violation, cons_violation)
            return SearchEvaluation(
                delta=delta_value.detach().cpu(),
                alpha=alpha_value.detach().cpu(),
                task_energy=float(task_energy_value.item()),
                normalized_task_energy=normalized_task_energy,
                cons_energy=float(cons_energy_value.item()),
                prior_energy=float(prior_energy_value.item()),
                dist_energy=float(dist_energy_value.item()),
                prior_violation=prior_violation,
                dist_violation=dist_violation,
                cons_violation=cons_violation,
                total_energy=float(total_energy),
                baseline_total_energy=0.0,
                max_constraint_violation=float(max_violation),
            )

        baseline_eval = _build_eval(
            index=0,
            delta_value=baseline_delta,
            alpha_value=baseline_alpha,
            task_energy_value=baseline_raw["task_energy"][0],
            cons_energy_value=baseline_raw["cons_energy"][0],
            prior_energy_value=baseline_raw["prior_energy"][0],
            dist_energy_value=baseline_raw["dist_energy"][0],
            baseline_task_energy_value=baseline_raw["task_energy"][0],
        )
        baseline_eval.baseline_total_energy = baseline_eval.total_energy

        evaluations: List[SearchEvaluation] = []
        for index in range(int(delta_batch.size(0))):
            current_eval = _build_eval(
                index=index,
                delta_value=delta_batch[index],
                alpha_value=alpha_batch[index],
                task_energy_value=raw["task_energy"][index],
                cons_energy_value=raw["cons_energy"][index],
                prior_energy_value=raw["prior_energy"][index],
                dist_energy_value=raw["dist_energy"][index],
                baseline_task_energy_value=baseline_raw["task_energy"][0],
            )
            current_eval.baseline_total_energy = baseline_eval.total_energy
            evaluations.append(current_eval)

        scores = torch.tensor([evaluation.total_energy for evaluation in evaluations], device=self.device, dtype=torch.float32)
        return scores, evaluations, baseline_eval

    def _search_sample(self, encoded: Dict[str, torch.Tensor]) -> Tuple[Optional[CMAESResult], Optional[CMAESResult], SearchEvaluation, SearchEvaluation]:
        delta_dim = len(self.local_task_names)
        baseline_delta = torch.zeros(delta_dim, device=self.device, dtype=torch.float32)
        baseline_alpha = alpha_from_delta(baseline_delta, self.local_prior_weights)
        baseline_raw = self._evaluate_raw_energies(encoded, baseline_alpha.unsqueeze(0), stochastic_passes=self.stochastic_passes)

        def objective_batch_fn(candidates: torch.Tensor) -> torch.Tensor:
            scores, _, _ = self._score_candidate_batch(encoded, candidates, baseline_raw=baseline_raw)
            return scores

        if self.stage1_max_steps <= 0:
            _, evals, baseline_eval = self._score_candidate_batch(encoded, baseline_delta.unsqueeze(0), baseline_raw=baseline_raw)
            return None, None, baseline_eval, evals[0]

        stage1 = optimize_cmaes(
            objective_fn=lambda _candidate: 0.0,
            init_mean=baseline_delta,
            init_sigma=self.stage1_sigma,
            popsize=self.stage1_popsize,
            max_steps=self.stage1_max_steps,
            seed=self.seed,
            early_stop_patience=self.stage1_early_stop_patience,
            early_stop_min_delta=self.stage1_early_stop_min_delta,
            objective_batch_fn=objective_batch_fn,
            backend="torch",
            device=self.device,
            dtype=torch.float32,
            record_history=True,
        )

        best_delta = torch.tensor(stage1.best_point, device=self.device, dtype=torch.float32)
        stage2 = None
        if self.stage2_max_steps > 0:
            stage2 = optimize_cmaes(
                objective_fn=lambda _candidate: 0.0,
                init_mean=best_delta,
                init_sigma=self.stage2_sigma,
                popsize=self.stage2_popsize,
                max_steps=self.stage2_max_steps,
                seed=self.seed + 1,
                early_stop_patience=self.stage2_early_stop_patience,
                early_stop_min_delta=self.stage2_early_stop_min_delta,
                objective_batch_fn=objective_batch_fn,
                backend="torch",
                device=self.device,
                dtype=torch.float32,
                record_history=True,
            )
            best_delta = torch.tensor(stage2.best_point, device=self.device, dtype=torch.float32)

        combined = torch.stack([baseline_delta, best_delta], dim=0)
        _, evaluations, baseline_eval = self._score_candidate_batch(encoded, combined, baseline_raw=baseline_raw)
        return stage1, stage2, baseline_eval, evaluations[1]

    def _generate_prediction_text(self, sample: PreparedSample, alpha: torch.Tensor) -> str:
        encoded = self._build_inputs(sample)
        checkpoint_eval_cfg = dict(self.task_config.get("checkpoint_eval", {}) or {})
        conv_mode = str(checkpoint_eval_cfg.get("conv_mode") or "vicuna_v1")
        conv = self.llava_libs["conv_templates"][conv_mode].copy()
        stop_str = (
            conv.sep
            if conv.sep_style != self.llava_libs["SeparatorStyle"].TWO
            else conv.sep2
        )
        base = _base_model(self.model)
        pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
        model_dtype = _first_floating_dtype(self.model)
        generation_config_originals = _disable_builtin_eos(self.model, base, pad_token_id)
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": int(self.task_config.get("checkpoint_eval", {}).get("max_new_tokens", 64)),
            "do_sample": bool(self.generate_temperature > 0.0),
            "num_beams": self.generate_num_beams,
            "use_cache": True,
            "eos_token_id": None,
        }
        if self.generate_temperature > 0.0:
            gen_kwargs["temperature"] = float(self.generate_temperature)
            if self.generate_top_p is not None:
                gen_kwargs["top_p"] = float(self.generate_top_p)
        if pad_token_id is not None:
            gen_kwargs["pad_token_id"] = pad_token_id
        if stop_str:
            gen_kwargs["stopping_criteria"] = [
                self.llava_libs["KeywordsStoppingCriteria"]([stop_str], self.tokenizer, encoded["input_ids"])
            ]
        if getattr(self.model, "generation_config", None) is not None:
            generation_config = copy.deepcopy(self.model.generation_config)
            generation_config.eos_token_id = None
            if pad_token_id is not None:
                generation_config.pad_token_id = pad_token_id
            gen_kwargs["generation_config"] = generation_config
        try:
            with self._active_weights(alpha.unsqueeze(0).to(self.device, dtype=torch.float32)):
                with torch.inference_mode(), _autocast_context(self.device, model_dtype):
                    generate_inputs = {
                        "inputs": encoded["input_ids"],
                    }
                    if "images" in encoded:
                        generate_inputs["images"] = encoded["images"]
                    if "image_sizes" in encoded:
                        generate_inputs["image_sizes"] = encoded["image_sizes"]
                    output_ids = self.model.generate(**generate_inputs, **gen_kwargs)
        finally:
            _restore_generation_configs(generation_config_originals)
        text = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        return normalize_answer(text, self.task_info.answer_normalizer_task)

    def evaluate_task(self) -> Dict[str, Any]:
        checkpoint_eval_cfg = dict(self.task_config.get("checkpoint_eval", {}) or {})
        question_file = str(checkpoint_eval_cfg.get("question_file") or "")
        annotation_file = str(checkpoint_eval_cfg.get("annotation_file") or question_file)
        samples = self._prepare_samples()

        result_file = os.path.join(self.output_dir, "predictions.jsonl")
        per_sample_file = os.path.join(self.output_dir, "per_sample_results.jsonl")
        remove_file_if_exists(result_file)
        remove_file_if_exists(per_sample_file)

        sample_results: List[SampleSearchResult] = []
        result_iterator = _progress_iter(samples, desc=f"{self.requested_task_name}:eval", unit="sample")
        for sample in result_iterator:
            encoded = self._build_inputs(sample)
            stage1_result, stage2_result, baseline_eval, best_eval = self._search_sample(encoded)
            improvement = baseline_eval.total_energy - best_eval.total_energy
            accepted = (
                improvement > self.acceptance_margin
                and best_eval.max_constraint_violation <= self.feasibility_threshold
            )
            final_eval = best_eval if accepted else baseline_eval
            prediction_text = self._generate_prediction_text(sample, final_eval.alpha.to(self.device))

            weight_dict = {
                task_name: float(weight)
                for task_name, weight in zip(self.local_task_names, final_eval.alpha.tolist())
            }
            prior_weight_dict = {
                task_name: float(weight)
                for task_name, weight in zip(self.local_task_names, self.local_prior_weights.detach().cpu().tolist())
            }
            alpha_shift_l2 = float(
                torch.linalg.vector_norm(final_eval.alpha - self.local_prior_weights.detach().cpu(), ord=2).item()
            )
            final_anchor = local_barycenters(final_eval.alpha.to(self.device), self.local_anchor_matrix).detach().cpu()
            prior_anchor = local_barycenters(self.local_prior_weights, self.local_anchor_matrix).detach().cpu()
            anchor_shift_l2 = float(torch.linalg.vector_norm(final_anchor - prior_anchor, ord=2).item())
            dominant_index = int(np.argmax(final_eval.alpha.numpy()))
            dominant_task = self.local_task_names[dominant_index]
            dominant_weight = float(final_eval.alpha.numpy()[dominant_index])

            prediction_record = {
                "question_id": sample.raw_record.get("question_id", sample.sample_id),
                "prompt": sample.prompt,
                "text": prediction_text,
                "answer_id": uuid.uuid4().hex[:22],
                "model_id": f"llava_tta_{self.requested_task_name}",
                "metadata": {
                    "task": self.task_info.answer_normalizer_task,
                    "accepted_search": accepted,
                    "weights": weight_dict,
                },
            }
            append_jsonl_existing_parent(result_file, prediction_record)

            search_result = SampleSearchResult(
                sample_id=sample.sample_id,
                label=sample.label,
                prediction=prediction_text,
                best_energy=float(final_eval.total_energy),
                bank_task_name=self.bank_task_name,
                search_attempted=stage1_result is not None,
                search_accepted=accepted,
                used_prior_fallback=not accepted,
                accepted_search=accepted,
                energy_improvement=float(improvement),
                delta=[float(value) for value in final_eval.delta.tolist()],
                weights=weight_dict,
                prior_weights=prior_weight_dict,
                alpha_shift_l2=alpha_shift_l2,
                anchor_shift_l2=anchor_shift_l2,
                task_energy=float(final_eval.task_energy),
                normalized_task_energy=float(final_eval.normalized_task_energy),
                cons_energy=float(final_eval.cons_energy),
                prior_energy=float(final_eval.prior_energy),
                dist_energy=float(final_eval.dist_energy),
                cons_violation=float(final_eval.cons_violation),
                prior_violation=float(final_eval.prior_violation),
                dist_violation=float(final_eval.dist_violation),
                total_energy=float(final_eval.total_energy),
                max_constraint_violation=float(final_eval.max_constraint_violation),
                dominant_task=dominant_task,
                dominant_weight=dominant_weight,
                metadata={
                    "stage1": to_serializable(stage1_result.history if stage1_result is not None else []),
                    "stage2": to_serializable(stage2_result.history if stage2_result is not None else []),
                },
            )
            append_jsonl_existing_parent(
                per_sample_file,
                {
                    "sample_id": search_result.sample_id,
                    "label": search_result.label,
                    "prediction": search_result.prediction,
                    "accepted_search": search_result.accepted_search,
                    "energy_improvement": search_result.energy_improvement,
                    "alpha_shift_l2": search_result.alpha_shift_l2,
                    "anchor_shift_l2": search_result.anchor_shift_l2,
                    "best_energy": search_result.best_energy,
                    "max_constraint_violation": search_result.max_constraint_violation,
                    "dominant_task": search_result.dominant_task,
                    "dominant_weight": search_result.dominant_weight,
                    "weights": search_result.weights,
                    "prior_weights": search_result.prior_weights,
                    "metadata": search_result.metadata,
                },
            )
            sample_results.append(search_result)

        metric_summary = evaluate_predictions(
            self.requested_task_name,
            annotation_file=annotation_file,
            result_file=result_file,
            output_dir=self.output_dir,
        )
        return self._build_summary(sample_results, metric_summary, question_file, annotation_file, result_file, per_sample_file)

    def _build_summary(
        self,
        sample_results: Sequence[SampleSearchResult],
        metric_summary: Dict[str, Any],
        question_file: str,
        annotation_file: str,
        result_file: str,
        per_sample_file: str,
    ) -> Dict[str, Any]:
        num_samples = len(sample_results)
        accepted = sum(1 for item in sample_results if item.accepted_search)
        average_final_weights = {
            task_name: float(np.mean([result.weights.get(task_name, 0.0) for result in sample_results])) if sample_results else 0.0
            for task_name in self.local_task_names
        }
        prior_weight_dict = {
            task_name: float(weight)
            for task_name, weight in zip(self.local_task_names, self.local_prior_weights.detach().cpu().tolist())
        }
        mismatch_keys = diff_offline_config(self.config, self.artifacts)
        offline_warning = ""
        if mismatch_keys:
            offline_warning = "Current config differs from the offline artifacts snapshot."

        summary = {
            "task_name": self.requested_task_name,
            "bank_task_name": self.bank_task_name,
            "display_name": self.task_info.display_name,
            "question_file": question_file,
            "annotation_file": annotation_file,
            "num_samples": num_samples,
            "primary_metric_name": metric_summary.get("metric_name"),
            "primary_metric_value": metric_summary.get("metric_value"),
            "acceptance_rate": (accepted / num_samples) if num_samples > 0 else 0.0,
            "accepted_samples": accepted,
            "average_energy_improvement": float(np.mean([item.energy_improvement for item in sample_results])) if sample_results else 0.0,
            "average_alpha_shift_l2": float(np.mean([item.alpha_shift_l2 for item in sample_results])) if sample_results else 0.0,
            "average_anchor_shift_l2": float(np.mean([item.anchor_shift_l2 for item in sample_results])) if sample_results else 0.0,
            "average_max_constraint_violation": float(np.mean([item.max_constraint_violation for item in sample_results])) if sample_results else 0.0,
            "local_set_size": len(self.local_task_names),
            "local_tasks": list(self.local_task_names),
            "prior_weights": prior_weight_dict,
            "average_final_weights": average_final_weights,
            "result_file": result_file,
            "per_sample_file": per_sample_file,
            "result_text_path": metric_summary.get("result_text_path"),
            "offline_config_warning": offline_warning,
            "offline_config_mismatch_keys": mismatch_keys,
            "resolved_offline_config": build_offline_config_snapshot(self.artifacts.config),
        }
        save_json_existing_parent(os.path.join(self.output_dir, "summary.json"), summary)
        return summary


def run_tta_eval(
    config: Dict[str, Any],
    artifacts: Optional[OfflineArtifacts] = None,
    artifacts_path: Optional[str] = None,
    task_name: Optional[str] = None,
) -> Dict[str, Any]:
    resolved_artifacts = artifacts
    if resolved_artifacts is None:
        resolved_artifacts_path = artifacts_path or resolve_offline_artifacts_path(config)
        resolved_artifacts = load_offline_artifacts(resolved_artifacts_path)

    resolved_task_name = normalize_task_name(
        task_name or config.get("runtime", {}).get("task_name") or config.get("adapter_bank", {}).get("tasks", [""])[0]
    )
    if not resolved_task_name:
        raise ValueError("A task name is required for run_tta_eval.")

    runtime = TargetTaskRuntime(config=config, artifacts=resolved_artifacts, task_name=resolved_task_name)
    return runtime.evaluate_task()

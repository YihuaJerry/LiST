from __future__ import annotations

from contextlib import contextmanager
import os
import time
import types
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..model.adapters import load_adapter_state_dict, split_state_dict
from ..model.local_simplex import (
    alpha_from_delta,
    kl_to_prior,
    local_barycenters,
    mahalanobis_to_target,
)
from ..model.metrics import mean_pairwise_js_divergence, probs_from_logits, entropy_from_probs, mc_regression_variance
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
    is_regression_task,
    normalize_task_name,
)
from ..model.cmaes import CMAESResult, TorchCMAES, optimize_cmaes
from ..tools.peft_loading import configure_sequence_classifier_config, load_peft_model_like_version5
from ..tools.torch_compat import ensure_peft_torch_dtype_compat
from ..tools.io import (
    append_jsonl_existing_parent,
    ensure_dir,
    load_config_file,
    remove_file_if_exists,
    resolve_project_path,
    save_json_existing_parent,
    to_serializable,
)
from .glue_metrics import compute_glue_metrics, resolve_glue_metric_config

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - tqdm is optional at runtime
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
CLASSIFICATION_TASKS = {"sst2", "mrpc", "qqp", "qnli", "mnli", "mnli_m", "mnli_mm", "rte"}
CORRELATION_TASKS = {"cola"}
REGRESSION_TASKS = {"stsb"}
FRAGILE_TASKS = {"wnli"}


def _project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def _progress_iter(iterable, **kwargs):
    if tqdm is None:
        return iterable
    return tqdm(iterable, **kwargs)


def _resolve_torch_dtype(dtype_name: str) -> Any:
    if dtype_name in {"auto", "", None}:
        return "auto"
    if not hasattr(torch, dtype_name):
        raise ValueError(f"Unsupported torch dtype: {dtype_name}")
    return getattr(torch, dtype_name)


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


def _merge_online_task_overrides(online_cfg: Dict[str, Any], task_name: str) -> Dict[str, Any]:
    merged = dict(online_cfg or {})
    overrides_map = dict(merged.get("task_overrides", {}) or {})
    task_override = dict(overrides_map.get(normalize_task_name(task_name), {}) or {})
    merged.update(task_override)
    merged["task_overrides"] = overrides_map
    return merged


def _task_family(task_name: str) -> str:
    normalized = normalize_task_name(task_name)
    if normalized in CORRELATION_TASKS:
        return "corr"
    if normalized in REGRESSION_TASKS:
        return "reg"
    if normalized in FRAGILE_TASKS:
        return "frag"
    return "cls"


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


def _resolve_scale_from_values(
    values: torch.Tensor,
    *,
    mode: str,
    min_scale: float,
) -> float:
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


def _lazy_import_runtime_libs():
    ensure_peft_torch_dtype_compat()
    from datasets import load_dataset  # type: ignore
    from peft import PeftConfig, PeftModel  # type: ignore
    try:
        from peft.utils.save_and_load import set_peft_model_state_dict  # type: ignore
    except Exception:
        try:
            from peft import set_peft_model_state_dict  # type: ignore
        except Exception:
            set_peft_model_state_dict = None
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

    return {
        "load_dataset": load_dataset,
        "PeftConfig": PeftConfig,
        "PeftModel": PeftModel,
        "set_peft_model_state_dict": set_peft_model_state_dict,
        "AutoConfig": AutoConfig,
        "AutoModelForSequenceClassification": AutoModelForSequenceClassification,
        "AutoTokenizer": AutoTokenizer,
    }


@dataclass
class PreparedSample:
    sample_id: int
    encoded: Dict[str, torch.Tensor]
    label: Optional[float]
    raw_record: Dict[str, Any]


@dataclass
class SampleSearchResult:
    sample_id: int
    label: Optional[float]
    prediction: float
    baseline_prediction: float
    best_energy: float
    baseline_energy: float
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
    baseline_task_energy: float
    normalized_task_energy: float
    baseline_normalized_task_energy: float
    cons_energy: float
    baseline_cons_energy: float
    prior_energy: float
    baseline_prior_energy: float
    dist_energy: float
    baseline_dist_energy: float
    cons_violation: float
    baseline_cons_violation: float
    prior_violation: float
    baseline_prior_violation: float
    dist_violation: float
    baseline_dist_violation: float
    cons_penalty: float
    prior_penalty: float
    dist_penalty: float
    max_constraint_violation: float
    baseline_max_constraint_violation: float
    stage1_num_steps: int
    stage2_num_steps: int
    stage1_stopped_early: bool
    stage2_stopped_early: bool
    stage1_stop_reason: str
    stage2_stop_reason: str
    stage1_history: List[Dict[str, object]]
    stage2_history: List[Dict[str, object]]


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
    collapsed_a_weight: torch.Tensor
    collapsed_b_weight: torch.Tensor
    collapsed_branch_slices: List[Tuple[int, int]]


@dataclass
class CompiledLoRAState:
    mode: str
    a_weight: torch.Tensor
    b_weight: torch.Tensor
    branch_slices: List[Tuple[int, int]]
    fixed_alpha: Optional[torch.Tensor] = None


class TargetTaskRuntime:
    def __init__(self, config: Dict[str, Any], artifacts: OfflineArtifacts, task_name: str) -> None:
        self.config = config
        self.artifacts = artifacts
        self.requested_task_name = normalize_task_name(task_name)
        self.runtime_cfg = dict(config.get("runtime", {}) or {})
        self.online_cfg = _merge_online_task_overrides(
            dict(config.get("online", {}) or {}),
            self.requested_task_name,
        )
        self.paths_cfg = dict(config.get("paths", {}) or {})
        self.adapter_cfg = dict(config.get("adapter_bank", {}) or {})
        self.bank_task_name = canonical_bank_task_name(
            self.requested_task_name,
            merge_mnli_splits=False,
        )
        self.task_name = self.requested_task_name
        self.task_family = _task_family(self.requested_task_name)
        self.regression_surrogate = str(self.online_cfg.get("regression_surrogate", "mc_dropout_variance")).strip().lower()
        self.regression_mc_samples = max(1, int(self.online_cfg.get("regression_mc_samples", 4)))

        if self.bank_task_name not in self.artifacts.adapter_bank.task_order:
            raise KeyError(
                f"Bank task {self.bank_task_name} (requested task {self.requested_task_name}) "
                "is not present in offline artifacts."
            )

        self._libs = _lazy_import_runtime_libs()
        self.task_config = self._load_task_config(self.requested_task_name)
        self.metric_cfg = resolve_glue_metric_config(self.requested_task_name, self.task_config)
        requested_device = str(self.runtime_cfg.get("device", "cuda"))
        self.device = torch.device(requested_device if torch.cuda.is_available() and requested_device.startswith("cuda") else "cpu")

        self.task_index = self.artifacts.adapter_bank.task_order.index(self.bank_task_name)
        local_index_tensor = (
            self.artifacts.local_simplex.local_index_matrix[self.task_index]
            .detach()
            .cpu()
            .to(dtype=torch.long)
        )
        self.local_indices = [int(index) for index in local_index_tensor.tolist()]
        self.local_task_names = [
            self.artifacts.adapter_bank.task_order[int(index)]
            for index in self.local_indices
        ]
        self.local_prior_weights = (
            self.artifacts.local_simplex.prior_weight_matrix[self.task_index]
            .detach()
            .to(device=self.device, dtype=torch.float32)
        )
        self.local_prior_weights = self.local_prior_weights / self.local_prior_weights.sum().clamp_min(1.0e-12)
        anchor_matrix = self.artifacts.manifold.anchor_matrix.detach().cpu().to(dtype=torch.float32)
        self.local_anchor_matrix = anchor_matrix.index_select(0, local_index_tensor).to(
            device=self.device,
            dtype=torch.float32,
        )
        self.target_anchor = anchor_matrix[self.task_index].to(device=self.device, dtype=torch.float32)
        self.local_precision = (
            self.artifacts.local_simplex.local_precision_matrices[self.task_index]
            .detach()
            .to(device=self.device, dtype=torch.float32)
        )

        self.entropy_temperature = float(self.online_cfg.get("entropy_temperature", 1.0))
        self.stochastic_passes = max(1, int(self.online_cfg.get("stochastic_passes", 4)))
        self.candidate_batch_size = int(self.online_cfg.get("candidate_batch_size", 4))
        self.sample_batch_size = max(1, int(self.online_cfg.get("sample_batch_size", 1)))
        self.acceptance_margin = float(self.online_cfg.get("acceptance_margin", 0.02))
        self.feasibility_threshold = float(self.online_cfg.get("feasibility_threshold", 0.0))
        self.final_eval_stochastic_passes = max(1, int(self.online_cfg.get("final_eval_stochastic_passes", 1)))
        self.final_eval_regression_mc_samples = max(1, int(self.online_cfg.get("final_eval_regression_mc_samples", 1)))
        self.acceptance_recheck_enabled = bool(self.online_cfg.get("acceptance_recheck_enabled", True))
        self.acceptance_recheck_stochastic_passes = max(
            1,
            int(
                self.online_cfg.get(
                    "acceptance_recheck_stochastic_passes",
                    self.final_eval_stochastic_passes,
                )
            ),
        )
        self.acceptance_recheck_regression_mc_samples = max(
            1,
            int(
                self.online_cfg.get(
                    "acceptance_recheck_regression_mc_samples",
                    self.final_eval_regression_mc_samples,
                )
            ),
        )
        self.normalization_scale_mode = str(self.online_cfg.get("normalization_scale_mode", "batch_mad_or_std")).strip().lower()
        self.normalization_min_scale = max(1.0e-8, float(self.online_cfg.get("normalization_min_scale", 1.0e-4)))
        self.prior_constraint_threshold = float(self.online_cfg.get("prior_constraint_threshold", 0.25))
        self.dist_constraint_threshold = float(self.online_cfg.get("dist_constraint_threshold", 8.0))
        self.cons_constraint_threshold = float(self.online_cfg.get("cons_constraint_threshold", 0.10))
        self.lagrange_prior = float(self.online_cfg.get("lagrange_prior", 0.6))
        self.lagrange_dist = float(self.online_cfg.get("lagrange_dist", 0.6))
        self.lagrange_cons = float(self.online_cfg.get("lagrange_cons", 0.5))
        self.penalty_rho = float(self.online_cfg.get("penalty_rho", 0.5))
        self.cola_buffer_size = max(1, int(self.online_cfg.get("cola_buffer_size", 8)))
        self.cola_balance_weight = float(self.online_cfg.get("cola_balance_weight", 0.5))
        self.cola_class_prior = float(self.online_cfg.get("cola_class_prior", -1.0))
        self.compress_cfg = dict(config.get("compress", {}) or {})
        self.execution_mode = str(self.compress_cfg.get("mode", "multi_branch")).strip().lower()
        self.execution_timing: Dict[str, float] = {
            "compiled_forward_time_sec": 0.0,
            "compiled_forward_calls": 0.0,
            "multi_branch_forward_time_sec": 0.0,
            "multi_branch_forward_calls": 0.0,
            "compiled_samples": 0.0,
            "multi_branch_samples": 0.0,
        }
        self.active_compiled_slot_states: Optional[Dict[str, CompiledLoRAState]] = None

        self.model, self.tokenizer, self.adapter_name_map = self._build_model()
        self.target_adapter_alias = str(self.adapter_name_map.get(self.local_task_names[0], "default"))
        self.dropout_modules = [module for module in self.model.modules() if isinstance(module, _DROPOUT_TYPES)]
        self.dropout_module_count = len(self.dropout_modules)
        self.weighted_lora_slots = self._build_weighted_lora_slots()
        if not self.weighted_lora_slots:
            raise RuntimeError(
                "Failed to build weighted LoRA module slots for exact local simplex fusion. "
                "Check PEFT adapter loading and target module consistency."
            )
        self.exact_fusion_slot_count = len(self.weighted_lora_slots)
        self.exact_collapsed_slot_count = len(self.weighted_lora_slots)
        self.exact_cat_slot_states = self._build_exact_cat_states()
        self.active_candidate_weights: Optional[torch.Tensor] = None
        self.candidate_batch_mode = "true_parallel"
        self.sample_batch_mode = "cross_sample_parallel" if self.sample_batch_size > 1 else "single_sample_serial"
        self.samples = self._prepare_samples()
        self.sample_by_id = {sample.sample_id: sample for sample in self.samples}
        self.sample_context_cache: Dict[int, List[PreparedSample]] = {}
        self.baseline_eval_caches: Dict[str, Dict[int, Dict[str, Any]]] = {}
        if self.task_family == "corr" and self.cola_class_prior < 0.0:
            self.cola_class_prior = self._estimate_binary_class_prior(split_name="train")

    def _load_task_config(self, task_name: str) -> Dict[str, Any]:
        normalized_task = normalize_task_name(task_name)
        inline_task_config = dict(self.config.get("task_configs", {}) or {}).get(normalized_task)
        if inline_task_config is not None:
            return apply_task_config_defaults(
                task_name=normalized_task,
                task_config=inline_task_config,
                global_config=self.config,
            )
        task_config_dir = resolve_project_path(
            str(self.paths_cfg.get("task_config_dir", os.path.join("configs", "tasks"))),
            _project_root(),
        )
        candidate_paths = [
            os.path.join(task_config_dir, f"{normalized_task}_lora_config.yaml"),
        ]
        bank_task_name = canonical_bank_task_name(normalized_task, merge_mnli_splits=False)
        if bank_task_name != normalized_task:
            candidate_paths.append(os.path.join(task_config_dir, f"{bank_task_name}_lora_config.yaml"))

        config_path = ""
        for candidate_path in candidate_paths:
            if os.path.isfile(candidate_path):
                config_path = candidate_path
                break
        if not config_path:
            raise FileNotFoundError(
                "Task config does not exist. Tried: " + ", ".join(candidate_paths)
            )
        return apply_task_config_defaults(
            task_name=normalized_task,
            task_config=load_config_file(config_path),
            global_config=self.config,
        )

    def _canonical_glue_task_name(self) -> str:
        if self.requested_task_name in {"mnli", "mnli_m", "mnli_mm"}:
            return "mnli"
        return self.requested_task_name

    def _adapter_alias(self, task_name: str, local_index: int) -> str:
        return f"local_{local_index}_{normalize_task_name(task_name)}"

    def _load_neighbor_adapter_lora_only(self, peft_model: Any, checkpoint_dir: str, adapter_alias: str) -> None:
        peft_config_loader = self._libs.get("PeftConfig")
        if peft_config_loader is None or not hasattr(peft_config_loader, "from_pretrained"):
            raise ImportError("PEFT runtime does not provide PeftConfig.from_pretrained for neighbor adapter loading.")

        add_adapter = getattr(peft_model, "add_adapter", None)
        if add_adapter is None:
            raise AttributeError("Loaded PEFT model does not expose add_adapter; cannot register local simplex neighbors.")

        adapter_config = peft_config_loader.from_pretrained(checkpoint_dir)
        # Neighbor tasks can carry task-specific classifier heads in modules_to_save
        # (for example STS-B uses a 1-dim score head while MNLI uses 3 labels).
        # Version8 只需要邻居任务的 LoRA 分支来做局部 simplex 融合，
        # 不需要把各任务自己的 classifier head 一起挂进来。
        if hasattr(adapter_config, "modules_to_save"):
            setattr(adapter_config, "modules_to_save", None)
        try:
            add_adapter(adapter_alias, adapter_config, low_cpu_mem_usage=False)
        except TypeError:
            add_adapter(adapter_alias, adapter_config)

        full_state_dict = load_adapter_state_dict(checkpoint_dir, device=self.device)
        lora_state_dict, _ = split_state_dict(full_state_dict)
        model_tensors = peft_model.state_dict(keep_vars=True)
        unresolved_keys: List[str] = []
        shape_mismatch_keys: List[str] = []
        with torch.no_grad():
            for template_key, tensor in lora_state_dict.items():
                resolved_tensor = None
                for candidate_name in _candidate_model_tensor_keys(template_key, adapter_alias):
                    candidate_tensor = model_tensors.get(candidate_name)
                    if candidate_tensor is None:
                        continue
                    if tuple(candidate_tensor.shape) != tuple(tensor.shape):
                        shape_mismatch_keys.append(
                            f"{template_key}: checkpoint={tuple(tensor.shape)} model={tuple(candidate_tensor.shape)}"
                        )
                        continue
                    resolved_tensor = candidate_tensor
                    break
                if resolved_tensor is None:
                    unresolved_keys.append(template_key)
                    continue
                resolved_tensor.copy_(tensor.to(device=resolved_tensor.device, dtype=resolved_tensor.dtype))

        if shape_mismatch_keys:
            preview = ", ".join(shape_mismatch_keys[:5])
            raise RuntimeError(f"Neighbor adapter shape mismatch while loading {adapter_alias}: {preview}")
        if unresolved_keys:
            preview = ", ".join(unresolved_keys[:5])
            raise KeyError(f"Neighbor adapter keys could not be resolved for {adapter_alias}: {preview}")

    def _build_model(self) -> Tuple[Any, Any, Dict[str, str]]:
        libs = self._libs
        model_cfg = self.task_config.get("model", {})
        pretrained_checkpoint = model_cfg["pretrained_checkpoint"]
        num_labels = int(model_cfg.get("num_labels", 2))

        auto_config = libs["AutoConfig"].from_pretrained(
            pretrained_checkpoint,
            num_labels=num_labels,
            finetuning_task=self._canonical_glue_task_name(),
            trust_remote_code=True,
        )
        configure_sequence_classifier_config(auto_config, self.task_name, num_labels)
        tokenizer = libs["AutoTokenizer"].from_pretrained(pretrained_checkpoint, trust_remote_code=True)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        base_model = libs["AutoModelForSequenceClassification"].from_pretrained(
            pretrained_checkpoint,
            config=auto_config,
            ignore_mismatched_sizes=bool(model_cfg.get("ignore_mismatched_sizes", True)),
            low_cpu_mem_usage=bool(model_cfg.get("low_cpu_mem_usage", True)),
            torch_dtype=_resolve_torch_dtype(str(model_cfg.get("torch_dtype", "auto"))),
            trust_remote_code=True,
        )
        base_model.config.pad_token_id = tokenizer.pad_token_id
        configure_sequence_classifier_config(base_model.config, self.task_name, num_labels)

        adapter_name_map: Dict[str, str] = {}
        primary_task = self.local_task_names[0]
        primary_dir = self.artifacts.adapter_bank.checkpoint_dirs[primary_task]
        requested_primary_alias = self._adapter_alias(primary_task, 0)
        peft_model, primary_alias = load_peft_model_like_version5(
            libs["PeftModel"],
            base_model,
            primary_dir,
            adapter_name=requested_primary_alias,
            is_trainable=False,
        )
        adapter_name_map[primary_task] = primary_alias

        for local_index, local_task_name in enumerate(self.local_task_names[1:], start=1):
            checkpoint_dir = self.artifacts.adapter_bank.checkpoint_dirs[local_task_name]
            adapter_alias = self._adapter_alias(local_task_name, local_index)
            self._load_neighbor_adapter_lora_only(
                peft_model=peft_model,
                checkpoint_dir=checkpoint_dir,
                adapter_alias=adapter_alias,
            )
            adapter_name_map[local_task_name] = adapter_alias

        if hasattr(peft_model, "set_adapter"):
            try:
                peft_model.set_adapter(primary_alias)
            except Exception:
                pass
        peft_model.to(self.device)
        peft_model.eval()
        return peft_model, tokenizer, adapter_name_map

    def _official_split_name(self, split_name: str) -> str:
        normalized_split = str(split_name).strip().lower()
        if self.requested_task_name == "mnli_m":
            return {
                "validation": "validation_matched",
                "test": "test_matched",
                "train": "train",
            }[normalized_split]
        if self.requested_task_name == "mnli_mm":
            return {
                "validation": "validation_mismatched",
                "test": "test_mismatched",
                "train": "train",
            }[normalized_split]
        if self.requested_task_name == "mnli":
            return {
                "validation": "validation_matched",
                "test": "test_matched",
                "train": "train",
            }[normalized_split]
        return normalized_split

    def _load_raw_dataset(self):
        load_dataset = self._libs["load_dataset"]
        data_cfg = self.task_config.get("data", {})
        split_name = str(self.online_cfg.get("eval_split", "validation"))
        prefer_official = bool(self.runtime_cfg.get("prefer_official_dataset", data_cfg.get("prefer_official_dataset", False)))

        if prefer_official:
            task_name = "mnli" if self.requested_task_name in {"mnli", "mnli_m", "mnli_mm"} else self.requested_task_name
            official_split = self._official_split_name(split_name)
            return load_dataset("glue", task_name, split=official_split)

        file_key_map = {
            "train": "train_file",
            "validation": "dev_file",
            "test": "test_file",
        }
        file_key = file_key_map[split_name]
        file_path = data_cfg.get(file_key)
        if not file_path:
            raise ValueError(f"Missing {file_key} in task config for {self.requested_task_name}")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Dataset file does not exist: {file_path}")

        extension = os.path.splitext(file_path)[1].lower()
        delimiter = "\t" if extension in {".tsv", ".txt"} else ","
        return load_dataset("csv", data_files={split_name: file_path}, delimiter=delimiter, split=split_name)

    def _prepare_samples(self) -> List[PreparedSample]:
        data_cfg = self.task_config.get("data", {})
        text_columns = list(data_cfg.get("text_columns") or [])
        if not text_columns:
            raise ValueError(f"Task config missing data.text_columns for {self.task_name}")

        label_column = data_cfg.get("label_column", "label")
        max_length = int(data_cfg.get("max_length", 128))
        max_samples = int(self.online_cfg.get("max_samples_per_task", 0))
        raw_dataset = self._load_raw_dataset()
        samples: List[PreparedSample] = []

        for idx, record in enumerate(raw_dataset):
            if max_samples > 0 and len(samples) >= max_samples:
                break

            texts = ["" if record.get(column) is None else str(record.get(column)) for column in text_columns]
            tokenized = self.tokenizer(
                *texts,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in tokenized.items()}

            raw_label = record.get(label_column)
            label = None
            if raw_label not in (None, "", -1, "-1"):
                try:
                    if is_regression_task(self.task_name):
                        label = float(raw_label)
                    else:
                        label = float(int(raw_label))
                except Exception:
                    label = None

            samples.append(
                PreparedSample(
                    sample_id=idx,
                    encoded=encoded,
                    label=label,
                    raw_record=dict(record),
                )
            )
        return samples

    def _estimate_binary_class_prior(self, split_name: str = "train") -> float:
        data_cfg = dict(self.task_config.get("data", {}) or {})
        label_column = str(data_cfg.get("label_column", "label"))
        prefer_official = bool(
            self.runtime_cfg.get("prefer_official_dataset", data_cfg.get("prefer_official_dataset", False))
        )

        try:
            if prefer_official:
                task_name = "mnli" if self.requested_task_name in {"mnli", "mnli_m", "mnli_mm"} else self.requested_task_name
                raw_dataset = self._libs["load_dataset"]("glue", task_name, split=split_name)
            else:
                file_key_map = {
                    "train": "train_file",
                    "validation": "dev_file",
                    "test": "test_file",
                }
                file_key = file_key_map[str(split_name).strip().lower()]
                file_path = data_cfg.get(file_key)
                if not file_path or not os.path.exists(file_path):
                    return 0.5
                extension = os.path.splitext(file_path)[1].lower()
                delimiter = "\t" if extension in {".tsv", ".txt"} else ","
                raw_dataset = self._libs["load_dataset"](
                    "csv",
                    data_files={split_name: file_path},
                    delimiter=delimiter,
                    split=split_name,
                )
        except Exception:
            return 0.5

        positives = 0
        total = 0
        for record in raw_dataset:
            raw_label = record.get(label_column)
            if raw_label in (None, "", -1, "-1"):
                continue
            try:
                label_value = int(raw_label)
            except Exception:
                continue
            positives += int(label_value == 1)
            total += 1
        if total <= 0:
            return 0.5
        return float(positives / total)

    def _context_samples_for(self, sample: PreparedSample) -> List[PreparedSample]:
        if self.task_family != "corr" or self.cola_buffer_size <= 1:
            return [sample]
        cached = self.sample_context_cache.get(sample.sample_id)
        if cached is not None:
            return cached

        indices = [int(sample.sample_id)]
        left = int(sample.sample_id) - 1
        right = int(sample.sample_id) + 1
        while len(indices) < self.cola_buffer_size and (left >= 0 or right < len(self.samples)):
            if right < len(self.samples):
                indices.append(right)
                right += 1
                if len(indices) >= self.cola_buffer_size:
                    break
            if left >= 0:
                indices.append(left)
                left -= 1

        context_samples = [self.sample_by_id[index] for index in indices if index in self.sample_by_id]
        if not context_samples:
            context_samples = [sample]
        self.sample_context_cache[sample.sample_id] = context_samples
        return context_samples

    def _resolve_eval_pass_counts(
        self,
        *,
        stochastic_passes: Optional[int] = None,
        regression_mc_samples: Optional[int] = None,
    ) -> Tuple[int, int]:
        resolved_stochastic_passes = max(
            1,
            int(self.stochastic_passes if stochastic_passes is None else stochastic_passes),
        )
        resolved_regression_mc_samples = max(
            1,
            int(self.regression_mc_samples if regression_mc_samples is None else regression_mc_samples),
        )
        return resolved_stochastic_passes, resolved_regression_mc_samples

    def _baseline_cache_namespace(
        self,
        *,
        stochastic_passes: Optional[int] = None,
        regression_mc_samples: Optional[int] = None,
    ) -> str:
        resolved_stochastic_passes, resolved_regression_mc_samples = self._resolve_eval_pass_counts(
            stochastic_passes=stochastic_passes,
            regression_mc_samples=regression_mc_samples,
        )
        return f"cls_{resolved_stochastic_passes}|reg_{resolved_regression_mc_samples}"

    def _patch_weighted_lora_forward(self, slot: WeightedLoRAModuleSlot) -> None:
        module = slot.module
        if getattr(module, "_local_simplex_forward_patched", False):
            return

        original_forward = module.forward
        runtime = self

        def patched_forward(module_self, x, *args, **kwargs):
            compiled_states = runtime.active_compiled_slot_states
            if compiled_states is not None:
                compiled_state = compiled_states.get(slot.module_name)
                if compiled_state is not None and not runtime._dropout_active_for_slot(slot):
                    if not torch.is_tensor(x):
                        raise TypeError(f"Compiled LoRA forward expects tensor input, got {type(x)!r}")
                    result = module_self.base_layer(x, *args, **kwargs)
                    x_work = x
                    if x_work.dtype != compiled_state.a_weight.dtype:
                        x_work = x_work.to(dtype=compiled_state.a_weight.dtype)
                    hidden = F.linear(x_work, compiled_state.a_weight)
                    weight_tensor = runtime.active_candidate_weights
                    if weight_tensor is None:
                        fixed_alpha = compiled_state.fixed_alpha
                        if fixed_alpha is None:
                            raise RuntimeError("collapse_cat execution requires active_candidate_weights or fixed_alpha.")
                        weight_tensor = fixed_alpha.unsqueeze(0).expand(int(hidden.size(0)), -1)
                    weight_tensor = weight_tensor.to(device=hidden.device, dtype=hidden.dtype)
                    for branch_idx, (start_idx, end_idx) in enumerate(compiled_state.branch_slices):
                        branch_weight = weight_tensor[:, branch_idx]
                        while branch_weight.ndim < hidden[..., start_idx:end_idx].ndim:
                            branch_weight = branch_weight.unsqueeze(-1)
                        hidden[..., start_idx:end_idx] = hidden[..., start_idx:end_idx] * branch_weight
                    if hidden.dtype != compiled_state.b_weight.dtype:
                        hidden = hidden.to(dtype=compiled_state.b_weight.dtype)
                    delta = F.linear(hidden, compiled_state.b_weight)
                    return result + delta.to(dtype=result.dtype)

            active_weights = runtime.active_candidate_weights
            if active_weights is None:
                return original_forward(x, *args, **kwargs)

            if not torch.is_tensor(x):
                raise TypeError(f"Exact local simplex LoRA forward expects tensor input, got {type(x)!r}")
            if x.ndim < 2:
                raise ValueError(f"Exact local simplex LoRA forward expects rank >= 2 input, got {tuple(x.shape)}")
            if x.size(0) != active_weights.size(0):
                raise ValueError(
                    f"Candidate batch mismatch for {slot.module_name}: input batch={x.size(0)} vs weight batch={active_weights.size(0)}"
                )

            result = module_self.base_layer(x, *args, **kwargs)
            total_delta = None
            for branch_idx, branch in enumerate(slot.branches):
                x_branch = branch.dropout_module(x) if branch.dropout_module is not None else x

                a_weight = getattr(branch.a_module, "weight", None)
                if a_weight is not None and x_branch.dtype != a_weight.dtype:
                    x_branch = x_branch.to(dtype=a_weight.dtype)

                branch_hidden = branch.a_module(x_branch)

                b_weight = getattr(branch.b_module, "weight", None)
                if b_weight is not None and branch_hidden.dtype != b_weight.dtype:
                    branch_hidden = branch_hidden.to(dtype=b_weight.dtype)

                branch_delta = branch.b_module(branch_hidden)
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
        unresolved_modules: List[str] = []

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
                if not hasattr(lora_a_module, "weight") or not hasattr(lora_b_module, "weight"):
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

            if missing_branch:
                unresolved_modules.append(module_name)
                continue
            if not branches:
                continue

            a_blocks: List[torch.Tensor] = []
            b_blocks: List[torch.Tensor] = []
            branch_slices: List[Tuple[int, int]] = []
            start_idx = 0
            for branch in branches:
                a_weight = branch.a_module.weight.detach().to(device=self.device, dtype=torch.float32)
                b_weight = branch.b_module.weight.detach().to(device=self.device, dtype=torch.float32)
                rank = int(a_weight.size(0))
                a_blocks.append(a_weight)
                b_blocks.append(b_weight * float(branch.scaling))
                branch_slices.append((start_idx, start_idx + rank))
                start_idx += rank

            slot = WeightedLoRAModuleSlot(
                module_name=module_name,
                module=module,
                branches=branches,
                collapsed_a_weight=torch.cat(a_blocks, dim=0),
                collapsed_b_weight=torch.cat(b_blocks, dim=1),
                collapsed_branch_slices=branch_slices,
            )
            self._patch_weighted_lora_forward(slot)
            slots.append(slot)

        if not slots and unresolved_modules:
            raise RuntimeError(
                "Unable to resolve exact local simplex LoRA branches for modules: "
                + ", ".join(unresolved_modules[:10])
            )
        return slots

    def _build_exact_cat_states(self) -> Dict[str, CompiledLoRAState]:
        states: Dict[str, CompiledLoRAState] = {}
        for slot in self.weighted_lora_slots:
            states[slot.module_name] = CompiledLoRAState(
                mode="collapse_cat",
                a_weight=slot.collapsed_a_weight,
                b_weight=slot.collapsed_b_weight,
                branch_slices=list(slot.collapsed_branch_slices),
                fixed_alpha=None,
            )
        return states

    def _resolve_candidate_batch_size(self, num_candidates: int) -> int:
        if num_candidates <= 0:
            return 1
        configured = int(self.candidate_batch_size)
        if configured <= 0:
            return int(num_candidates)
        return max(1, min(configured, int(num_candidates)))

    def _dropout_active_for_slot(self, slot: WeightedLoRAModuleSlot) -> bool:
        for branch in slot.branches:
            dropout_module = branch.dropout_module
            if dropout_module is None:
                continue
            if getattr(dropout_module, "training", False) and float(getattr(dropout_module, "p", 0.0)) > 0.0:
                return True
        return False

    @contextmanager
    def _compiled_slot_state_context(self, states: Optional[Dict[str, CompiledLoRAState]]):
        previous = self.active_compiled_slot_states
        self.active_compiled_slot_states = states
        try:
            yield
        finally:
            self.active_compiled_slot_states = previous

    def _record_execution_timing(self, *, compiled: bool, elapsed_sec: float, batch_size: int) -> None:
        prefix = "compiled" if compiled else "multi_branch"
        self.execution_timing[f"{prefix}_forward_time_sec"] += max(0.0, float(elapsed_sec))
        self.execution_timing[f"{prefix}_forward_calls"] += 1.0
        self.execution_timing[f"{prefix}_samples"] += float(max(0, int(batch_size)))

    @contextmanager
    def _dropout_sampling_context(self, enabled: bool):
        if not enabled or not self.dropout_modules:
            yield
            return

        original_states = [(module, module.training) for module in self.dropout_modules]
        for module, _ in original_states:
            module.train(True)
        try:
            yield
        finally:
            for module, was_training in original_states:
                module.train(was_training)

    def _repeat_encoded_batch(self, sample: PreparedSample, batch_size: int) -> Dict[str, torch.Tensor]:
        return self._pack_encoded_batch([sample], [batch_size])

    def _encoded_pad_value(self, key: str) -> int:
        if key == "input_ids":
            pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
            if pad_token_id is not None:
                return int(pad_token_id)
        return 0

    def _pack_encoded_batch(
        self,
        samples: Sequence[PreparedSample],
        batch_sizes: Sequence[int],
    ) -> Dict[str, torch.Tensor]:
        if len(samples) != len(batch_sizes):
            raise ValueError(f"samples/batch_sizes mismatch: {len(samples)} vs {len(batch_sizes)}")
        if not samples:
            raise ValueError("At least one sample is required to build an encoded batch.")

        reference_keys = list(samples[0].encoded.keys())
        total_batch_size = sum(max(0, int(size)) for size in batch_sizes)
        if total_batch_size <= 0:
            raise ValueError("Packed encoded batch must contain at least one element.")

        encoded_batch: Dict[str, torch.Tensor] = {}
        for key in reference_keys:
            reference_value = samples[0].encoded[key]
            if reference_value.size(0) != 1:
                raise ValueError(
                    f"Prepared sample tensors must have leading batch size 1, got {key} with shape {tuple(reference_value.shape)}"
                )
            trailing_rank = reference_value.ndim - 1
            target_shape = [0] * trailing_rank
            for sample in samples:
                sample_keys = list(sample.encoded.keys())
                if sample_keys != reference_keys:
                    raise ValueError(f"Encoded key mismatch across samples: {sample_keys} vs {reference_keys}")
                value = sample.encoded[key]
                if value.size(0) != 1:
                    raise ValueError(
                        f"Prepared sample tensors must have leading batch size 1, got {key} with shape {tuple(value.shape)}"
                    )
                if value.ndim != reference_value.ndim:
                    raise ValueError(
                        f"Encoded tensor rank mismatch for key {key}: {tuple(value.shape)} vs {tuple(reference_value.shape)}"
                    )
                for dim_idx in range(trailing_rank):
                    target_shape[dim_idx] = max(target_shape[dim_idx], int(value.shape[dim_idx + 1]))

            pad_value = self._encoded_pad_value(key)
            packed = reference_value.new_full((total_batch_size, *target_shape), pad_value)

            offset = 0
            for sample, repeat_count in zip(samples, batch_sizes):
                repeat_count = int(repeat_count)
                if repeat_count <= 0:
                    continue
                value = sample.encoded[key]
                repeat_shape = [repeat_count] + [1] * (value.ndim - 1)
                repeated = value.repeat(*repeat_shape)
                target_slice = [slice(offset, offset + repeat_count)]
                target_slice.extend(slice(0, int(size)) for size in value.shape[1:])
                packed[tuple(target_slice)] = repeated
                offset += repeat_count
            encoded_batch[key] = packed
        return encoded_batch

    def _normalize_delta_tensor(self, deltas: Any) -> torch.Tensor:
        delta_tensor = torch.as_tensor(deltas, device=self.device, dtype=torch.float32)
        if delta_tensor.ndim == 1:
            delta_tensor = delta_tensor.unsqueeze(0)
        elif delta_tensor.ndim != 2:
            raise ValueError(f"deltas must be 1D or 2D, got {tuple(delta_tensor.shape)}")
        if int(delta_tensor.size(1)) != int(self.local_prior_weights.numel()):
            raise ValueError(
                f"delta dimension mismatch for task {self.task_name}: {delta_tensor.size(1)} vs {self.local_prior_weights.numel()}"
            )
        return delta_tensor

    def _target_baseline_alpha(self) -> torch.Tensor:
        alpha = self.local_prior_weights.detach().to(device=self.device, dtype=torch.float32).reshape(-1).clone()
        if int(alpha.numel()) <= 0:
            raise ValueError("local_prior_weights must not be empty.")
        return alpha / alpha.sum().clamp_min(1.0e-12)

    def _target_baseline_delta(self) -> torch.Tensor:
        prior = self.local_prior_weights.detach().to(device=self.device, dtype=torch.float32).reshape(-1)
        if int(prior.numel()) <= 0:
            raise ValueError("local_prior_weights must not be empty.")
        # In method.md, delta=0 is the target-dominant prior alpha^(0)(t).
        return prior.new_zeros(int(prior.numel()), dtype=torch.float32)

    def _reshape_context_major(
        self,
        tensor: torch.Tensor,
        *,
        context_size: int,
        candidate_count: int,
    ) -> torch.Tensor:
        reshaped = tensor.reshape(context_size, candidate_count, *tensor.shape[1:])
        dims = [1, 0] + list(range(2, reshaped.ndim))
        return reshaped.permute(*dims)

    def _build_grouped_eval_batch(
        self,
        alpha_groups: Sequence[torch.Tensor],
        samples: Sequence[PreparedSample],
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, List[Dict[str, int]]]:
        flat_samples: List[PreparedSample] = []
        repeat_counts: List[int] = []
        expanded_alpha_blocks: List[torch.Tensor] = []
        group_metas: List[Dict[str, int]] = []
        running_offset = 0

        for alpha_group, sample in zip(alpha_groups, samples):
            candidate_count = int(alpha_group.size(0))
            context_samples = self._context_samples_for(sample)
            context_size = max(1, len(context_samples))
            flat_samples.extend(context_samples)
            repeat_counts.extend([candidate_count] * context_size)
            expanded_alpha_blocks.append(
                alpha_group.unsqueeze(0).expand(context_size, -1, -1).reshape(context_size * candidate_count, -1)
            )
            group_batch_size = context_size * candidate_count
            group_metas.append(
                {
                    "offset": int(running_offset),
                    "context_size": int(context_size),
                    "candidate_count": int(candidate_count),
                    "group_batch_size": int(group_batch_size),
                }
            )
            running_offset += group_batch_size

        encoded_batch = self._pack_encoded_batch(flat_samples, repeat_counts)
        expanded_alpha = torch.cat(expanded_alpha_blocks, dim=0) if expanded_alpha_blocks else self.local_prior_weights.new_zeros((0, int(self.local_prior_weights.numel())))
        return encoded_batch, expanded_alpha, group_metas

    def _build_native_eval_batch(
        self,
        samples: Sequence[PreparedSample],
    ) -> Tuple[Dict[str, torch.Tensor], List[Dict[str, int]]]:
        flat_samples: List[PreparedSample] = []
        repeat_counts: List[int] = []
        group_metas: List[Dict[str, int]] = []
        running_offset = 0

        for sample in samples:
            context_samples = self._context_samples_for(sample)
            context_size = max(1, len(context_samples))
            flat_samples.extend(context_samples)
            repeat_counts.extend([1] * context_size)
            group_metas.append(
                {
                    "offset": int(running_offset),
                    "context_size": int(context_size),
                    "candidate_count": 1,
                    "group_batch_size": int(context_size),
                }
            )
            running_offset += context_size

        encoded_batch = self._pack_encoded_batch(flat_samples, repeat_counts)
        return encoded_batch, group_metas

    def _activate_target_adapter_if_possible(self) -> None:
        set_adapter = getattr(self.model, "set_adapter", None)
        if set_adapter is None:
            return
        try:
            set_adapter(self.target_adapter_alias)
        except Exception:
            pass

    def _evaluate_task_objective_groups(
        self,
        encoded_batch: Dict[str, torch.Tensor],
        alpha_batch: Optional[torch.Tensor],
        group_metas: Sequence[Dict[str, int]],
        *,
        stochastic_passes: Optional[int] = None,
        regression_mc_samples: Optional[int] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        batch_size = next(iter(encoded_batch.values())).size(0)
        weight_tensor: Optional[torch.Tensor] = None
        if alpha_batch is not None:
            weight_tensor = alpha_batch.detach().to(device=self.device, dtype=torch.float32)
            if weight_tensor.ndim != 2 or int(weight_tensor.size(0)) != int(batch_size):
                raise ValueError(
                    f"alpha_batch shape mismatch: expected ({batch_size}, local_set_size), got {tuple(weight_tensor.shape)}"
                )
        resolved_stochastic_passes, resolved_regression_mc_samples = self._resolve_eval_pass_counts(
            stochastic_passes=stochastic_passes,
            regression_mc_samples=regression_mc_samples,
        )

        task_groups: List[torch.Tensor] = []
        cons_groups: List[torch.Tensor] = []
        pred_groups: List[torch.Tensor] = []
        pred_confidence_groups: List[torch.Tensor] = []
        pred_margin_groups: List[torch.Tensor] = []
        using_compiled_execution = self.active_compiled_slot_states is not None
        execution_started_at = time.perf_counter()
        self.active_candidate_weights = weight_tensor
        try:
            if weight_tensor is None and self.active_compiled_slot_states is None:
                self._activate_target_adapter_if_possible()
            if is_regression_task(self.task_name):
                if self.regression_surrogate != "mc_dropout_variance":
                    raise ValueError(
                        f"Unsupported regression_surrogate={self.regression_surrogate!r}. "
                        "Currently only 'mc_dropout_variance' is implemented."
                    )
                prediction_samples: List[torch.Tensor] = []
                with self._dropout_sampling_context(enabled=resolved_regression_mc_samples > 1):
                    for _ in range(resolved_regression_mc_samples):
                        outputs = self.model(**encoded_batch)
                        prediction_samples.append(
                            outputs.logits.detach().to(dtype=torch.float32).reshape(batch_size, -1)[:, 0]
                        )
                packed_prediction_mean = torch.stack(prediction_samples, dim=0).mean(dim=0)
                packed_task = mc_regression_variance(prediction_samples)
                packed_cons = packed_task.new_zeros(packed_task.size(0), dtype=torch.float32)

                for meta in group_metas:
                    offset = int(meta["offset"])
                    group_batch_size = int(meta["group_batch_size"])
                    context_size = int(meta["context_size"])
                    candidate_count = int(meta["candidate_count"])
                    group_task_context = self._reshape_context_major(
                        packed_task[offset : offset + group_batch_size],
                        context_size=context_size,
                        candidate_count=candidate_count,
                    )
                    group_prediction_context = self._reshape_context_major(
                        packed_prediction_mean[offset : offset + group_batch_size],
                        context_size=context_size,
                        candidate_count=candidate_count,
                    )
                    task_groups.append(group_task_context.mean(dim=1))
                    cons_groups.append(group_task_context.new_zeros(candidate_count, dtype=torch.float32))
                    pred_groups.append(group_prediction_context[:, 0])
                    pred_confidence_groups.append(group_task_context.new_ones(candidate_count, dtype=torch.float32))
                    pred_margin_groups.append(group_task_context.new_zeros(candidate_count, dtype=torch.float32))
                return task_groups, cons_groups, pred_groups, pred_confidence_groups, pred_margin_groups

            prob_samples: List[torch.Tensor] = []
            entropy_samples: List[torch.Tensor] = []
            num_passes = resolved_stochastic_passes
            with self._dropout_sampling_context(enabled=num_passes > 1):
                for _ in range(num_passes):
                    outputs = self.model(**encoded_batch)
                    probs = probs_from_logits(
                        outputs.logits.detach().to(dtype=torch.float32),
                        temperature=self.entropy_temperature,
                    )
                    prob_samples.append(probs)
                    entropy_samples.append(entropy_from_probs(probs))

            packed_task = torch.stack(entropy_samples, dim=0).mean(dim=0)
            packed_cons = mean_pairwise_js_divergence(prob_samples)
            packed_mean_probs = torch.stack(prob_samples, dim=0).mean(dim=0)

            for meta in group_metas:
                offset = int(meta["offset"])
                group_batch_size = int(meta["group_batch_size"])
                context_size = int(meta["context_size"])
                candidate_count = int(meta["candidate_count"])

                group_task_context = self._reshape_context_major(
                    packed_task[offset : offset + group_batch_size],
                    context_size=context_size,
                    candidate_count=candidate_count,
                )
                group_cons_context = self._reshape_context_major(
                    packed_cons[offset : offset + group_batch_size],
                    context_size=context_size,
                    candidate_count=candidate_count,
                )
                group_prob_context = self._reshape_context_major(
                    packed_mean_probs[offset : offset + group_batch_size],
                    context_size=context_size,
                    candidate_count=candidate_count,
                )

                if self.task_family == "corr":
                    positive_probs = (
                        group_prob_context[..., 1]
                        if int(group_prob_context.size(-1)) > 1
                        else group_prob_context[..., 0]
                    )
                    balance_term = (positive_probs.mean(dim=1) - float(self.cola_class_prior)) ** 2
                    task_groups.append(group_task_context.mean(dim=1) + self.cola_balance_weight * balance_term)
                    cons_groups.append(group_cons_context.mean(dim=1))
                else:
                    task_groups.append(group_task_context[:, 0])
                    cons_groups.append(group_cons_context[:, 0])

                main_probs = group_prob_context[:, 0, :]
                pred_groups.append(torch.argmax(main_probs, dim=-1).to(dtype=torch.float32))
                top_values = torch.topk(main_probs, k=min(2, int(main_probs.size(-1))), dim=-1).values
                pred_confidence_groups.append(top_values[:, 0].to(dtype=torch.float32))
                if int(top_values.size(-1)) > 1:
                    pred_margin_groups.append((top_values[:, 0] - top_values[:, 1]).to(dtype=torch.float32))
                else:
                    pred_margin_groups.append(top_values[:, 0].to(dtype=torch.float32))
            return task_groups, cons_groups, pred_groups, pred_confidence_groups, pred_margin_groups
        finally:
            self._record_execution_timing(
                compiled=using_compiled_execution,
                elapsed_sec=time.perf_counter() - execution_started_at,
                batch_size=batch_size,
            )
            self.active_candidate_weights = None

    def _evaluate_prior_baseline_raw_groups(
        self,
        samples: Sequence[PreparedSample],
        *,
        return_weights: bool = False,
        stochastic_passes: Optional[int] = None,
        regression_mc_samples: Optional[int] = None,
    ) -> List[List[Dict[str, Any]]]:
        if not samples:
            return []

        baseline_alpha = self._target_baseline_alpha().unsqueeze(0)
        alpha_groups = [baseline_alpha.clone() for _ in samples]
        return self._evaluate_raw_grouped_from_alphas(
            alpha_groups=alpha_groups,
            samples=samples,
            return_weights=return_weights,
            stochastic_passes=stochastic_passes,
            regression_mc_samples=regression_mc_samples,
        )

    def _evaluate_raw_grouped_from_alphas(
        self,
        alpha_groups: Sequence[torch.Tensor],
        samples: Sequence[PreparedSample],
        *,
        return_weights: bool = False,
        stochastic_passes: Optional[int] = None,
        regression_mc_samples: Optional[int] = None,
    ) -> List[List[Dict[str, Any]]]:
        if len(alpha_groups) != len(samples):
            raise ValueError(f"alpha_groups/samples mismatch: {len(alpha_groups)} vs {len(samples)}")
        if not samples:
            return []

        normalized_alpha_groups: List[torch.Tensor] = []
        local_set_size = int(self.local_prior_weights.numel())
        for alpha_group in alpha_groups:
            alpha_tensor = torch.as_tensor(alpha_group, device=self.device, dtype=torch.float32)
            if alpha_tensor.ndim == 1:
                alpha_tensor = alpha_tensor.unsqueeze(0)
            elif alpha_tensor.ndim != 2:
                raise ValueError(f"alpha_group must be 1D or 2D, got {tuple(alpha_tensor.shape)}")
            if int(alpha_tensor.size(1)) != local_set_size:
                raise ValueError(
                    f"alpha dimension mismatch for task {self.task_name}: {alpha_tensor.size(1)} vs {local_set_size}"
                )
            alpha_tensor = alpha_tensor.clamp_min(0.0)
            alpha_sums = alpha_tensor.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
            normalized_alpha_groups.append(alpha_tensor / alpha_sums)

        prior_groups = [kl_to_prior(alpha_group, self.local_prior_weights) for alpha_group in normalized_alpha_groups]
        dist_groups = [
            mahalanobis_to_target(
                local_barycenters(alpha_group, self.local_anchor_matrix),
                self.target_anchor,
                self.local_precision,
            )
            for alpha_group in normalized_alpha_groups
        ]

        resolved_stochastic_passes, resolved_regression_mc_samples = self._resolve_eval_pass_counts(
            stochastic_passes=stochastic_passes,
            regression_mc_samples=regression_mc_samples,
        )
        deterministic_execution = resolved_stochastic_passes == 1 and resolved_regression_mc_samples == 1
        if self.execution_mode == "collapse_cat" and deterministic_execution:
            encoded_batch, expanded_alpha, group_metas = self._build_grouped_eval_batch(normalized_alpha_groups, samples)
            with self._compiled_slot_state_context(self.exact_cat_slot_states):
                task_groups, cons_groups, pred_groups, pred_confidence_groups, pred_margin_groups = self._evaluate_task_objective_groups(
                    encoded_batch=encoded_batch,
                    alpha_batch=expanded_alpha,
                    group_metas=group_metas,
                    stochastic_passes=resolved_stochastic_passes,
                    regression_mc_samples=resolved_regression_mc_samples,
                )
        else:
            encoded_batch, expanded_alpha, group_metas = self._build_grouped_eval_batch(normalized_alpha_groups, samples)
            task_groups, cons_groups, pred_groups, pred_confidence_groups, pred_margin_groups = self._evaluate_task_objective_groups(
                encoded_batch=encoded_batch,
                alpha_batch=expanded_alpha,
                group_metas=group_metas,
                stochastic_passes=resolved_stochastic_passes,
                regression_mc_samples=resolved_regression_mc_samples,
            )

        grouped_results: List[List[Dict[str, Any]]] = []
        for alpha_group, prior_group, dist_group, task_group, cons_group, pred_group, pred_confidence_group, pred_margin_group in zip(
            normalized_alpha_groups,
            prior_groups,
            dist_groups,
            task_groups,
            cons_groups,
            pred_groups,
            pred_confidence_groups,
            pred_margin_groups,
        ):
            current_group: List[Dict[str, Any]] = []
            for candidate_idx in range(int(alpha_group.size(0))):
                result: Dict[str, Any] = {
                    "task_energy_raw": float(task_group[candidate_idx].item()),
                    "cons_energy_raw": float(cons_group[candidate_idx].item()),
                    "prior_energy_raw": float(prior_group[candidate_idx].item()),
                    "dist_energy_raw": float(dist_group[candidate_idx].item()),
                    "prediction": float(pred_group[candidate_idx].item()),
                    "prediction_confidence": float(pred_confidence_group[candidate_idx].item()),
                    "prediction_margin": float(pred_margin_group[candidate_idx].item()),
                }
                if return_weights:
                    result["weights"] = {
                        task_name: float(weight)
                        for task_name, weight in zip(
                            self.local_task_names,
                            alpha_group[candidate_idx].detach().cpu().tolist(),
                        )
                    }
                current_group.append(result)
            grouped_results.append(current_group)
        return grouped_results

    def _evaluate_raw_grouped(
        self,
        delta_groups: Sequence[Any],
        samples: Sequence[PreparedSample],
        *,
        return_weights: bool = False,
        stochastic_passes: Optional[int] = None,
        regression_mc_samples: Optional[int] = None,
    ) -> List[List[Dict[str, Any]]]:
        if len(delta_groups) != len(samples):
            raise ValueError(f"delta_groups/samples mismatch: {len(delta_groups)} vs {len(samples)}")
        if not samples:
            return []

        normalized_groups = [self._normalize_delta_tensor(deltas) for deltas in delta_groups]
        alpha_groups = [alpha_from_delta(delta_tensor, self.local_prior_weights) for delta_tensor in normalized_groups]
        return self._evaluate_raw_grouped_from_alphas(
            alpha_groups=alpha_groups,
            samples=samples,
            return_weights=return_weights,
            stochastic_passes=stochastic_passes,
            regression_mc_samples=regression_mc_samples,
        )

    def _baseline_raw_groups(
        self,
        samples: Sequence[PreparedSample],
        *,
        stochastic_passes: Optional[int] = None,
        regression_mc_samples: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        cache_namespace = self._baseline_cache_namespace(
            stochastic_passes=stochastic_passes,
            regression_mc_samples=regression_mc_samples,
        )
        cache = self.baseline_eval_caches.setdefault(cache_namespace, {})
        missing_samples = [sample for sample in samples if sample.sample_id not in cache]
        if missing_samples:
            baseline_groups = self._evaluate_prior_baseline_raw_groups(
                missing_samples,
                return_weights=True,
                stochastic_passes=stochastic_passes,
                regression_mc_samples=regression_mc_samples,
            )
            for sample, baseline_group in zip(missing_samples, baseline_groups):
                cache[sample.sample_id] = dict(baseline_group[0])
        return [dict(cache[sample.sample_id]) for sample in samples]

    def _baseline_eval_groups(
        self,
        samples: Sequence[PreparedSample],
        *,
        return_weights: bool = True,
        return_breakdown: bool = True,
        return_prediction: bool = True,
        stochastic_passes: Optional[int] = None,
        regression_mc_samples: Optional[int] = None,
    ) -> List[List[Dict[str, Any]]]:
        baseline_raw_groups = self._baseline_raw_groups(
            samples,
            stochastic_passes=stochastic_passes,
            regression_mc_samples=regression_mc_samples,
        )
        baseline_alpha = self._target_baseline_alpha().unsqueeze(0)
        alpha_groups = [baseline_alpha.clone() for _ in samples]
        raw_result_groups = [[dict(item)] for item in baseline_raw_groups]
        return self._build_eval_results(
            alpha_groups=alpha_groups,
            raw_result_groups=raw_result_groups,
            baseline_raw_groups=baseline_raw_groups,
            return_weights=return_weights,
            return_breakdown=return_breakdown,
            return_prediction=return_prediction,
        )

    def _resolve_term_scale(
        self,
        *,
        baseline_value: float,
        candidate_values: torch.Tensor,
    ) -> float:
        values = torch.cat(
            [
                candidate_values.new_tensor([float(baseline_value)], dtype=torch.float32),
                candidate_values.detach().to(dtype=torch.float32).reshape(-1),
            ],
            dim=0,
        )
        return _resolve_scale_from_values(
            values,
            mode=self.normalization_scale_mode,
            min_scale=self.normalization_min_scale,
        )

    def _build_eval_results(
        self,
        *,
        alpha_groups: Sequence[torch.Tensor],
        raw_result_groups: Sequence[List[Dict[str, Any]]],
        baseline_raw_groups: Sequence[Dict[str, Any]],
        return_weights: bool,
        return_breakdown: bool,
        return_prediction: bool,
    ) -> List[List[Dict[str, Any]]]:
        grouped_results: List[List[Dict[str, Any]]] = []

        for alpha_group, raw_results, baseline_raw in zip(alpha_groups, raw_result_groups, baseline_raw_groups):
            task_values = torch.tensor(
                [float(item["task_energy_raw"]) for item in raw_results],
                device=self.device,
                dtype=torch.float32,
            )
            prior_values = torch.tensor(
                [float(item["prior_energy_raw"]) for item in raw_results],
                device=self.device,
                dtype=torch.float32,
            )
            dist_values = torch.tensor(
                [float(item["dist_energy_raw"]) for item in raw_results],
                device=self.device,
                dtype=torch.float32,
            )
            cons_values = torch.tensor(
                [float(item["cons_energy_raw"]) for item in raw_results],
                device=self.device,
                dtype=torch.float32,
            )

            baseline_task = float(baseline_raw["task_energy_raw"])
            baseline_prior = float(baseline_raw["prior_energy_raw"])
            baseline_dist = float(baseline_raw["dist_energy_raw"])
            baseline_cons = float(baseline_raw["cons_energy_raw"])

            task_scale = self._resolve_term_scale(baseline_value=baseline_task, candidate_values=task_values)
            prior_scale = self._resolve_term_scale(baseline_value=baseline_prior, candidate_values=prior_values)
            dist_scale = self._resolve_term_scale(baseline_value=baseline_dist, candidate_values=dist_values)
            cons_scale = self._resolve_term_scale(baseline_value=baseline_cons, candidate_values=cons_values)

            normalized_task = (task_values - baseline_task) / task_scale
            prior_violation = (prior_values - self.prior_constraint_threshold) / prior_scale
            dist_violation = (dist_values - self.dist_constraint_threshold) / dist_scale
            if self.task_family == "reg":
                cons_violation = torch.zeros_like(normalized_task)
            else:
                cons_violation = (cons_values - self.cons_constraint_threshold) / cons_scale

            positive_prior = torch.clamp(prior_violation, min=0.0)
            positive_dist = torch.clamp(dist_violation, min=0.0)
            positive_cons = torch.clamp(cons_violation, min=0.0)

            prior_penalty = self.lagrange_prior * positive_prior + 0.5 * self.penalty_rho * (positive_prior ** 2)
            dist_penalty = self.lagrange_dist * positive_dist + 0.5 * self.penalty_rho * (positive_dist ** 2)
            cons_penalty = self.lagrange_cons * positive_cons + 0.5 * self.penalty_rho * (positive_cons ** 2)
            if self.task_family == "reg":
                cons_penalty = torch.zeros_like(prior_penalty)

            total_energy = normalized_task + prior_penalty + dist_penalty + cons_penalty
            if self.task_family == "reg":
                max_violation = torch.maximum(prior_violation, dist_violation)
            else:
                max_violation = torch.maximum(torch.maximum(prior_violation, dist_violation), cons_violation)

            current_group: List[Dict[str, Any]] = []
            for idx in range(len(raw_results)):
                result: Dict[str, Any] = {
                    "energy": float(total_energy[idx].item()),
                    "max_constraint_violation": float(max_violation[idx].item()),
                }
                if return_prediction:
                    result["prediction"] = float(raw_results[idx]["prediction"])
                    if "prediction_confidence" in raw_results[idx]:
                        result["prediction_confidence"] = float(raw_results[idx]["prediction_confidence"])
                    if "prediction_margin" in raw_results[idx]:
                        result["prediction_margin"] = float(raw_results[idx]["prediction_margin"])
                if return_breakdown:
                    result["task_energy"] = float(task_values[idx].item())
                    result["normalized_task_energy"] = float(normalized_task[idx].item())
                    result["cons_energy"] = float(cons_values[idx].item())
                    result["prior_energy"] = float(prior_values[idx].item())
                    result["dist_energy"] = float(dist_values[idx].item())
                    result["cons_violation"] = float(cons_violation[idx].item())
                    result["prior_violation"] = float(prior_violation[idx].item())
                    result["dist_violation"] = float(dist_violation[idx].item())
                    result["cons_penalty"] = float(cons_penalty[idx].item())
                    result["prior_penalty"] = float(prior_penalty[idx].item())
                    result["dist_penalty"] = float(dist_penalty[idx].item())
                if return_weights:
                    weights = raw_results[idx].get("weights")
                    if weights is None:
                        weights = {
                            task_name: float(weight)
                            for task_name, weight in zip(
                                self.local_task_names,
                                alpha_group[idx].detach().cpu().tolist(),
                            )
                        }
                    result["weights"] = weights
                current_group.append(result)
            grouped_results.append(current_group)
        return grouped_results

    @torch.no_grad()
    def evaluate_delta(
        self,
        delta: Any,
        sample: PreparedSample,
        return_weights: bool = True,
        return_breakdown: bool = True,
        return_prediction: bool = True,
        stochastic_passes: Optional[int] = None,
        regression_mc_samples: Optional[int] = None,
    ) -> Dict[str, Any]:
        return self.evaluate_deltas(
            deltas=delta,
            sample=sample,
            return_weights=return_weights,
            return_breakdown=return_breakdown,
            return_prediction=return_prediction,
            stochastic_passes=stochastic_passes,
            regression_mc_samples=regression_mc_samples,
        )[0]

    @torch.no_grad()
    def evaluate_deltas(
        self,
        deltas: Any,
        sample: PreparedSample,
        return_weights: bool = True,
        return_breakdown: bool = True,
        return_prediction: bool = True,
        stochastic_passes: Optional[int] = None,
        regression_mc_samples: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        return self.evaluate_grouped_deltas(
            delta_groups=[deltas],
            samples=[sample],
            return_weights=return_weights,
            return_breakdown=return_breakdown,
            return_prediction=return_prediction,
            stochastic_passes=stochastic_passes,
            regression_mc_samples=regression_mc_samples,
        )[0]

    @torch.no_grad()
    def evaluate_grouped_deltas(
        self,
        delta_groups: Sequence[Any],
        samples: Sequence[PreparedSample],
        return_weights: bool = True,
        return_breakdown: bool = True,
        return_prediction: bool = True,
        stochastic_passes: Optional[int] = None,
        regression_mc_samples: Optional[int] = None,
    ) -> List[List[Dict[str, Any]]]:
        if len(delta_groups) != len(samples):
            raise ValueError(f"delta_groups/samples mismatch: {len(delta_groups)} vs {len(samples)}")
        if not samples:
            return []

        normalized_groups = [self._normalize_delta_tensor(deltas) for deltas in delta_groups]
        alpha_groups = [alpha_from_delta(delta_tensor, self.local_prior_weights) for delta_tensor in normalized_groups]
        baseline_raw_groups = self._baseline_raw_groups(
            samples,
            stochastic_passes=stochastic_passes,
            regression_mc_samples=regression_mc_samples,
        )
        raw_result_groups = self._evaluate_raw_grouped(
            delta_groups=delta_groups,
            samples=samples,
            return_weights=return_weights,
            stochastic_passes=stochastic_passes,
            regression_mc_samples=regression_mc_samples,
        )
        return self._build_eval_results(
            alpha_groups=alpha_groups,
            raw_result_groups=raw_result_groups,
            baseline_raw_groups=baseline_raw_groups,
            return_weights=return_weights,
            return_breakdown=return_breakdown,
            return_prediction=return_prediction,
        )


def _default_results_dir(config: Dict[str, Any], task_name: str) -> str:
    base_dir = resolve_runtime_output_root(config)
    return os.path.abspath(os.path.join(base_dir, normalize_task_name(task_name)))


def _progress_metric_key(metric_name: str) -> str:
    return {
        "accuracy": "acc",
        "f1": "f1",
        "combined_score": "combined",
        "matthews_correlation": "mcc",
        "pearson": "pearson",
        "spearmanr": "spearman",
    }.get(str(metric_name), str(metric_name))


def _build_progress_postfix(
    task_name: str,
    labels: Sequence[float],
    predictions: Sequence[float],
    metric_cfg: Dict[str, Any],
    correct: int,
    total: int,
) -> Dict[str, str]:
    postfix: Dict[str, str] = {}
    if total <= 0:
        return postfix

    metrics = compute_glue_metrics(
        task_name=task_name,
        labels=labels,
        predictions=predictions,
        metric_cfg=metric_cfg,
    )
    primary_metric_name = str(metric_cfg.get("primary", "accuracy"))

    if not is_regression_task(task_name):
        if primary_metric_name in metrics:
            postfix[_progress_metric_key(primary_metric_name)] = f"{metrics[primary_metric_name]:.4f}"
        if primary_metric_name in {"accuracy", "combined_score"}:
            postfix["acc"] = f"{(correct / total):.4f}"
        if "f1" in metrics:
            postfix["f1"] = f"{metrics['f1']:.4f}"
    else:
        if "pearson" in metrics:
            postfix["pearson"] = f"{metrics['pearson']:.4f}"
        if "spearmanr" in metrics:
            postfix["spearman"] = f"{metrics['spearmanr']:.4f}"
        if "combined_score" in metrics:
            postfix["combined"] = f"{metrics['combined_score']:.4f}"

    postfix["labeled"] = str(total)
    return postfix


def _compact_sample_result_record(result: SampleSearchResult, top_k_weights: int = 3) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        "sample_id": int(result.sample_id),
        "label": None if result.label is None else float(result.label),
        "prediction": float(result.prediction),
        "baseline_prediction": float(result.baseline_prediction),
        "bank_task_name": str(result.bank_task_name),
        "best_energy": float(result.best_energy),
        "baseline_energy": float(result.baseline_energy),
        "search_attempted": bool(result.search_attempted),
        "search_accepted": bool(result.search_accepted),
        "used_prior_fallback": bool(result.used_prior_fallback),
        "accepted_search": bool(result.accepted_search),
        "energy_improvement": float(result.energy_improvement),
        "delta": [float(value) for value in result.delta],
        "weights": {str(task): float(weight) for task, weight in result.weights.items()},
        "prior_weights": {str(task): float(weight) for task, weight in result.prior_weights.items()},
        "alpha_shift_l2": float(result.alpha_shift_l2),
        "anchor_shift_l2": float(result.anchor_shift_l2),
        "task_energy": float(result.task_energy),
        "baseline_task_energy": float(result.baseline_task_energy),
        "normalized_task_energy": float(result.normalized_task_energy),
        "baseline_normalized_task_energy": float(result.baseline_normalized_task_energy),
        "cons_energy": float(result.cons_energy),
        "baseline_cons_energy": float(result.baseline_cons_energy),
        "prior_energy": float(result.prior_energy),
        "baseline_prior_energy": float(result.baseline_prior_energy),
        "dist_energy": float(result.dist_energy),
        "baseline_dist_energy": float(result.baseline_dist_energy),
        "cons_violation": float(result.cons_violation),
        "baseline_cons_violation": float(result.baseline_cons_violation),
        "prior_violation": float(result.prior_violation),
        "baseline_prior_violation": float(result.baseline_prior_violation),
        "dist_violation": float(result.dist_violation),
        "baseline_dist_violation": float(result.baseline_dist_violation),
        "cons_penalty": float(result.cons_penalty),
        "prior_penalty": float(result.prior_penalty),
        "dist_penalty": float(result.dist_penalty),
        "max_constraint_violation": float(result.max_constraint_violation),
        "baseline_max_constraint_violation": float(result.baseline_max_constraint_violation),
        "stage1_num_steps": int(result.stage1_num_steps),
        "stage2_num_steps": int(result.stage2_num_steps),
        "stage1_stopped_early": bool(result.stage1_stopped_early),
        "stage2_stopped_early": bool(result.stage2_stopped_early),
        "stage1_stop_reason": str(result.stage1_stop_reason),
        "stage2_stop_reason": str(result.stage2_stop_reason),
    }

    stage1_trace = _compact_stage_trace(result.stage1_history, stage_name="stage1")
    stage2_trace = _compact_stage_trace(result.stage2_history, stage_name="stage2")
    if stage1_trace or stage2_trace:
        record["search_trace_available"] = True
        record["stage1_trace"] = stage1_trace
        record["stage2_trace"] = stage2_trace

    if result.weights and top_k_weights > 0:
        ranked_weights = sorted(result.weights.items(), key=lambda item: item[1], reverse=True)
        top_weights = {str(task): float(weight) for task, weight in ranked_weights[:top_k_weights]}
        dominant_task, dominant_weight = ranked_weights[0]
        record["dominant_task"] = str(dominant_task)
        record["dominant_weight"] = float(dominant_weight)
        record["top_weights"] = top_weights

    return record


def _stage_config(online_cfg: Dict[str, Any], stage_name: str) -> Dict[str, Any]:
    prefix = str(stage_name).strip().lower()
    return {
        "sigma": float(online_cfg.get(f"{prefix}_sigma", 0.5 if prefix == "stage1" else 0.1)),
        "popsize": int(online_cfg.get(f"{prefix}_popsize", 8 if prefix == "stage1" else 6)),
        "max_steps": int(online_cfg.get(f"{prefix}_max_steps", 4)),
        "early_stop_patience": max(0, int(online_cfg.get(f"{prefix}_early_stop_patience", 2))),
        "early_stop_min_delta": max(0.0, float(online_cfg.get(f"{prefix}_early_stop_min_delta", 1.0e-4))),
    }


def _history_record_from_torch_optimizer(
    *,
    optimizer: TorchCMAES,
    scores: torch.Tensor,
    candidates: torch.Tensor,
    eval_results: Sequence[Dict[str, Any]],
    step_best_idx: int,
    step: int,
    step_best_score: float,
    best_score: float,
    improved: bool,
    no_improve_steps: int,
) -> Dict[str, object]:
    energies = [float(item["energy"]) for item in eval_results]
    mean_energy = float(np.mean(np.asarray(energies, dtype=np.float64))) if energies else float(step_best_score)
    best_eval = dict(eval_results[step_best_idx]) if eval_results else {}
    return {
        "step": int(step),
        "mean": optimizer.mean.detach().cpu().to(torch.float64).tolist(),
        "sigma": float(optimizer.sigma),
        "scores": scores.detach().cpu().to(torch.float64).tolist(),
        "candidates": candidates.detach().cpu().to(torch.float64).tolist(),
        "population_size": int(len(eval_results)),
        "step_best_score": float(step_best_score),
        "global_best_score": float(best_score),
        "mean_energy": mean_energy,
        "best_energy": float(best_eval.get("energy", step_best_score)),
        "best_prediction": float(best_eval["prediction"]) if "prediction" in best_eval else None,
        "best_task_energy": float(best_eval.get("task_energy", 0.0)),
        "best_prior_energy": float(best_eval.get("prior_energy", 0.0)),
        "best_dist_energy": float(best_eval.get("dist_energy", 0.0)),
        "best_cons_energy": float(best_eval.get("cons_energy", 0.0)),
        "best_prior_violation": float(best_eval.get("prior_violation", 0.0)),
        "best_dist_violation": float(best_eval.get("dist_violation", 0.0)),
        "best_cons_violation": float(best_eval.get("cons_violation", 0.0)),
        "best_max_constraint_violation": float(best_eval.get("max_constraint_violation", 0.0)),
        "improved": bool(improved),
        "no_improve_steps": int(no_improve_steps),
    }


def _compact_stage_trace(stage_history: Sequence[Dict[str, Any]], stage_name: str) -> List[Dict[str, Any]]:
    trace: List[Dict[str, Any]] = []
    for record in stage_history:
        trace.append(
            {
                "stage": str(stage_name),
                "local_step": int(record.get("step", 0)),
                "population_size": int(record.get("population_size", len(record.get("scores") or []))),
                "sigma": float(record.get("sigma", 0.0)),
                "history_step_best_score": float(record.get("step_best_score", 0.0)),
                "history_global_best_score": float(record.get("global_best_score", 0.0)),
                "mean_energy": float(record.get("mean_energy", record.get("step_best_score", 0.0))),
                "best_energy": float(record.get("best_energy", record.get("step_best_score", 0.0))),
                "best_prediction": (
                    None
                    if record.get("best_prediction") is None
                    else float(record.get("best_prediction"))
                ),
                "best_task_energy": float(record.get("best_task_energy", 0.0)),
                "best_prior_energy": float(record.get("best_prior_energy", 0.0)),
                "best_dist_energy": float(record.get("best_dist_energy", 0.0)),
                "best_cons_energy": float(record.get("best_cons_energy", 0.0)),
                "best_prior_violation": float(record.get("best_prior_violation", 0.0)),
                "best_dist_violation": float(record.get("best_dist_violation", 0.0)),
                "best_cons_violation": float(record.get("best_cons_violation", 0.0)),
                "best_max_constraint_violation": float(record.get("best_max_constraint_violation", 0.0)),
                "improved": bool(record.get("improved", False)),
                "no_improve_steps": int(record.get("no_improve_steps", 0)),
            }
        )
    return trace


def _optimize_cmaes_group(
    *,
    runtime: "TargetTaskRuntime",
    samples: Sequence[PreparedSample],
    sample_indices: Sequence[int],
    init_means: Sequence[Any],
    stage_cfg: Dict[str, Any],
    base_seed: int,
    save_history: bool,
) -> List[CMAESResult]:
    if len(samples) != len(sample_indices) or len(samples) != len(init_means):
        raise ValueError(
            f"samples/sample_indices/init_means mismatch: {len(samples)} / {len(sample_indices)} / {len(init_means)}"
        )
    if not samples:
        return []

    init_tensors = [
        torch.as_tensor(init_mean, device=runtime.device, dtype=torch.float32).reshape(-1).clone()
        for init_mean in init_means
    ]
    optimizers = [
        TorchCMAES(
            mean=init_tensors[idx],
            sigma=stage_cfg["sigma"],
            popsize=stage_cfg["popsize"],
            seed=base_seed + int(sample_indices[idx]),
            device=runtime.device,
            dtype=torch.float32,
        )
        for idx in range(len(samples))
    ]

    best_points = [tensor.clone() for tensor in init_tensors]
    best_scores = [float("inf")] * len(samples)
    histories: List[List[Dict[str, object]]] = [[] for _ in samples]
    no_improve_steps = [0] * len(samples)
    executed_steps = [0] * len(samples)
    stopped_flags = [False] * len(samples)
    stop_reasons = ["max_steps"] * len(samples)

    max_steps = max(0, int(stage_cfg.get("max_steps", 0)))
    if max_steps <= 0:
        return [
            CMAESResult(
                best_point=best_points[idx].detach().cpu().to(torch.float64).numpy(),
                best_score=float(best_scores[idx]),
                final_mean=optimizers[idx].mean.detach().cpu().to(torch.float64).numpy(),
                final_sigma=float(optimizers[idx].sigma),
                num_steps=0,
                stopped_early=False,
                stop_reason="max_steps",
                history=histories[idx],
            )
            for idx in range(len(samples))
        ]

    candidate_chunk_size = runtime._resolve_candidate_batch_size(int(stage_cfg.get("popsize", 0)))
    early_stop_patience = max(0, int(stage_cfg.get("early_stop_patience", 0)))
    early_stop_min_delta = max(0.0, float(stage_cfg.get("early_stop_min_delta", 0.0)))

    for step in range(max_steps):
        active_indices = [idx for idx, stopped in enumerate(stopped_flags) if not stopped]
        if not active_indices:
            break

        candidate_groups = [optimizers[idx].ask() for idx in active_indices]
        score_groups = [
            torch.empty(int(candidates.size(0)), device=runtime.device, dtype=torch.float32)
            for candidates in candidate_groups
        ]
        eval_result_groups: Optional[List[List[Dict[str, Any]]]] = [[] for _ in candidate_groups] if save_history else None
        max_candidates = max(int(candidates.size(0)) for candidates in candidate_groups)

        for chunk_start in range(0, max_candidates, candidate_chunk_size):
            chunk_samples: List[PreparedSample] = []
            chunk_delta_groups: List[torch.Tensor] = []
            chunk_group_positions: List[int] = []
            for group_pos, sample_pos in enumerate(active_indices):
                candidates = candidate_groups[group_pos]
                if chunk_start >= int(candidates.size(0)):
                    continue
                candidate_chunk = candidates[chunk_start : chunk_start + candidate_chunk_size]
                if int(candidate_chunk.size(0)) <= 0:
                    continue
                chunk_samples.append(samples[sample_pos])
                chunk_delta_groups.append(candidate_chunk)
                chunk_group_positions.append(group_pos)

            if not chunk_delta_groups:
                continue

            chunk_result_groups = runtime.evaluate_grouped_deltas(
                delta_groups=chunk_delta_groups,
                samples=chunk_samples,
                return_weights=False,
                return_breakdown=save_history,
                return_prediction=save_history,
            )
            for group_pos, chunk_results in zip(chunk_group_positions, chunk_result_groups):
                chunk_scores = torch.as_tensor(
                    [float(item["energy"]) for item in chunk_results],
                    device=runtime.device,
                    dtype=torch.float32,
                )
                end = chunk_start + int(chunk_scores.numel())
                score_groups[group_pos][chunk_start:end] = chunk_scores
                if eval_result_groups is not None:
                    eval_result_groups[group_pos].extend(dict(item) for item in chunk_results)

        for group_pos, sample_pos in enumerate(active_indices):
            optimizer = optimizers[sample_pos]
            candidates = candidate_groups[group_pos]
            scores = score_groups[group_pos]
            executed_steps[sample_pos] = step + 1

            step_best_idx = int(torch.argmin(scores).item())
            step_best_score = float(scores[step_best_idx].item())
            improved = (not np.isfinite(best_scores[sample_pos])) or (
                step_best_score < best_scores[sample_pos] - early_stop_min_delta
            )
            if improved:
                best_scores[sample_pos] = step_best_score
                best_points[sample_pos] = candidates[step_best_idx].detach().clone()
                no_improve_steps[sample_pos] = 0
            else:
                no_improve_steps[sample_pos] += 1

            if save_history:
                histories[sample_pos].append(
                    _history_record_from_torch_optimizer(
                        optimizer=optimizer,
                        scores=scores,
                        candidates=candidates,
                        eval_results=eval_result_groups[group_pos] if eval_result_groups is not None else [],
                        step_best_idx=step_best_idx,
                        step=step,
                        step_best_score=step_best_score,
                        best_score=best_scores[sample_pos],
                        improved=improved,
                        no_improve_steps=no_improve_steps[sample_pos],
                    )
                )

            optimizer.tell(candidates, scores)
            if early_stop_patience > 0 and no_improve_steps[sample_pos] >= early_stop_patience:
                stopped_flags[sample_pos] = True
                stop_reasons[sample_pos] = "no_improvement"

    return [
        CMAESResult(
            best_point=best_points[idx].detach().cpu().to(torch.float64).numpy(),
            best_score=float(best_scores[idx]),
            final_mean=optimizers[idx].mean.detach().cpu().to(torch.float64).numpy(),
            final_sigma=float(optimizers[idx].sigma),
            num_steps=int(executed_steps[idx]),
            stopped_early=bool(stop_reasons[idx] != "max_steps"),
            stop_reason=str(stop_reasons[idx]),
            history=histories[idx],
        )
        for idx in range(len(samples))
    ]


def run_tta_eval(
    config: Dict[str, Any],
    artifacts: Optional[OfflineArtifacts] = None,
    artifacts_path: Optional[str] = None,
    task_name: Optional[str] = None,
) -> Dict[str, Any]:
    resolved_artifacts_path = os.path.abspath(artifacts_path) if artifacts_path else resolve_offline_artifacts_path(config)
    resolved_artifacts = artifacts or load_offline_artifacts(resolved_artifacts_path)
    resolved_task_name = task_name or config.get("runtime", {}).get("task_name")
    if not resolved_task_name:
        raise ValueError("runtime.task_name must be provided for TTA evaluation.")

    runtime = TargetTaskRuntime(config=config, artifacts=resolved_artifacts, task_name=resolved_task_name)
    offline_config_mismatch_keys = diff_offline_config(config, resolved_artifacts)
    offline_config_matches_current = len(offline_config_mismatch_keys) == 0
    output_dir = _default_results_dir(config, resolved_task_name)
    ensure_dir(output_dir)

    per_sample_path = os.path.join(output_dir, "per_sample_results.jsonl")
    summary_path = os.path.join(output_dir, "summary.json")
    remove_file_if_exists(per_sample_path)
    remove_file_if_exists(summary_path)

    is_regression = is_regression_task(resolved_task_name)
    primary_metric_name = str(runtime.metric_cfg.get("primary", "accuracy"))
    per_sample_top_k_weights = max(0, int(config.get("runtime", {}).get("per_sample_top_k_weights", 3)))
    online_cfg = dict(runtime.online_cfg or {})
    search_seed = int(online_cfg.get("seed", 42))
    stage1_cfg = _stage_config(online_cfg, "stage1")
    stage2_cfg = _stage_config(online_cfg, "stage2")
    save_history = bool(config.get("runtime", {}).get("save_history", True))

    total = 0
    correct = 0
    accepted_samples = 0
    search_attempted_samples = 0
    prior_fallback_samples = 0
    total_stage1_steps = 0
    total_stage2_steps = 0
    stage1_early_stopped = 0
    stage2_early_stopped = 0
    stage1_stop_reason_counts: Dict[str, int] = {}
    stage2_stop_reason_counts: Dict[str, int] = {}
    labeled_predictions: List[float] = []
    labeled_labels: List[float] = []
    average_weight_accumulator = {task_name: 0.0 for task_name in runtime.local_task_names}
    average_prior_weight_accumulator = {
        task_name: float(weight)
        for task_name, weight in zip(runtime.local_task_names, runtime.local_prior_weights.detach().cpu().tolist())
    }
    total_alpha_shift_l2 = 0.0
    total_anchor_shift_l2 = 0.0
    total_energy_improvement = 0.0
    total_max_constraint_violation = 0.0

    split_name = str(online_cfg.get("eval_split", "validation"))
    baseline_delta = runtime._target_baseline_delta()
    final_eval_stochastic_passes = runtime.final_eval_stochastic_passes
    final_eval_regression_mc_samples = runtime.final_eval_regression_mc_samples
    acceptance_recheck_stochastic_passes = runtime.acceptance_recheck_stochastic_passes
    acceptance_recheck_regression_mc_samples = runtime.acceptance_recheck_regression_mc_samples
    reuse_acceptance_eval_for_final = (
        runtime.acceptance_recheck_enabled
        and final_eval_stochastic_passes == acceptance_recheck_stochastic_passes
        and final_eval_regression_mc_samples == acceptance_recheck_regression_mc_samples
    )
    sample_progress = (
        tqdm(
            total=len(runtime.samples),
            desc=f"{normalize_task_name(resolved_task_name)}:{split_name}",
            unit="sample",
            leave=True,
        )
        if tqdm is not None
        else None
    )

    try:
        for group_start in range(0, len(runtime.samples), runtime.sample_batch_size):
            group_samples = runtime.samples[group_start : group_start + runtime.sample_batch_size]
            group_sample_indices = list(range(group_start, group_start + len(group_samples)))

            if runtime.sample_batch_size <= 1:
                stage1_results: List[CMAESResult] = []
                stage2_results: List[CMAESResult] = []
                for sample_index, sample in zip(group_sample_indices, group_samples):
                    def _objective(candidate: Any) -> float:
                        return float(
                            runtime.evaluate_delta(
                                candidate,
                                sample,
                                return_weights=False,
                                return_breakdown=False,
                                return_prediction=False,
                            )["energy"]
                        )

                    def _objective_batch(candidates: Any) -> List[float]:
                        batch_results = runtime.evaluate_deltas(
                            candidates,
                            sample,
                            return_weights=False,
                            return_breakdown=False,
                            return_prediction=False,
                        )
                        return [float(item["energy"]) for item in batch_results]

                    stage1_results.append(
                        optimize_cmaes(
                            objective_fn=_objective,
                            objective_batch_fn=_objective_batch,
                            init_mean=baseline_delta,
                            init_sigma=stage1_cfg["sigma"],
                            popsize=stage1_cfg["popsize"],
                            max_steps=stage1_cfg["max_steps"],
                            seed=search_seed + sample_index,
                            early_stop_patience=stage1_cfg["early_stop_patience"],
                            early_stop_min_delta=stage1_cfg["early_stop_min_delta"],
                            backend="torch" if runtime.device.type == "cuda" else "numpy",
                            device=runtime.device,
                            dtype=torch.float32,
                            record_history=save_history,
                        )
                    )
                stage2_results = []
                for sample_index, sample, stage1_result in zip(group_sample_indices, group_samples, stage1_results):
                    def _objective(candidate: Any) -> float:
                        return float(
                            runtime.evaluate_delta(
                                candidate,
                                sample,
                                return_weights=False,
                                return_breakdown=False,
                                return_prediction=False,
                            )["energy"]
                        )

                    def _objective_batch(candidates: Any) -> List[float]:
                        batch_results = runtime.evaluate_deltas(
                            candidates,
                            sample,
                            return_weights=False,
                            return_breakdown=False,
                            return_prediction=False,
                        )
                        return [float(item["energy"]) for item in batch_results]

                    stage2_results.append(
                        optimize_cmaes(
                            objective_fn=_objective,
                            objective_batch_fn=_objective_batch,
                            init_mean=torch.as_tensor(stage1_result.best_point, device=runtime.device, dtype=torch.float32),
                            init_sigma=stage2_cfg["sigma"],
                            popsize=stage2_cfg["popsize"],
                            max_steps=stage2_cfg["max_steps"],
                            seed=search_seed + 100000 + sample_index,
                            early_stop_patience=stage2_cfg["early_stop_patience"],
                            early_stop_min_delta=stage2_cfg["early_stop_min_delta"],
                            backend="torch" if runtime.device.type == "cuda" else "numpy",
                            device=runtime.device,
                            dtype=torch.float32,
                            record_history=save_history,
                        )
                    )
            else:
                stage1_results = _optimize_cmaes_group(
                    runtime=runtime,
                    samples=group_samples,
                    sample_indices=group_sample_indices,
                    init_means=[baseline_delta for _ in group_samples],
                    stage_cfg=stage1_cfg,
                    base_seed=search_seed,
                    save_history=save_history,
                )
                stage2_results = _optimize_cmaes_group(
                    runtime=runtime,
                    samples=group_samples,
                    sample_indices=group_sample_indices,
                    init_means=[
                        torch.as_tensor(stage1_result.best_point, device=runtime.device, dtype=torch.float32)
                        for stage1_result in stage1_results
                    ],
                    stage_cfg=stage2_cfg,
                    base_seed=search_seed + 100000,
                    save_history=save_history,
                )

            best_candidate_tensors: List[torch.Tensor] = []
            for stage1_result, stage2_result in zip(stage1_results, stage2_results):
                chosen_candidate = stage1_result.best_point if stage1_result.best_score <= stage2_result.best_score else stage2_result.best_point
                best_candidate_tensors.append(torch.as_tensor(chosen_candidate, device=runtime.device, dtype=torch.float32))

            if runtime.acceptance_recheck_enabled:
                acceptance_baseline_eval_groups = runtime._baseline_eval_groups(
                    group_samples,
                    stochastic_passes=acceptance_recheck_stochastic_passes,
                    regression_mc_samples=acceptance_recheck_regression_mc_samples,
                )
                acceptance_best_eval_groups = runtime.evaluate_grouped_deltas(
                    delta_groups=best_candidate_tensors,
                    samples=group_samples,
                    stochastic_passes=acceptance_recheck_stochastic_passes,
                    regression_mc_samples=acceptance_recheck_regression_mc_samples,
                )
            else:
                acceptance_baseline_eval_groups = runtime._baseline_eval_groups(group_samples)
                acceptance_best_eval_groups = runtime.evaluate_grouped_deltas(
                    delta_groups=best_candidate_tensors,
                    samples=group_samples,
                )

            if reuse_acceptance_eval_for_final:
                final_baseline_eval_groups = acceptance_baseline_eval_groups
                final_best_eval_groups = acceptance_best_eval_groups
            else:
                final_baseline_eval_groups = runtime._baseline_eval_groups(
                    group_samples,
                    stochastic_passes=final_eval_stochastic_passes,
                    regression_mc_samples=final_eval_regression_mc_samples,
                )
                final_best_eval_groups = runtime.evaluate_grouped_deltas(
                    delta_groups=best_candidate_tensors,
                    samples=group_samples,
                    stochastic_passes=final_eval_stochastic_passes,
                    regression_mc_samples=final_eval_regression_mc_samples,
                )

            for sample, stage1_result, stage2_result, acceptance_baseline_eval_group, acceptance_best_eval_group, final_baseline_eval_group, final_best_eval_group, best_candidate_tensor in zip(
                group_samples,
                stage1_results,
                stage2_results,
                acceptance_baseline_eval_groups,
                acceptance_best_eval_groups,
                final_baseline_eval_groups,
                final_best_eval_groups,
                best_candidate_tensors,
            ):
                total_stage1_steps += int(stage1_result.num_steps)
                total_stage2_steps += int(stage2_result.num_steps)
                if stage1_result.stopped_early:
                    stage1_early_stopped += 1
                if stage2_result.stopped_early:
                    stage2_early_stopped += 1
                stage1_stop_reason_counts[stage1_result.stop_reason] = stage1_stop_reason_counts.get(stage1_result.stop_reason, 0) + 1
                stage2_stop_reason_counts[stage2_result.stop_reason] = stage2_stop_reason_counts.get(stage2_result.stop_reason, 0) + 1

                acceptance_baseline_eval = acceptance_baseline_eval_group[0]
                acceptance_best_eval = acceptance_best_eval_group[0]
                final_baseline_eval = final_baseline_eval_group[0]
                final_best_eval = final_best_eval_group[0]
                energy_improvement = float(acceptance_baseline_eval["energy"] - acceptance_best_eval["energy"])
                best_max_constraint_violation = float(acceptance_best_eval.get("max_constraint_violation", 0.0))
                accepted_search = bool(
                    energy_improvement > runtime.acceptance_margin
                    and best_max_constraint_violation <= runtime.feasibility_threshold
                )
                search_attempted = bool(int(stage1_result.num_steps) > 0 or int(stage2_result.num_steps) > 0)
                search_accepted = bool(accepted_search)
                used_prior_fallback = bool(not search_accepted)
                if search_attempted:
                    search_attempted_samples += 1
                if accepted_search:
                    accepted_samples += 1
                    final_delta = best_candidate_tensor.detach().clone()
                    final_eval = final_best_eval
                    final_alpha = alpha_from_delta(final_delta, runtime.local_prior_weights)
                else:
                    prior_fallback_samples += 1
                    final_delta = baseline_delta.detach().clone()
                    final_eval = final_baseline_eval
                    final_alpha = runtime._target_baseline_alpha()

                final_barycenter = local_barycenters(final_alpha, runtime.local_anchor_matrix)
                alpha_shift_l2 = float(torch.linalg.vector_norm(final_alpha - runtime.local_prior_weights).item())
                anchor_shift_l2 = float(torch.linalg.vector_norm(final_barycenter - runtime.target_anchor).item())
                prior_weight_dict = {
                    task_name: float(weight)
                    for task_name, weight in zip(runtime.local_task_names, runtime.local_prior_weights.detach().cpu().tolist())
                }
                final_weight_dict = {
                    task_name: float(weight)
                    for task_name, weight in zip(runtime.local_task_names, final_alpha.detach().cpu().tolist())
                }
                for task_name, weight in final_weight_dict.items():
                    average_weight_accumulator[task_name] = average_weight_accumulator.get(task_name, 0.0) + float(weight)
                total_alpha_shift_l2 += alpha_shift_l2
                total_anchor_shift_l2 += anchor_shift_l2
                total_energy_improvement += energy_improvement
                total_max_constraint_violation += float(final_eval.get("max_constraint_violation", 0.0))
                final_prediction = float(final_eval["prediction"])

                result = SampleSearchResult(
                    sample_id=sample.sample_id,
                    label=sample.label,
                    prediction=final_prediction if is_regression else int(final_prediction),
                    baseline_prediction=(
                        float(final_baseline_eval["prediction"])
                        if is_regression
                        else int(final_baseline_eval["prediction"])
                    ),
                    best_energy=float(final_eval["energy"]),
                    baseline_energy=float(final_baseline_eval["energy"]),
                    bank_task_name=str(runtime.bank_task_name),
                    search_attempted=search_attempted,
                    search_accepted=search_accepted,
                    used_prior_fallback=used_prior_fallback,
                    accepted_search=accepted_search,
                    energy_improvement=energy_improvement,
                    delta=[float(x) for x in final_delta.detach().cpu().reshape(-1).tolist()],
                    weights=final_weight_dict,
                    prior_weights=prior_weight_dict,
                    alpha_shift_l2=alpha_shift_l2,
                    anchor_shift_l2=anchor_shift_l2,
                    task_energy=float(final_eval["task_energy"]),
                    baseline_task_energy=float(final_baseline_eval["task_energy"]),
                    normalized_task_energy=float(final_eval.get("normalized_task_energy", final_eval["task_energy"])),
                    baseline_normalized_task_energy=float(
                        final_baseline_eval.get("normalized_task_energy", final_baseline_eval["task_energy"])
                    ),
                    cons_energy=float(final_eval.get("cons_energy", 0.0)),
                    baseline_cons_energy=float(final_baseline_eval.get("cons_energy", 0.0)),
                    prior_energy=float(final_eval.get("prior_energy", 0.0)),
                    baseline_prior_energy=float(final_baseline_eval.get("prior_energy", 0.0)),
                    dist_energy=float(final_eval.get("dist_energy", 0.0)),
                    baseline_dist_energy=float(final_baseline_eval.get("dist_energy", 0.0)),
                    cons_violation=float(final_eval.get("cons_violation", 0.0)),
                    baseline_cons_violation=float(final_baseline_eval.get("cons_violation", 0.0)),
                    prior_violation=float(final_eval.get("prior_violation", 0.0)),
                    baseline_prior_violation=float(final_baseline_eval.get("prior_violation", 0.0)),
                    dist_violation=float(final_eval.get("dist_violation", 0.0)),
                    baseline_dist_violation=float(final_baseline_eval.get("dist_violation", 0.0)),
                    cons_penalty=float(final_eval["cons_penalty"]),
                    prior_penalty=float(final_eval["prior_penalty"]),
                    dist_penalty=float(final_eval["dist_penalty"]),
                    max_constraint_violation=float(final_eval.get("max_constraint_violation", 0.0)),
                    baseline_max_constraint_violation=float(final_baseline_eval.get("max_constraint_violation", 0.0)),
                    stage1_num_steps=int(stage1_result.num_steps),
                    stage2_num_steps=int(stage2_result.num_steps),
                    stage1_stopped_early=bool(stage1_result.stopped_early),
                    stage2_stopped_early=bool(stage2_result.stopped_early),
                    stage1_stop_reason=str(stage1_result.stop_reason),
                    stage2_stop_reason=str(stage2_result.stop_reason),
                    stage1_history=stage1_result.history if save_history else [],
                    stage2_history=stage2_result.history if save_history else [],
                )

                if sample.label is not None:
                    total += 1
                    labeled_predictions.append(float(result.prediction))
                    labeled_labels.append(float(sample.label))
                    if not is_regression:
                        correct += int(int(result.prediction) == int(sample.label))
                    if sample_progress is not None:
                        sample_progress.set_postfix(
                            **_build_progress_postfix(
                                task_name=resolved_task_name,
                                labels=labeled_labels,
                                predictions=labeled_predictions,
                                metric_cfg=runtime.metric_cfg,
                                correct=correct,
                                total=total,
                            )
                        )

                append_jsonl_existing_parent(
                    per_sample_path,
                    to_serializable(_compact_sample_result_record(result, top_k_weights=per_sample_top_k_weights)),
                )
                if sample_progress is not None:
                    sample_progress.update(1)
    finally:
        if sample_progress is not None:
            sample_progress.close()

    metrics = compute_glue_metrics(
        task_name=resolved_task_name,
        labels=labeled_labels,
        predictions=labeled_predictions,
        metric_cfg=runtime.metric_cfg,
    )
    primary_metric_value = metrics.get(primary_metric_name)

    summary = {
        "experiment": {
            "name": config.get("experiment", {}).get("name"),
            "description": config.get("experiment", {}).get("description"),
        },
        "task_experiment": dict(runtime.task_config.get("experiment", {}) or {}),
        "task_name": normalize_task_name(resolved_task_name),
        "bank_task_name": runtime.bank_task_name,
        "eval_split": split_name,
        "num_samples": len(runtime.samples),
        "num_labeled_samples": total,
        "has_labels": total > 0,
        "accuracy": (correct / total) if total > 0 and not is_regression else metrics.get("accuracy"),
        "metrics": metrics,
        "primary_metric_name": primary_metric_name,
        "primary_metric_value": primary_metric_value,
        "search_attempted_samples": int(search_attempted_samples),
        "search_attempted_rate": (float(search_attempted_samples) / len(runtime.samples)) if runtime.samples else 0.0,
        "search_accepted_samples": int(accepted_samples),
        "search_accepted_rate": (float(accepted_samples) / len(runtime.samples)) if runtime.samples else 0.0,
        "used_prior_fallback_samples": int(prior_fallback_samples),
        "used_prior_fallback_rate": (float(prior_fallback_samples) / len(runtime.samples)) if runtime.samples else 0.0,
        "accepted_samples": int(accepted_samples),
        "acceptance_rate": (float(accepted_samples) / len(runtime.samples)) if runtime.samples else 0.0,
        "local_task_names": list(runtime.local_task_names),
        "local_set_size": len(runtime.local_task_names),
        "prior_weights": dict(average_prior_weight_accumulator),
        "average_final_weights": {
            task_name: (float(weight_sum) / len(runtime.samples)) if runtime.samples else 0.0
            for task_name, weight_sum in average_weight_accumulator.items()
        },
        "average_alpha_shift_l2": (float(total_alpha_shift_l2) / len(runtime.samples)) if runtime.samples else 0.0,
        "average_anchor_shift_l2": (float(total_anchor_shift_l2) / len(runtime.samples)) if runtime.samples else 0.0,
        "average_energy_improvement": (float(total_energy_improvement) / len(runtime.samples)) if runtime.samples else 0.0,
        "average_max_constraint_violation": (float(total_max_constraint_violation) / len(runtime.samples)) if runtime.samples else 0.0,
        "candidate_batch_size": runtime.candidate_batch_size,
        "candidate_batch_mode": runtime.candidate_batch_mode,
        "sample_batch_size": runtime.sample_batch_size,
        "sample_batch_mode": runtime.sample_batch_mode,
        "exact_fusion_slot_count": runtime.exact_fusion_slot_count,
        "exact_collapsed_slot_count": runtime.exact_collapsed_slot_count,
        "average_stage1_steps": (float(total_stage1_steps) / len(runtime.samples)) if runtime.samples else 0.0,
        "average_stage2_steps": (float(total_stage2_steps) / len(runtime.samples)) if runtime.samples else 0.0,
        "stage1_early_stopped_samples": int(stage1_early_stopped),
        "stage2_early_stopped_samples": int(stage2_early_stopped),
        "stage1_stop_reason_counts": dict(stage1_stop_reason_counts),
        "stage2_stop_reason_counts": dict(stage2_stop_reason_counts),
        "regression_surrogate": runtime.regression_surrogate if is_regression else None,
        "regression_mc_samples": runtime.regression_mc_samples if is_regression else None,
        "dropout_module_count": runtime.dropout_module_count,
        "configured_execution_mode": runtime.execution_mode,
        "execution_timing": {
            **dict(runtime.execution_timing),
            "compiled_forward_avg_ms": (
                1000.0 * runtime.execution_timing["compiled_forward_time_sec"] / runtime.execution_timing["compiled_forward_calls"]
                if runtime.execution_timing["compiled_forward_calls"] > 0
                else 0.0
            ),
            "multi_branch_forward_avg_ms": (
                1000.0 * runtime.execution_timing["multi_branch_forward_time_sec"] / runtime.execution_timing["multi_branch_forward_calls"]
                if runtime.execution_timing["multi_branch_forward_calls"] > 0
                else 0.0
            ),
        },
        "results_dir": output_dir,
        "per_sample_results": per_sample_path,
        "offline_artifacts_path": resolved_artifacts_path,
        "offline_config_matches_current": offline_config_matches_current,
        "offline_config_mismatch_keys": offline_config_mismatch_keys,
        "resolved_current_offline_config": build_offline_config_snapshot(config),
        "resolved_artifact_offline_config": build_offline_config_snapshot(resolved_artifacts.config),
        "resolved_online_config": {
            "stochastic_passes": runtime.stochastic_passes,
            "final_eval_stochastic_passes": runtime.final_eval_stochastic_passes,
            "entropy_temperature": runtime.entropy_temperature,
            "acceptance_margin": runtime.acceptance_margin,
            "feasibility_threshold": runtime.feasibility_threshold,
            "acceptance_recheck_enabled": runtime.acceptance_recheck_enabled,
            "acceptance_recheck_stochastic_passes": runtime.acceptance_recheck_stochastic_passes,
            "candidate_batch_size": runtime.candidate_batch_size,
            "sample_batch_size": runtime.sample_batch_size,
            "baseline_mode": "target_dominant_prior",
            "stage1_init_mode": "delta_zero_target_dominant_prior",
            "stage1": stage1_cfg,
            "stage2": stage2_cfg,
            "seed": search_seed,
            "eval_split": split_name,
            "max_samples_per_task": int(runtime.online_cfg.get("max_samples_per_task", 0)),
            "regression_surrogate": runtime.regression_surrogate if is_regression else None,
            "regression_mc_samples": runtime.regression_mc_samples if is_regression else None,
            "final_eval_regression_mc_samples": runtime.final_eval_regression_mc_samples if is_regression else None,
            "acceptance_recheck_regression_mc_samples": (
                runtime.acceptance_recheck_regression_mc_samples if is_regression else None
            ),
            "normalization_scale_mode": runtime.normalization_scale_mode,
            "normalization_min_scale": runtime.normalization_min_scale,
            "prior_constraint_threshold": runtime.prior_constraint_threshold,
            "dist_constraint_threshold": runtime.dist_constraint_threshold,
            "cons_constraint_threshold": runtime.cons_constraint_threshold,
            "lagrange_prior": runtime.lagrange_prior,
            "lagrange_dist": runtime.lagrange_dist,
            "lagrange_cons": runtime.lagrange_cons,
            "penalty_rho": runtime.penalty_rho,
            "cola_buffer_size": runtime.cola_buffer_size if runtime.task_family == "corr" else None,
            "cola_balance_weight": runtime.cola_balance_weight if runtime.task_family == "corr" else None,
            "cola_class_prior": runtime.cola_class_prior if runtime.task_family == "corr" else None,
            "execution_mode": runtime.execution_mode,
        },
        "resolved_runtime_config": {
            "task_name": runtime.task_name,
            "bank_task_name": runtime.bank_task_name,
            "task_family": runtime.task_family,
            "device": str(runtime.device),
            "prefer_official_dataset": bool(
                runtime.runtime_cfg.get(
                    "prefer_official_dataset",
                    runtime.task_config.get("data", {}).get("prefer_official_dataset", False),
                )
            ),
            "save_history": bool(config.get("runtime", {}).get("save_history", True)),
            "search_trace_saved_to_per_sample_results": bool(config.get("runtime", {}).get("save_history", True)),
            "cmaes_backend": "torch" if runtime.device.type == "cuda" else "numpy",
            "sample_batch_mode": runtime.sample_batch_mode,
        },
        "resolved_model_config": {
            "pretrained_checkpoint": runtime.task_config.get("model", {}).get("pretrained_checkpoint"),
            "num_labels": runtime.task_config.get("model", {}).get("num_labels"),
            "problem_type": runtime.task_config.get("model", {}).get("problem_type"),
            "torch_dtype": runtime.task_config.get("model", {}).get("torch_dtype"),
            "low_cpu_mem_usage": runtime.task_config.get("model", {}).get("low_cpu_mem_usage"),
            "ignore_mismatched_sizes": runtime.task_config.get("model", {}).get("ignore_mismatched_sizes"),
        },
        "resolved_data_config": {
            "task_name": runtime.task_config.get("data", {}).get("task_name"),
            "display_name": runtime.task_config.get("data", {}).get("display_name"),
            "prefer_official_dataset": runtime.task_config.get("data", {}).get("prefer_official_dataset"),
            "train_file": runtime.task_config.get("data", {}).get("train_file"),
            "dev_file": runtime.task_config.get("data", {}).get("dev_file"),
            "test_file": runtime.task_config.get("data", {}).get("test_file"),
            "text_columns": runtime.task_config.get("data", {}).get("text_columns"),
            "label_column": runtime.task_config.get("data", {}).get("label_column"),
            "max_length": runtime.task_config.get("data", {}).get("max_length"),
        },
    }
    if not offline_config_matches_current:
        summary["offline_config_warning"] = (
            "Current config differs from the config used to build offline artifacts. "
            "Rebuild offline artifacts if you changed offline-stage parameters."
        )
    if total == 0:
        summary["metrics_warning"] = (
            f"Split {split_name} for task {normalize_task_name(resolved_task_name)} has no usable labels; "
            "use validation/dev to obtain comparable metrics."
        )
    save_json_existing_parent(summary_path, to_serializable(summary))
    return summary

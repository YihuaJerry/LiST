from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

from ..tools.io import join_config_path, resolve_project_path


CORE_BANK_TASK_ORDER: List[str] = [
    "cola",
    "mrpc",
    "qnli",
    "qqp",
    "rte",
    "sst2",
    "stsb",
    "wnli",
    "mnli_m",
    "mnli_mm",
]

GLUE_TASK_ORDER: List[str] = list(CORE_BANK_TASK_ORDER)
CHECKPOINT_DIR_SUFFIXES: List[str] = []


@dataclass(frozen=True)
class TaskInfo:
    name: str
    display_name: str
    task_type: str
    num_labels: int
    metric_name: str
    canonical_glue_name: str


TASK_INFO: Dict[str, TaskInfo] = {
    "mrpc": TaskInfo("mrpc", "MRPC", "classification", 2, "combined_score", "mrpc"),
    "qqp": TaskInfo("qqp", "QQP", "classification", 2, "combined_score", "qqp"),
    "qnli": TaskInfo("qnli", "QNLI", "classification", 2, "accuracy", "qnli"),
    "mnli": TaskInfo("mnli", "MNLI", "classification", 3, "accuracy", "mnli"),
    "mnli_m": TaskInfo("mnli_m", "MNLI-m", "classification", 3, "accuracy", "mnli"),
    "mnli_mm": TaskInfo("mnli_mm", "MNLI-mm", "classification", 3, "accuracy", "mnli"),
    "rte": TaskInfo("rte", "RTE", "classification", 2, "accuracy", "rte"),
    "sst2": TaskInfo("sst2", "SST-2", "classification", 2, "accuracy", "sst2"),
    # Version8 主线完整覆盖 CoLA / STS-B / WNLI 等非标准分类任务。
    "cola": TaskInfo("cola", "CoLA", "classification", 2, "matthews_correlation", "cola"),
    "stsb": TaskInfo("stsb", "STS-B", "regression", 1, "combined_score", "stsb"),
    "wnli": TaskInfo("wnli", "WNLI", "classification", 2, "accuracy", "wnli"),
}


def _project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def normalize_task_name(task_name: str) -> str:
    return task_name.strip().lower().replace("-", "_")


def is_regression_task(task_name: str) -> bool:
    normalized = normalize_task_name(task_name)
    default_info = TaskInfo(normalized, normalized, "classification", 2, "accuracy", normalized)
    return TASK_INFO.get(normalized, default_info).task_type == "regression"


def canonical_bank_task_name(task_name: str, merge_mnli_splits: bool = False) -> str:
    normalized = normalize_task_name(task_name)
    if merge_mnli_splits and normalized in {"mnli", "mnli_m", "mnli_mm"}:
        return "mnli"
    return normalized


def task_vector_name_candidates(task_name: str, merge_mnli_splits: bool = False) -> List[str]:
    normalized = normalize_task_name(task_name)
    candidates = [normalized]
    if merge_mnli_splits and normalized == "mnli":
        candidates.extend(["mnli_m", "mnli_mm"])
    elif merge_mnli_splits and normalized in {"mnli_m", "mnli_mm"}:
        candidates.extend(["mnli", "mnli_mm" if normalized == "mnli_m" else "mnli_m"])

    deduped: List[str] = []
    seen = set()
    for item in candidates:
        if item in seen:
            continue
        seen.add(item)
        deduped.append(item)
    return deduped


def default_checkpoint_dir_name(task_name: str) -> str:
    normalized = normalize_task_name(task_name)
    suffix = CHECKPOINT_DIR_SUFFIXES[0] if CHECKPOINT_DIR_SUFFIXES else ""
    return f"output_{normalized}{suffix}"


def checkpoint_dir_name_candidates(task_name: str) -> List[str]:
    normalized = normalize_task_name(task_name)
    candidates = [f"output_{normalized}{suffix}" for suffix in CHECKPOINT_DIR_SUFFIXES]
    candidates.append(f"output_{normalized}")

    deduped: List[str] = []
    seen = set()
    for item in candidates:
        if item in seen:
            continue
        seen.add(item)
        deduped.append(item)
    return deduped


def task_output_dir(checkpoints_root: str, task_name: str) -> str:
    return join_config_path(checkpoints_root, default_checkpoint_dir_name(task_name))


def task_output_dir_candidates(checkpoints_root: str, task_name: str) -> List[str]:
    return [
        join_config_path(checkpoints_root, candidate_name)
        for candidate_name in checkpoint_dir_name_candidates(task_name)
    ]


def default_glue_data_subdir(task_name: str) -> str:
    normalized = normalize_task_name(task_name)
    if normalized in {"mnli", "mnli_m", "mnli_mm"}:
        return "mnli"
    return normalized


def default_glue_split_filename(task_name: str, split_name: str) -> str:
    normalized_task = normalize_task_name(task_name)
    normalized_split = split_name.strip().lower()
    if normalized_split == "train":
        return "train.tsv"
    if normalized_task in {"mnli", "mnli_m"}:
        mapping = {
            "validation": "dev_matched.tsv",
            "test": "test_matched.tsv",
        }
    elif normalized_task == "mnli_mm":
        mapping = {
            "validation": "dev_mismatched.tsv",
            "test": "test_mismatched.tsv",
        }
    else:
        mapping = {
            "validation": "dev.tsv",
            "test": "test.tsv",
        }
    if normalized_split not in mapping:
        raise KeyError(f"Unsupported GLUE split {split_name} for task {task_name}")
    return mapping[normalized_split]


def apply_task_config_defaults(
    task_name: str,
    task_config: Dict[str, Any],
    global_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    resolved = dict(task_config)
    paths_cfg = dict((global_config or {}).get("paths", {}))
    experiment_cfg = dict((global_config or {}).get("experiment", {}) or {})

    model_cfg = dict(resolved.get("model", {}) or {})
    resolved_model_path = None
    for key in ("deepseek_model_path", "base_model_path", "qwen_model_path"):
        if paths_cfg.get(key):
            resolved_model_path = resolve_project_path(str(paths_cfg[key]), _project_root())
            break
    if resolved_model_path:
        model_cfg["pretrained_checkpoint"] = resolved_model_path
    resolved["model"] = model_cfg

    task_experiment_cfg = dict(resolved.get("experiment", {}) or {})
    if experiment_cfg.get("name"):
        task_experiment_cfg.setdefault("global_experiment_name", str(experiment_cfg["name"]))
    if experiment_cfg.get("description"):
        task_experiment_cfg.setdefault("global_experiment_description", str(experiment_cfg["description"]))
    resolved["experiment"] = task_experiment_cfg

    data_cfg = dict(resolved.get("data", {}) or {})
    data_cfg["task_name"] = normalize_task_name(task_name)
    glue_data_root = paths_cfg.get("glue_data_root")
    if glue_data_root:
        resolved_glue_data_root = resolve_project_path(str(glue_data_root), _project_root())
        task_subdir = default_glue_data_subdir(task_name)
        for split_name, field_name in {
            "train": "train_file",
            "validation": "dev_file",
            "test": "test_file",
        }.items():
            data_cfg[field_name] = join_config_path(
                resolved_glue_data_root,
                task_subdir,
                default_glue_split_filename(task_name, split_name),
            )
    resolved["data"] = data_cfg
    return resolved


def infer_available_tasks(checkpoints_root: str) -> List[str]:
    tasks: List[str] = []
    if not os.path.isdir(checkpoints_root):
        raise FileNotFoundError(f"Checkpoint root does not exist: {checkpoints_root}")

    def _strip_checkpoint_suffix(task_fragment: str) -> str:
        normalized_fragment = normalize_task_name(task_fragment)
        for suffix in CHECKPOINT_DIR_SUFFIXES:
            normalized_suffix = normalize_task_name(suffix)
            if normalized_suffix and normalized_fragment.endswith(normalized_suffix):
                return normalized_fragment[: -len(normalized_suffix)]
        return normalized_fragment

    seen = set()
    for name in sorted(os.listdir(checkpoints_root)):
        if not name.startswith("output_"):
            continue
        task_name = _strip_checkpoint_suffix(name[len("output_") :])
        if not task_name or task_name in seen:
            continue
        seen.add(task_name)
        tasks.append(task_name)
    return tasks


def _default_core_task_list(checkpoints_root: str, merge_mnli_splits: bool) -> List[str]:
    available = set(infer_available_tasks(checkpoints_root))
    resolved: List[str] = []
    core_order = ["mrpc", "qqp", "qnli", "mnli", "rte", "sst2"] if merge_mnli_splits else CORE_BANK_TASK_ORDER
    for task_name in core_order:
        if task_name == "mnli" and merge_mnli_splits:
            if "mnli_m" in available or "mnli_mm" in available or "mnli" in available:
                resolved.append("mnli")
            continue
        if task_name in available:
            resolved.append(task_name)
    return resolved


def resolve_task_list(
    checkpoints_root: str,
    configured_tasks: Optional[Iterable[str]] = None,
    merge_mnli_splits: bool = False,
) -> List[str]:
    raw_tasks = list(configured_tasks) if configured_tasks else _default_core_task_list(
        checkpoints_root,
        merge_mnli_splits=merge_mnli_splits,
    )
    resolved: List[str] = []
    seen = set()
    for task_name in raw_tasks:
        bank_name = canonical_bank_task_name(task_name, merge_mnli_splits=merge_mnli_splits)
        if bank_name not in seen:
            seen.add(bank_name)
            resolved.append(bank_name)
    return resolved

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

from ..tools.io import join_config_path, resolve_project_path


LLAVA_TASK_ORDER: List[str] = [
    "scienceqa",
    "vizwiz",
    "imagenet",
    "vqav2",
    "iconqa",
    "flickr30k",
    "ocr_vqa",
    "rec_coco",
]

LLAVA_UNSEEN_TASKS: List[str] = [
    "aokvqa",
    "imagenet_r",
    "screen2words",
    "tabmwp",
]


@dataclass(frozen=True)
class TaskInfo:
    name: str
    display_name: str
    task_family: str
    metric_name: str
    metric_task_name: str
    answer_normalizer_task: str
    result_dir_name: str


TASK_INFO: Dict[str, TaskInfo] = {
    "scienceqa": TaskInfo("scienceqa", "ScienceQA", "multi_choice", "accuracy", "scienceqa", "scienceqa", "ScienceQA"),
    "vizwiz": TaskInfo("vizwiz", "VizWiz", "caption", "average", "vizwiz", "vizwiz", "VizWiz"),
    "imagenet": TaskInfo("imagenet", "ImageNet", "short_answer", "accuracy", "imagenet", "imagenet", "ImageNet"),
    "vqav2": TaskInfo("vqav2", "VQAv2", "short_answer", "accuracy", "vqav2", "vqav2", "VQAv2"),
    "iconqa": TaskInfo("iconqa", "IconQA", "short_answer", "accuracy", "iconqa", "iconqa", "IconQA"),
    "flickr30k": TaskInfo("flickr30k", "Flickr30k", "caption", "average", "flickr30k", "flickr30k", "Flickr30k"),
    "ocr_vqa": TaskInfo("ocr_vqa", "OCR-VQA", "short_answer", "accuracy", "ocr_vqa", "ocr_vqa", "OCRVQA"),
    "ocrvqa": TaskInfo("ocr_vqa", "OCR-VQA", "short_answer", "accuracy", "ocr_vqa", "ocr_vqa", "OCRVQA"),
    "rec_coco": TaskInfo("rec_coco", "REC-COCO", "grounding", "iou>0.5", "grounding", "rec_coco", "Grounding"),
    "grounding": TaskInfo("rec_coco", "REC-COCO", "grounding", "iou>0.5", "grounding", "rec_coco", "Grounding"),
    "rec-coco": TaskInfo("rec_coco", "REC-COCO", "grounding", "iou>0.5", "grounding", "rec_coco", "Grounding"),
    "aokvqa": TaskInfo("aokvqa", "AOKVQA", "multi_choice", "accuracy", "aokvqa", "scienceqa", "AOKVQA"),
    "imagenet_r": TaskInfo("imagenet_r", "ImageNet-R", "short_answer", "accuracy", "imagenet_r", "imagenet", "ImageNet-R"),
    "screen2words": TaskInfo("screen2words", "Screen2words", "caption", "average", "screen2words", "flickr30k", "Screen2words"),
    "tabmwp": TaskInfo("tabmwp", "TabMWP", "short_answer", "accuracy", "tabmwp", "ocr_vqa", "TabMWP"),
}

TASK_ALIASES: Dict[str, str] = {
    "grounding": "rec_coco",
    "rec-coco": "rec_coco",
    "ocrvqa": "ocr_vqa",
    "ocr-vqa": "ocr_vqa",
    "aok_vqa": "aokvqa",
    "aok-vqa": "aokvqa",
    "imagenet-r": "imagenet_r",
    "screen_2_words": "screen2words",
    "screen-2-words": "screen2words",
    "tab_mwp": "tabmwp",
    "tab-mwp": "tabmwp",
}

TASK_BANK_ALIASES: Dict[str, str] = {
    "aokvqa": "scienceqa",
    "imagenet_r": "imagenet",
    "screen2words": "flickr30k",
    "tabmwp": "ocr_vqa",
}


def _project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def normalize_task_name(task_name: str) -> str:
    normalized = task_name.strip().lower().replace("-", "_")
    return TASK_ALIASES.get(normalized, normalized)


def get_task_info(task_name: str) -> TaskInfo:
    normalized = normalize_task_name(task_name)
    if normalized not in TASK_INFO:
        raise KeyError(f"Unsupported LLaVA task: {task_name}")
    return TASK_INFO[normalized]


def canonical_bank_task_name(task_name: str, merge_mnli_splits: bool = False) -> str:
    del merge_mnli_splits
    normalized = normalize_task_name(task_name)
    return TASK_BANK_ALIASES.get(normalized, normalized)


def is_regression_task(task_name: str) -> bool:
    del task_name
    return False


def is_caption_task(task_name: str) -> bool:
    return get_task_info(task_name).task_family == "caption"


def is_multi_choice_task(task_name: str) -> bool:
    return get_task_info(task_name).task_family == "multi_choice"


def is_grounding_task(task_name: str) -> bool:
    return get_task_info(task_name).task_family == "grounding"


def task_vector_name_candidates(task_name: str, merge_mnli_splits: bool = False) -> List[str]:
    del merge_mnli_splits
    normalized = normalize_task_name(task_name)
    canonical = canonical_bank_task_name(normalized)
    if canonical != normalized:
        return [canonical, normalized]
    if normalized == "rec_coco":
        return ["rec_coco", "grounding"]
    return [normalized]


def default_checkpoint_dir_name(task_name: str) -> str:
    return f"output_{normalize_task_name(task_name)}"


def task_output_dir(checkpoints_root: str, task_name: str) -> str:
    return join_config_path(checkpoints_root, default_checkpoint_dir_name(task_name))


def default_task_config_filename(task_name: str) -> str:
    return f"{normalize_task_name(task_name)}_lora_config.yaml"


def resolve_task_config_path(global_config: Dict[str, Any], task_name: str) -> Any:
    normalized = normalize_task_name(task_name)
    inline_task_config = dict(global_config.get("task_configs", {}) or {}).get(normalized)
    if inline_task_config is not None:
        return inline_task_config
    task_config_dir = resolve_project_path(
        str(global_config.get("paths", {}).get("task_config_dir", os.path.join("configs", "tasks"))),
        _project_root(),
    )
    config_path = os.path.join(task_config_dir, default_task_config_filename(task_name))
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Task config does not exist: {config_path}")
    return config_path


def _rebase_mm_path(value: Any, mm_root: str) -> Any:
    if not value:
        return value
    text = str(value)
    normalized = text.replace("\\", "/")
    marker = "/MM-MergeBench/"
    if marker in normalized:
        return os.path.join(mm_root, normalized.split(marker, 1)[1].replace("/", os.sep))
    if os.path.isabs(text):
        return text
    return os.path.join(mm_root, text.replace("/", os.sep))


def apply_task_config_defaults(
    task_name: str,
    task_config: Dict[str, Any],
    global_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    resolved = dict(task_config)
    paths_cfg = dict((global_config or {}).get("paths", {}) or {})
    normalized = normalize_task_name(task_name)

    model_cfg = dict(resolved.get("model", {}) or {})
    if paths_cfg.get("base_model_path"):
        model_cfg["model_name_or_path"] = resolve_project_path(str(paths_cfg["base_model_path"]), _project_root())
    if paths_cfg.get("vision_tower_path"):
        model_cfg["vision_tower"] = resolve_project_path(str(paths_cfg["vision_tower_path"]), _project_root())
    resolved["model"] = model_cfg

    training_cfg = dict(resolved.get("training", {}) or {})
    checkpoints_root = paths_cfg.get("checkpoints_root")
    if checkpoints_root:
        training_cfg["output_dir"] = task_output_dir(
            resolve_project_path(str(checkpoints_root), _project_root()),
            normalized,
        )
    resolved["training"] = training_cfg

    data_cfg = dict(resolved.get("data", {}) or {})
    data_cfg["task_name"] = normalized
    mm_root_value = paths_cfg.get("mm_mergebench_root")
    mm_root = (
        resolve_project_path(str(mm_root_value), _project_root())
        if mm_root_value
        else ""
    )
    if mm_root:
        for key in ("data_path", "image_folder"):
            if data_cfg.get(key):
                data_cfg[key] = _rebase_mm_path(data_cfg[key], mm_root)
    resolved["data"] = data_cfg

    checkpoint_eval_cfg = dict(resolved.get("checkpoint_eval", {}) or {})
    checkpoint_eval_cfg["task"] = normalized
    if mm_root:
        for key in (
            "question_file",
            "annotation_file",
            "image_folder",
            "base_dir",
            "coco_annotation_file",
        ):
            if checkpoint_eval_cfg.get(key):
                checkpoint_eval_cfg[key] = _rebase_mm_path(checkpoint_eval_cfg[key], mm_root)
    resolved["checkpoint_eval"] = checkpoint_eval_cfg
    return resolved


def infer_available_tasks(checkpoints_root: str) -> List[str]:
    tasks: List[str] = []
    if not os.path.isdir(checkpoints_root):
        raise FileNotFoundError(f"Checkpoint root does not exist: {checkpoints_root}")
    for name in sorted(os.listdir(checkpoints_root)):
        if not name.startswith("output_"):
            continue
        task_name = normalize_task_name(name[len("output_") :])
        if task_name in TASK_INFO and task_name not in tasks:
            tasks.append(task_name)
    return tasks


def resolve_task_list(
    checkpoints_root: str,
    configured_tasks: Optional[Iterable[str]] = None,
    merge_mnli_splits: bool = False,
) -> List[str]:
    del merge_mnli_splits
    raw_tasks = list(configured_tasks) if configured_tasks else infer_available_tasks(checkpoints_root)
    resolved: List[str] = []
    seen = set()
    for task_name in raw_tasks:
        normalized = normalize_task_name(task_name)
        if normalized not in TASK_INFO or normalized in seen:
            continue
        seen.add(normalized)
        resolved.append(normalized)
    return resolved

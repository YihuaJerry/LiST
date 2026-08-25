from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

from ..eval.qwen_eval.inference import build_messages
from ..eval.qwen_eval.path_utils import resolve_image_path_with_fallbacks

from .adapters import resolve_checkpoint_dir
from .tasks import (
    apply_task_config_defaults,
    infer_available_tasks,
    normalize_task_name,
    resolve_task_config_path,
    task_output_dir,
)
from ..tools.io import ensure_dir, load_config_file, resolve_project_path, save_json
from ..tools.peft_loading import load_peft_model_like_version5
from ..tools.torch_compat import ensure_peft_torch_dtype_compat


@dataclass
class TaskVectorGenerationResult:
    task_name: str
    checkpoint_dir: str
    split_name: str
    num_samples: int
    hidden_dim: int
    output_path: str
    metadata_path: str


def _project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def _resolve_torch_dtype(dtype_name: str) -> Any:
    normalized = str(dtype_name or "auto").strip().lower()
    if normalized in {"", "auto"}:
        return "auto"
    if not hasattr(torch, normalized):
        raise ValueError(f"Unsupported torch dtype: {dtype_name}")
    return getattr(torch, normalized)


def _lazy_import_runtime_libs():
    ensure_peft_torch_dtype_compat()
    from peft import PeftModel  # type: ignore
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration  # type: ignore

    return {
        "PeftModel": PeftModel,
        "AutoProcessor": AutoProcessor,
        "Qwen3VLForConditionalGeneration": Qwen3VLForConditionalGeneration,
    }


def _resolve_device(config: Dict[str, Any]) -> torch.device:
    generation_cfg = dict(config.get("task_vector_generation", {}) or {})
    runtime_cfg = dict(config.get("runtime", {}) or {})
    requested = str(generation_cfg.get("device") or runtime_cfg.get("device") or "cuda")
    if requested.startswith("cuda") and torch.cuda.is_available():
        return torch.device(requested)
    return torch.device("cpu")


def _load_task_config(global_config: Dict[str, Any], task_name: str) -> Dict[str, Any]:
    return apply_task_config_defaults(
        task_name=task_name,
        task_config=load_config_file(resolve_task_config_path(global_config, task_name)),
        global_config=global_config,
    )


def _load_question_records(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read().strip()
    if not text:
        return []
    if text.startswith("["):
        return list(json.loads(text))
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _configure_processor_pixels(processor: Any, task_config: Dict[str, Any]) -> None:
    data_cfg = dict(task_config.get("data", {}) or {})
    min_pixels = data_cfg.get("min_pixels")
    max_pixels = data_cfg.get("max_pixels")
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is None:
        return
    if min_pixels is not None and hasattr(image_processor, "min_pixels"):
        image_processor.min_pixels = int(min_pixels)
    if max_pixels is not None and hasattr(image_processor, "max_pixels"):
        image_processor.max_pixels = int(max_pixels)


def _build_model_and_processor(
    global_config: Dict[str, Any],
    task_name: str,
    task_config: Dict[str, Any],
    device: torch.device,
) -> Tuple[Any, Any, str]:
    libs = _lazy_import_runtime_libs()
    model_cfg = dict(task_config.get("model", {}) or {})
    runtime_cfg = dict(global_config.get("runtime", {}) or {})
    checkpoints_root = resolve_project_path(
        str(global_config.get("paths", {}).get("checkpoints_root", "checkpoints")),
        _project_root(),
    )
    checkpoint_dir = resolve_checkpoint_dir(
        task_output_dir(checkpoints_root, task_name),
        selection_strategy=str(runtime_cfg.get("checkpoint_selection_strategy", "best_only")),
    )

    base_model_path = str(model_cfg.get("model_name_or_path") or model_cfg.get("pretrained_checkpoint") or "")
    if not base_model_path:
        raise ValueError(f"Task {task_name} is missing model.model_name_or_path")
    torch_dtype = _resolve_torch_dtype(runtime_cfg.get("model_dtype", "bfloat16"))
    attn_impl = str(runtime_cfg.get("attn_implementation", "sdpa"))

    model = libs["Qwen3VLForConditionalGeneration"].from_pretrained(
        base_model_path,
        torch_dtype=torch_dtype,
        attn_implementation=attn_impl,
    )
    model, _ = load_peft_model_like_version5(
        libs["PeftModel"],
        model,
        checkpoint_dir,
        is_trainable=False,
    )
    model.eval()
    model.to(device)

    processor = libs["AutoProcessor"].from_pretrained(base_model_path)
    _configure_processor_pixels(processor, task_config)
    return model, processor, checkpoint_dir


def _extract_last_hidden(outputs: Any) -> torch.Tensor:
    hidden_states = getattr(outputs, "hidden_states", None)
    if not isinstance(hidden_states, (tuple, list)) or not hidden_states:
        raise ValueError(
            "Task vectors require outputs.hidden_states[-1], but the model forward output "
            "did not provide a non-empty hidden_states sequence under output_hidden_states=True."
        )
    hidden = hidden_states[-1]
    if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
        raise ValueError(
            "Task vectors require outputs.hidden_states[-1] to be a 3D tensor, "
            f"but received {type(hidden)!r} with shape {tuple(hidden.shape) if isinstance(hidden, torch.Tensor) else 'N/A'}."
        )
    return hidden[0, -1, :].detach().to(dtype=torch.float32)


def _build_sample_inputs(
    processor: Any,
    record: Dict[str, Any],
    image_folder: str,
    question_file: str,
    task_data_path: Optional[str],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    question_text = str(record.get("text") or "")
    image_path = None
    if record.get("image"):
        image_path = resolve_image_path_with_fallbacks(
            str(record["image"]),
            image_folder=image_folder,
            data_paths=(task_data_path, question_file),
        )
    messages = build_messages(question_text, image_path=image_path)
    encoded = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in encoded.items()
    }


def _output_paths(task_vectors_dir: str, task_name: str) -> Tuple[str, str]:
    normalized = normalize_task_name(task_name)
    return (
        os.path.join(task_vectors_dir, f"{normalized}_hidden_state.pth"),
        os.path.join(task_vectors_dir, f"{normalized}_hidden_state.meta.json"),
    )


def generate_task_vector(
    config: Dict[str, Any],
    task_name: str,
    overwrite: bool = False,
) -> TaskVectorGenerationResult:
    normalized = normalize_task_name(task_name)
    generation_cfg = dict(config.get("task_vector_generation", {}) or {})
    split_name = str(generation_cfg.get("split", "eval")).strip().lower()
    max_samples = max(1, int(generation_cfg.get("max_samples", 32)))

    task_config = _load_task_config(config, normalized)
    task_vectors_dir = resolve_project_path(
        str(config.get("paths", {}).get("task_vectors_dir", "task_vectors")),
        _project_root(),
    )
    ensure_dir(task_vectors_dir)
    output_path, metadata_path = _output_paths(task_vectors_dir, normalized)
    if not overwrite and os.path.isfile(output_path):
        tensor = torch.load(output_path, map_location="cpu")
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Existing task vector is not a tensor: {output_path}")
        return TaskVectorGenerationResult(
            task_name=normalized,
            checkpoint_dir="",
            split_name=split_name,
            num_samples=0,
            hidden_dim=int(tensor.numel()),
            output_path=output_path,
            metadata_path=metadata_path,
        )

    device = _resolve_device(config)
    model, processor, checkpoint_dir = _build_model_and_processor(
        global_config=config,
        task_name=normalized,
        task_config=task_config,
        device=device,
    )

    checkpoint_eval_cfg = dict(task_config.get("checkpoint_eval", {}) or {})
    data_cfg = dict(task_config.get("data", {}) or {})
    question_file = str(checkpoint_eval_cfg.get("question_file") or "")
    image_folder = str(checkpoint_eval_cfg.get("image_folder") or "")
    if not question_file or not os.path.isfile(question_file):
        raise FileNotFoundError(f"Question file does not exist for {normalized}: {question_file}")
    if not image_folder or not os.path.isdir(image_folder):
        raise FileNotFoundError(f"Image folder does not exist for {normalized}: {image_folder}")

    hidden_vectors: List[torch.Tensor] = []
    skipped = 0
    for record in _load_question_records(question_file):
        if len(hidden_vectors) >= max_samples:
            break
        try:
            encoded = _build_sample_inputs(
                processor=processor,
                record=record,
                image_folder=image_folder,
                question_file=question_file,
                task_data_path=str(data_cfg.get("data_path") or ""),
                device=device,
            )
            with torch.inference_mode():
                outputs = model(
                    **encoded,
                    return_dict=True,
                    output_hidden_states=True,
                    use_cache=False,
                )
            hidden_vectors.append(_extract_last_hidden(outputs).cpu())
        except Exception:
            skipped += 1
            continue

    if not hidden_vectors:
        raise RuntimeError(
            f"Failed to generate any hidden-state samples for task {normalized}. "
            f"Skipped={skipped} question_file={question_file}"
        )

    task_vector = torch.stack(hidden_vectors, dim=0).mean(dim=0).to(dtype=torch.float32)
    torch.save(task_vector, output_path)
    metadata = {
        "task_name": normalized,
        "checkpoint_dir": checkpoint_dir,
        "split_name": split_name,
        "question_file": question_file,
        "image_folder": image_folder,
        "num_samples": len(hidden_vectors),
        "skipped_samples": skipped,
        "hidden_dim": int(task_vector.numel()),
        "device": str(device),
        "output_path": output_path,
        "pooling": "hidden_states[-1]_last_step_mean_over_samples",
        "representation_source": "outputs.hidden_states[-1]",
    }
    save_json(metadata_path, metadata)
    return TaskVectorGenerationResult(
        task_name=normalized,
        checkpoint_dir=checkpoint_dir,
        split_name=split_name,
        num_samples=len(hidden_vectors),
        hidden_dim=int(task_vector.numel()),
        output_path=output_path,
        metadata_path=metadata_path,
    )


def generate_task_vectors(
    config: Dict[str, Any],
    task_names: Optional[Iterable[str]] = None,
    overwrite: Optional[bool] = None,
) -> List[TaskVectorGenerationResult]:
    checkpoints_root = resolve_project_path(
        str(config.get("paths", {}).get("checkpoints_root", "checkpoints")),
        _project_root(),
    )
    tasks = list(task_names) if task_names else infer_available_tasks(checkpoints_root)
    effective_overwrite = bool(
        config.get("task_vector_generation", {}).get("overwrite", False) if overwrite is None else overwrite
    )
    return [
        generate_task_vector(config=config, task_name=normalize_task_name(task_name), overwrite=effective_overwrite)
        for task_name in tasks
    ]


def ensure_task_vectors(
    config: Dict[str, Any],
    task_names: Iterable[str],
    overwrite: Optional[bool] = None,
) -> List[TaskVectorGenerationResult]:
    task_vectors_dir = resolve_project_path(
        str(config.get("paths", {}).get("task_vectors_dir", "task_vectors")),
        _project_root(),
    )
    missing: List[str] = []
    for task_name in task_names:
        output_path, _ = _output_paths(task_vectors_dir, task_name)
        if not os.path.isfile(output_path):
            missing.append(normalize_task_name(task_name))

    if not missing:
        return []

    generation_cfg = dict(config.get("task_vector_generation", {}) or {})
    if not bool(generation_cfg.get("auto_generate_missing", False)):
        raise FileNotFoundError(
            "Missing task vector files for tasks: "
            + ", ".join(missing)
            + ". Enable task_vector_generation.auto_generate_missing to build them automatically."
        )

    return generate_task_vectors(
        config=config,
        task_names=missing,
        overwrite=bool(generation_cfg.get("overwrite", False) if overwrite is None else overwrite),
    )

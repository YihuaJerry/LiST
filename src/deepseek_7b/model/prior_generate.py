from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

from .adapters import resolve_checkpoint_dir
from .tasks import (
    apply_task_config_defaults,
    infer_available_tasks,
    normalize_task_name,
    task_output_dir_candidates,
)
from ..tools.torch_compat import ensure_peft_torch_dtype_compat
from ..tools.io import ensure_dir, load_config_file, resolve_project_path, save_json
from ..tools.peft_loading import configure_sequence_classifier_config, load_peft_model_like_version5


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
    if dtype_name in {"auto", "", None}:
        return "auto"
    if not hasattr(torch, dtype_name):
        raise ValueError(f"Unsupported torch dtype: {dtype_name}")
    return getattr(torch, dtype_name)


def _lazy_import_runtime_libs():
    ensure_peft_torch_dtype_compat()
    from datasets import load_dataset  # type: ignore
    from peft import PeftModel  # type: ignore
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

    return {
        "load_dataset": load_dataset,
        "PeftModel": PeftModel,
        "AutoConfig": AutoConfig,
        "AutoModelForSequenceClassification": AutoModelForSequenceClassification,
        "AutoTokenizer": AutoTokenizer,
    }


def _canonical_glue_task_name(task_name: str) -> str:
    normalized = normalize_task_name(task_name)
    if normalized in {"mnli", "mnli_m", "mnli_mm"}:
        return "mnli"
    return normalized


def _official_split_name(task_name: str, split_name: str) -> str:
    normalized_task = normalize_task_name(task_name)
    normalized_split = split_name.strip().lower()
    if normalized_task == "mnli":
        return {
            "train": "train",
            "validation": "validation_matched",
            "test": "test_matched",
        }[normalized_split]
    if normalized_task == "mnli_m":
        return {
            "train": "train",
            "validation": "validation_matched",
            "test": "test_matched",
        }[normalized_split]
    if normalized_task == "mnli_mm":
        return {
            "train": "train",
            "validation": "validation_mismatched",
            "test": "test_mismatched",
        }[normalized_split]
    return normalized_split


def _resolve_device(config: Dict[str, Any]) -> torch.device:
    generation_cfg = config.get("task_vector_generation", {})
    runtime_cfg = config.get("runtime", {})
    requested = str(generation_cfg.get("device") or runtime_cfg.get("device") or "cuda")
    if torch.cuda.is_available() and requested.startswith("cuda"):
        return torch.device(requested)
    return torch.device("cpu")


def _load_task_config(global_config: Dict[str, Any], task_name: str) -> Dict[str, Any]:
    inline_task_config = dict(global_config.get("task_configs", {}) or {}).get(
        normalize_task_name(task_name)
    )
    if inline_task_config is not None:
        return apply_task_config_defaults(
            task_name=task_name,
            task_config=inline_task_config,
            global_config=global_config,
        )
    task_config_dir = resolve_project_path(
        str(global_config.get("paths", {}).get("task_config_dir", os.path.join("configs", "tasks"))),
        _project_root(),
    )
    config_path = os.path.join(task_config_dir, f"{normalize_task_name(task_name)}_lora_config.yaml")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Task config does not exist: {config_path}")
    return apply_task_config_defaults(
        task_name=task_name,
        task_config=load_config_file(config_path),
        global_config=global_config,
    )


def _load_raw_dataset(
    task_name: str,
    task_config: Dict[str, Any],
    split_name: str,
    prefer_official_dataset: bool,
):
    libs = _lazy_import_runtime_libs()
    load_dataset = libs["load_dataset"]
    data_cfg = task_config.get("data", {})

    if prefer_official_dataset:
        return load_dataset(
            "glue",
            _canonical_glue_task_name(task_name),
            split=_official_split_name(task_name, split_name),
        )

    file_key_map = {
        "train": "train_file",
        "validation": "dev_file",
        "test": "test_file",
    }
    file_key = file_key_map[str(split_name).strip().lower()]
    file_path = data_cfg.get(file_key)
    if not file_path:
        raise ValueError(f"Missing {file_key} in task config for {task_name}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file does not exist: {file_path}")

    extension = os.path.splitext(file_path)[1].lower()
    delimiter = "\t" if extension in {".tsv", ".txt"} else ","
    return load_dataset("csv", data_files={split_name: file_path}, delimiter=delimiter, split=split_name)


def _build_model_and_tokenizer(
    global_config: Dict[str, Any],
    task_name: str,
    task_config: Dict[str, Any],
    device: torch.device,
) -> Tuple[Any, Any, str, Optional[int]]:
    libs = _lazy_import_runtime_libs()
    model_cfg = task_config.get("model", {})
    checkpoints_root = resolve_project_path(
        str(global_config.get("paths", {}).get("checkpoints_root", "checkpoints")),
        _project_root(),
    )

    normalized_task_name = normalize_task_name(task_name)
    candidate_task_names = [normalized_task_name]
    if normalized_task_name == "mnli":
        candidate_task_names = ["mnli_m", "mnli_mm", "mnli"]

    checkpoint_dir = ""
    for candidate_task_name in candidate_task_names:
        for source_task_dir in task_output_dir_candidates(checkpoints_root, candidate_task_name):
            if not os.path.isdir(source_task_dir):
                continue
            checkpoint_dir = resolve_checkpoint_dir(
                source_task_dir,
                selection_strategy="best_only",
            )
            break
        if checkpoint_dir:
            break
    if not checkpoint_dir:
        raise FileNotFoundError(
            f"Could not resolve a checkpoint directory for task vector generation task {normalized_task_name}"
        )

    pretrained_checkpoint = model_cfg["pretrained_checkpoint"]
    num_labels = int(model_cfg.get("num_labels", 2))

    auto_config = libs["AutoConfig"].from_pretrained(
        pretrained_checkpoint,
        num_labels=num_labels,
        finetuning_task=_canonical_glue_task_name(task_name),
        trust_remote_code=True,
    )
    configure_sequence_classifier_config(auto_config, task_name, num_labels)
    tokenizer = libs["AutoTokenizer"].from_pretrained(pretrained_checkpoint, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = libs["AutoModelForSequenceClassification"].from_pretrained(
        pretrained_checkpoint,
        config=auto_config,
        ignore_mismatched_sizes=bool(model_cfg.get("ignore_mismatched_sizes", True)),
        low_cpu_mem_usage=bool(model_cfg.get("low_cpu_mem_usage", True)),
        torch_dtype=_resolve_torch_dtype(str(model_cfg.get("torch_dtype", "auto"))),
        trust_remote_code=True,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    configure_sequence_classifier_config(model.config, task_name, num_labels)
    model, _ = load_peft_model_like_version5(
        libs["PeftModel"],
        model,
        checkpoint_dir,
        is_trainable=False,
    )
    model.to(device)
    model.eval()

    lora_rank = None
    peft_config = getattr(model, "peft_config", None)
    if isinstance(peft_config, dict):
        default_cfg = peft_config.get("default")
        if default_cfg is not None and hasattr(default_cfg, "r"):
            lora_rank = int(default_cfg.r)

    return model, tokenizer, checkpoint_dir, lora_rank


def _last_valid_token_index(attention_mask: Optional[torch.Tensor], seq_len: int) -> int:
    if attention_mask is None:
        return max(0, seq_len - 1)
    mask = attention_mask.detach().reshape(-1)
    if mask.numel() == 0:
        return max(0, seq_len - 1)
    valid_count = int(mask.to(dtype=torch.long).sum().item())
    return max(0, min(seq_len - 1, valid_count - 1))


def _extract_final_hidden_representation(
    model: Any,
    encoded: Dict[str, torch.Tensor],
) -> torch.Tensor:
    outputs = model(**encoded, return_dict=True, output_hidden_states=True)
    hidden_states = getattr(outputs, "hidden_states", None)
    if not isinstance(hidden_states, (tuple, list)) or not hidden_states:
        raise ValueError(
            "Task vectors require outputs.hidden_states[-1], but the model forward output "
            "did not provide a non-empty hidden_states sequence under output_hidden_states=True."
        )
    final_hidden = hidden_states[-1]
    if not isinstance(final_hidden, torch.Tensor):
        raise ValueError(
            "Task vectors require outputs.hidden_states[-1] to be a tensor, "
            f"but received {type(final_hidden)!r}."
        )
    final_hidden = final_hidden.detach()
    if final_hidden.ndim == 3:
        last_index = _last_valid_token_index(encoded.get("attention_mask"), int(final_hidden.size(1)))
        return final_hidden[0, last_index, :].to(dtype=torch.float32)
    if final_hidden.ndim == 2:
        return final_hidden[0].to(dtype=torch.float32)
    if final_hidden.ndim == 1:
        return final_hidden.to(dtype=torch.float32)
    raise ValueError(
        f"Expected outputs.hidden_states[-1] to be 1D, 2D, or 3D, but received shape {tuple(final_hidden.shape)}."
    )


def _output_paths(
    task_vectors_dir: str,
    task_name: str,
) -> Tuple[str, str]:
    normalized = normalize_task_name(task_name)
    root_output_path = os.path.join(task_vectors_dir, f"{normalized}_hidden_state.pth")
    metadata_path = os.path.join(task_vectors_dir, f"{normalized}_hidden_state.meta.json")
    return root_output_path, metadata_path


def generate_task_vector(
    config: Dict[str, Any],
    task_name: str,
    overwrite: bool = False,
) -> TaskVectorGenerationResult:
    normalized_task_name = normalize_task_name(task_name)
    generation_cfg = config.get("task_vector_generation", {})
    split_name = str(generation_cfg.get("split", "train")).strip().lower()
    max_samples = int(generation_cfg.get("max_samples", 30))
    if max_samples <= 0:
        raise ValueError("task_vector_generation.max_samples must be positive.")

    task_config = _load_task_config(config, normalized_task_name)
    task_vectors_dir = resolve_project_path(
        str(config.get("paths", {}).get("task_vectors_dir", "task_vectors")),
        _project_root(),
    )
    ensure_dir(task_vectors_dir)

    prefer_official_dataset = bool(
        generation_cfg.get(
            "prefer_official_dataset",
            config.get("runtime", {}).get(
                "prefer_official_dataset",
                task_config.get("data", {}).get("prefer_official_dataset", False),
            ),
        )
    )
    device = _resolve_device(config)

    model, tokenizer, checkpoint_dir, lora_rank = _build_model_and_tokenizer(
        global_config=config,
        task_name=normalized_task_name,
        task_config=task_config,
        device=device,
    )

    output_path, metadata_path = _output_paths(
        task_vectors_dir=task_vectors_dir,
        task_name=normalized_task_name,
    )
    if not overwrite and os.path.isfile(output_path):
        metadata = {
            "task_name": normalized_task_name,
            "checkpoint_dir": checkpoint_dir,
            "split_name": split_name,
            "num_samples": 0,
            "hidden_dim": int(torch.load(output_path, map_location="cpu", weights_only=False).numel()),
            "output_path": output_path,
            "metadata_path": metadata_path,
            "status": "skipped_existing",
        }
        save_json(metadata_path, metadata)
        return TaskVectorGenerationResult(
            task_name=normalized_task_name,
            checkpoint_dir=checkpoint_dir,
            split_name=split_name,
            num_samples=0,
            hidden_dim=int(metadata["hidden_dim"]),
            output_path=output_path,
            metadata_path=metadata_path,
        )

    raw_dataset = _load_raw_dataset(
        task_name=normalized_task_name,
        task_config=task_config,
        split_name=split_name,
        prefer_official_dataset=prefer_official_dataset,
    )
    data_cfg = task_config.get("data", {})
    text_columns = list(data_cfg.get("text_columns") or [])
    if not text_columns:
        raise ValueError(f"Task config missing data.text_columns for {normalized_task_name}")
    if len(text_columns) > 2:
        raise NotImplementedError("Current task vector generation only supports up to two text columns.")
    max_length = int(data_cfg.get("max_length", 128))

    sample_vectors: List[torch.Tensor] = []
    with torch.no_grad():
        for record in raw_dataset:
            if len(sample_vectors) >= max_samples:
                break
            texts = ["" if record.get(column) is None else str(record.get(column)) for column in text_columns]
            if len(texts) == 1:
                encoded = tokenizer(
                    texts[0],
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
            else:
                encoded = tokenizer(
                    texts[0],
                    texts[1],
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            sample_vectors.append(_extract_final_hidden_representation(model, encoded))

    if not sample_vectors:
        raise ValueError(f"No samples were available to generate task vector for {normalized_task_name}.")

    mean_vector = torch.stack(sample_vectors, dim=0).mean(dim=0).detach().cpu().float()

    ensure_dir(os.path.dirname(output_path))
    torch.save(mean_vector, output_path)

    metadata = {
        "task_name": normalized_task_name,
        "checkpoint_dir": checkpoint_dir,
        "split_name": split_name,
        "num_samples": len(sample_vectors),
        "hidden_dim": int(mean_vector.numel()),
        "output_path": output_path,
        "task_config_name": task_config.get("experiment", {}).get("name"),
        "pretrained_checkpoint": task_config.get("model", {}).get("pretrained_checkpoint"),
        "text_columns": text_columns,
        "max_length": max_length,
        "lora_rank": lora_rank,
        "pooling": "hidden_states[-1]_last_valid_step_mean_over_samples",
        "representation_source": "outputs.hidden_states[-1]",
    }
    save_json(metadata_path, metadata)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return TaskVectorGenerationResult(
        task_name=normalized_task_name,
        checkpoint_dir=checkpoint_dir,
        split_name=split_name,
        num_samples=len(sample_vectors),
        hidden_dim=int(mean_vector.numel()),
        output_path=output_path,
        metadata_path=metadata_path,
    )


def generate_task_vectors(
    config: Dict[str, Any],
    task_names: Optional[Iterable[str]] = None,
    overwrite: Optional[bool] = None,
) -> List[TaskVectorGenerationResult]:
    generation_cfg = config.get("task_vector_generation", {})
    effective_overwrite = bool(generation_cfg.get("overwrite", False)) if overwrite is None else overwrite

    checkpoints_root = resolve_project_path(
        str(config.get("paths", {}).get("checkpoints_root", "checkpoints")),
        _project_root(),
    )
    resolved_tasks = list(task_names) if task_names else list(config.get("adapter_bank", {}).get("tasks") or [])
    if not resolved_tasks:
        resolved_tasks = infer_available_tasks(checkpoints_root)

    results: List[TaskVectorGenerationResult] = []
    seen = set()
    for task_name in resolved_tasks:
        normalized = normalize_task_name(task_name)
        if normalized in seen:
            continue
        seen.add(normalized)
        results.append(generate_task_vector(config=config, task_name=normalized, overwrite=effective_overwrite))
    return results


def ensure_task_vectors(
    config: Dict[str, Any],
    task_names: Optional[Iterable[str]] = None,
    overwrite: Optional[bool] = None,
) -> List[TaskVectorGenerationResult]:
    generation_cfg = config.get("task_vector_generation", {})
    effective_overwrite = bool(generation_cfg.get("overwrite", False)) if overwrite is None else overwrite

    checkpoints_root = resolve_project_path(
        str(config.get("paths", {}).get("checkpoints_root", "checkpoints")),
        _project_root(),
    )
    resolved_tasks = list(task_names) if task_names else list(config.get("adapter_bank", {}).get("tasks") or [])
    if not resolved_tasks:
        resolved_tasks = infer_available_tasks(checkpoints_root)

    task_vectors_dir = resolve_project_path(
        str(config.get("paths", {}).get("task_vectors_dir", "task_vectors")),
        _project_root(),
    )
    results: List[TaskVectorGenerationResult] = []

    seen = set()
    for task_name in resolved_tasks:
        normalized = normalize_task_name(task_name)
        if normalized in seen:
            continue
        seen.add(normalized)

        output_path, _ = _output_paths(
            task_vectors_dir=task_vectors_dir,
            task_name=normalized,
        )
        has_existing = os.path.isfile(output_path)
        if has_existing and not effective_overwrite:
            continue
        results.append(generate_task_vector(config=config, task_name=normalized, overwrite=effective_overwrite))

    return results

from __future__ import annotations

import json
import os
import posixpath
from datetime import datetime
from typing import Any, Dict, List

import torch


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def resolve_torch_device(requested: Any = "cuda") -> torch.device:
    if isinstance(requested, torch.device):
        candidate = requested
    else:
        requested_name = str(requested or "auto").strip()
        if not requested_name or requested_name.lower() == "auto":
            requested_name = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            candidate = torch.device(requested_name)
        except (TypeError, RuntimeError, ValueError):
            candidate = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if candidate.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return candidate


def safe_torch_load(path: str, map_location: Any = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def remove_file_if_exists(path: str) -> bool:
    try:
        os.remove(path)
        return True
    except FileNotFoundError:
        return False


def save_json(path: str, payload: Dict[str, Any]) -> str:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return path


def append_jsonl(path: str, payload: Dict[str, Any]) -> str:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return path


def _require_existing_parent_dir(path: str) -> str:
    parent_dir = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(parent_dir):
        raise FileNotFoundError(f"Required parent directory does not exist: {parent_dir}")
    return parent_dir


def save_json_existing_parent(path: str, payload: Dict[str, Any]) -> str:
    _require_existing_parent_dir(path)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return path


def append_jsonl_existing_parent(path: str, payload: Dict[str, Any]) -> str:
    _require_existing_parent_dir(path)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return path


def _deep_merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge_dicts(dict(merged[key]), dict(value))
        else:
            merged[key] = value
    return merged


def _load_mapping_file(path: str) -> Dict[str, Any]:
    ext = os.path.splitext(path)[1].lower()
    with open(path, "r", encoding="utf-8") as handle:
        if ext == ".json":
            data = json.load(handle)
        else:
            try:
                import yaml  # type: ignore
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "PyYAML is required to load YAML configs in this environment."
                ) from exc

            data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a mapping: {path}")
    return dict(data)


def load_config_file(path: str) -> Dict[str, Any]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Config file does not exist: {path}")
    visited: List[str] = []

    def _load_recursive(current_path: str) -> Dict[str, Any]:
        resolved_path = os.path.abspath(current_path)
        if resolved_path in visited:
            cycle = " -> ".join(visited + [resolved_path])
            raise ValueError(f"Config base inheritance cycle detected: {cycle}")
        visited.append(resolved_path)
        try:
            data = _load_mapping_file(resolved_path)
            base_config = data.pop("base_config", None)
            if not base_config:
                return data
            base_path = str(base_config)
            if not os.path.isabs(base_path):
                base_path = os.path.abspath(os.path.join(os.path.dirname(resolved_path), base_path))
            base_data = _load_recursive(base_path)
            return _deep_merge_dicts(base_data, data)
        finally:
            visited.pop()

    return _load_recursive(path)


def resolve_project_path(path: str, project_root: str) -> str:
    if path.startswith("/"):
        return path
    if os.path.isabs(path):
        return os.path.abspath(path)
    return os.path.abspath(os.path.join(project_root, path))


def resolve_path_from_dir_or_project(path: str, *, base_dir: str, project_root: str) -> str:
    if path.startswith("/"):
        return path
    if os.path.isabs(path):
        return os.path.abspath(path)
    if os.path.dirname(path):
        return os.path.abspath(os.path.join(project_root, path))
    return os.path.abspath(os.path.join(base_dir, path))


def join_config_path(base: str, *parts: str) -> str:
    if str(base).startswith("/"):
        return posixpath.join(str(base), *[str(part) for part in parts])
    return os.path.join(str(base), *[str(part) for part in parts])


def nested_config_diff(reference: Any, current: Any, prefix: str = "") -> List[str]:
    if isinstance(reference, dict) and isinstance(current, dict):
        diffs: List[str] = []
        for key in sorted(set(reference.keys()) | set(current.keys())):
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            if key not in reference or key not in current:
                diffs.append(child_prefix)
                continue
            diffs.extend(nested_config_diff(reference[key], current[key], child_prefix))
        return diffs

    if isinstance(reference, list) and isinstance(current, list):
        if len(reference) != len(current):
            return [prefix or "<root>"]
        diffs: List[str] = []
        for idx, (left_item, right_item) in enumerate(zip(reference, current)):
            child_prefix = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
            diffs.extend(nested_config_diff(left_item, right_item, child_prefix))
        return diffs

    if reference != current:
        return [prefix or "<root>"]
    return []


def now_timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def tensor_dict_to_cpu(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone() if isinstance(value, torch.Tensor) else value
        for key, value in state_dict.items()
    }


def to_serializable(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(key): to_serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_serializable(item) for item in value]
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()
        return value.detach().cpu().tolist()
    return str(value)

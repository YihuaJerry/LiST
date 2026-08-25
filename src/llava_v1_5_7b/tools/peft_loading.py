from __future__ import annotations

import hashlib
import os
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn

from ..model.adapters import load_adapter_state_dict
from ..model.tasks import is_regression_task


def adapter_weight_path(checkpoint_dir: str) -> str:
    safetensors_path = os.path.join(checkpoint_dir, "adapter_model.safetensors")
    if os.path.isfile(safetensors_path):
        return safetensors_path
    bin_path = os.path.join(checkpoint_dir, "adapter_model.bin")
    if os.path.isfile(bin_path):
        return bin_path
    raise FileNotFoundError(f"Could not find adapter_model.safetensors or adapter_model.bin in {checkpoint_dir}")


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configure_sequence_classifier_config(config_obj: Any, task_name: str, num_labels: int) -> Any:
    resolved_num_labels = int(num_labels)
    problem_type = "regression" if is_regression_task(task_name) else "single_label_classification"
    config_obj.num_labels = resolved_num_labels
    config_obj.problem_type = problem_type
    if problem_type != "regression":
        config_obj.label2id = {str(index): index for index in range(resolved_num_labels)}
        config_obj.id2label = {index: str(index) for index in range(resolved_num_labels)}
    return config_obj


def _get_submodule_or_none(model: nn.Module, module_path: str) -> Optional[nn.Module]:
    try:
        return model.get_submodule(module_path)
    except Exception:
        return None


def _copy_parameter_if_compatible(module: nn.Module, parameter_name: str, value: torch.Tensor) -> bool:
    target = getattr(module, parameter_name, None)
    if not isinstance(target, torch.nn.Parameter):
        return False
    if tuple(target.shape) != tuple(value.shape):
        return False
    target.data.copy_(value.to(device=target.device, dtype=target.dtype))
    return True


def _copy_modules_to_save_parameter(
    peft_model: nn.Module,
    *,
    module_path: str,
    adapter_name: str,
    parameter_name: str,
    value: torch.Tensor,
) -> bool:
    wrapper = _get_submodule_or_none(peft_model, module_path)
    if wrapper is None:
        return False

    module_dict = getattr(wrapper, "modules_to_save", None)
    copied = False
    if isinstance(module_dict, nn.ModuleDict) and adapter_name in module_dict:
        copied = _copy_parameter_if_compatible(module_dict[adapter_name], parameter_name, value)
    if not copied and isinstance(module_dict, nn.ModuleDict) and "default" in module_dict:
        copied = _copy_parameter_if_compatible(module_dict["default"], parameter_name, value)
    original_module = getattr(wrapper, "original_module", None)
    if original_module is not None:
        _copy_parameter_if_compatible(original_module, parameter_name, value)
    if not copied:
        copied = _copy_parameter_if_compatible(wrapper, parameter_name, value)
    return copied


def _active_adapter_name(peft_model: nn.Module, preferred_adapter_name: Optional[str] = None) -> str:
    peft_config = getattr(peft_model, "peft_config", None) or {}
    if isinstance(peft_config, dict) and peft_config:
        if preferred_adapter_name and preferred_adapter_name in peft_config:
            return str(preferred_adapter_name)
        return str(next(iter(peft_config.keys())))
    return str(preferred_adapter_name or "default")


def activate_peft_adapter(peft_model: nn.Module, preferred_adapter_name: Optional[str] = None) -> str:
    adapter_name = _active_adapter_name(peft_model, preferred_adapter_name)
    enable_layers = getattr(peft_model, "enable_adapter_layers", None)
    if callable(enable_layers):
        try:
            enable_layers()
        except Exception:
            pass
    set_adapter = getattr(peft_model, "set_adapter", None)
    if callable(set_adapter):
        try:
            set_adapter(adapter_name)
        except Exception:
            pass
    return adapter_name


def restore_modules_to_save_weights(
    peft_model: nn.Module,
    checkpoint_dir: str,
    active_adapter_name: Optional[str] = None,
) -> List[str]:
    try:
        adapter_state = load_adapter_state_dict(checkpoint_dir)
    except Exception:
        return []

    active_adapter = _active_adapter_name(peft_model, active_adapter_name)
    peft_config = getattr(peft_model, "peft_config", None) or {}
    active_config = peft_config.get(active_adapter) if isinstance(peft_config, dict) else None
    configured_modules = set(getattr(active_config, "modules_to_save", None) or [])
    restored: List[str] = []

    for key, value in adapter_state.items():
        marker = ".modules_to_save."
        if marker not in key:
            if any(lora_marker in key for lora_marker in ("lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B")):
                continue
            if not key.endswith((".weight", ".bias")):
                continue
            module_path, parameter_name = key.rsplit(".", 1)
            leaf_module_name = module_path.rsplit(".", 1)[-1]
            if configured_modules and leaf_module_name not in configured_modules:
                continue
            adapter_name = active_adapter
        else:
            module_path, suffix = key.split(marker, 1)
            parts = suffix.split(".")
            if len(parts) >= 2 and parts[0] in {active_adapter, "default"}:
                adapter_name = active_adapter
                parameter_name = ".".join(parts[1:])
            else:
                adapter_name = active_adapter
                parameter_name = suffix
        if parameter_name not in {"weight", "bias"}:
            continue

        if _copy_modules_to_save_parameter(
            peft_model,
            module_path=module_path,
            adapter_name=adapter_name,
            parameter_name=parameter_name,
            value=value,
        ):
            restored.append(key)

    return restored


def load_peft_model_like_version5(
    peft_model_cls: Any,
    base_model: nn.Module,
    checkpoint_dir: str,
    *,
    adapter_name: Optional[str] = None,
    is_trainable: bool = False,
) -> Tuple[nn.Module, str]:
    kwargs = {"is_trainable": is_trainable, "autocast_adapter_dtype": False}
    if adapter_name:
        kwargs["adapter_name"] = adapter_name
    try:
        peft_model = peft_model_cls.from_pretrained(base_model, checkpoint_dir, **kwargs)
    except TypeError:
        kwargs.pop("autocast_adapter_dtype", None)
        try:
            peft_model = peft_model_cls.from_pretrained(base_model, checkpoint_dir, **kwargs)
        except TypeError:
            if "adapter_name" not in kwargs:
                raise
            kwargs.pop("adapter_name", None)
            peft_model = peft_model_cls.from_pretrained(base_model, checkpoint_dir, **kwargs)

    active_adapter = activate_peft_adapter(peft_model, adapter_name)
    restored_modules = restore_modules_to_save_weights(peft_model, checkpoint_dir, active_adapter)
    try:
        adapter_hash = file_sha256(adapter_weight_path(checkpoint_dir))
    except Exception:
        adapter_hash = ""
    setattr(peft_model, "_cma_lora_restored_modules_to_save", restored_modules)
    setattr(peft_model, "_cma_lora_adapter_sha256", adapter_hash)
    setattr(peft_model, "_cma_lora_active_adapter_name", active_adapter)
    return peft_model, active_adapter

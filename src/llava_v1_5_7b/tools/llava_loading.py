from __future__ import annotations

import importlib.util
import os
import sys
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from PIL import Image


def _ensure_local_llava_path() -> None:
    eval_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "eval"))
    if eval_root not in sys.path:
        sys.path.insert(0, eval_root)


@lru_cache(maxsize=1)
def load_llava_libs() -> Dict[str, Any]:
    _ensure_local_llava_path()
    from transformers import AutoTokenizer  # type: ignore

    from llava.constants import (
        DEFAULT_IMAGE_PATCH_TOKEN,
        DEFAULT_IMAGE_TOKEN,
        DEFAULT_IM_END_TOKEN,
        DEFAULT_IM_START_TOKEN,
        IMAGE_TOKEN_INDEX,
    )
    from llava.conversation import SeparatorStyle, conv_templates
    from llava.mm_utils import KeywordsStoppingCriteria, process_images, tokenizer_image_token
    from llava.model.language_model.llava_llama import (
        LlavaConfig,
        LlavaLlamaForCausalLM,
    )

    return {
        "AutoTokenizer": AutoTokenizer,
        "DEFAULT_IMAGE_PATCH_TOKEN": DEFAULT_IMAGE_PATCH_TOKEN,
        "DEFAULT_IMAGE_TOKEN": DEFAULT_IMAGE_TOKEN,
        "DEFAULT_IM_END_TOKEN": DEFAULT_IM_END_TOKEN,
        "DEFAULT_IM_START_TOKEN": DEFAULT_IM_START_TOKEN,
        "IMAGE_TOKEN_INDEX": IMAGE_TOKEN_INDEX,
        "SeparatorStyle": SeparatorStyle,
        "conv_templates": conv_templates,
        "process_images": process_images,
        "tokenizer_image_token": tokenizer_image_token,
        "KeywordsStoppingCriteria": KeywordsStoppingCriteria,
        "LlavaConfig": LlavaConfig,
        "LlavaLlamaForCausalLM": LlavaLlamaForCausalLM,
    }


def normalize_non_lora_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    normalized = {
        (key[11:] if key.startswith("base_model.") else key): value
        for key, value in state_dict.items()
        if isinstance(value, torch.Tensor)
    }
    if any(key.startswith("model.model.") for key in normalized):
        normalized = {
            (key[6:] if key.startswith("model.") else key): value
            for key, value in normalized.items()
        }
    return normalized


def load_non_lora_trainables(model: torch.nn.Module, checkpoint_dir: str) -> List[str]:
    path = os.path.join(checkpoint_dir, "non_lora_trainables.bin")
    if not os.path.isfile(path):
        return []
    state_dict = torch.load(path, map_location="cpu")
    if not isinstance(state_dict, dict):
        raise TypeError(f"non_lora_trainables.bin is not a state dict: {path}")
    normalized = normalize_non_lora_state_dict(state_dict)
    model_state = model.state_dict()
    filtered: Dict[str, torch.Tensor] = {}
    skipped: List[str] = []
    for key, value in normalized.items():
        target = model_state.get(key)
        if target is None or tuple(target.shape) != tuple(value.shape):
            skipped.append(key)
            continue
        filtered[key] = value
    incompatible = model.load_state_dict(filtered, strict=False)
    missing = list(getattr(incompatible, "missing_keys", []) or [])
    unexpected = list(getattr(incompatible, "unexpected_keys", []) or [])
    return missing + unexpected + skipped


def resolve_attn_impl(attn_impl: Any = "") -> str:
    requested = str(attn_impl or "").strip().lower()
    if requested in {"", "none", "default", "eager"}:
        return ""
    if requested in {"auto", "flash_auto", "flash-attn-auto"}:
        requested = "flash_attention_2"
    if requested in {"flash", "flash_attn", "flash-attn", "flash_attention_2"}:
        if importlib.util.find_spec("flash_attn") is None:
            print(
                "[LLAVA method] flash_attn is not installed; falling back to the default attention implementation.",
                flush=True,
            )
            return ""
        return "flash_attention_2"
    if requested == "sdpa":
        return ""
    return str(attn_impl)


def _resolved_model_kwargs(torch_dtype: Any, attn_impl: str) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {"low_cpu_mem_usage": True}
    if torch_dtype != "auto":
        kwargs["torch_dtype"] = torch_dtype
    resolved_attn_impl = resolve_attn_impl(attn_impl)
    if resolved_attn_impl:
        kwargs["attn_implementation"] = resolved_attn_impl
    return kwargs


def prepare_llava_tokenizer_and_vision(
    model: Any,
    tokenizer: Any,
    *,
    device: torch.device,
    vision_dtype: Optional[torch.dtype] = None,
    libs: Dict[str, Any],
) -> Any:
    if getattr(model.config, "mm_use_im_patch_token", True):
        tokenizer.add_tokens([libs["DEFAULT_IMAGE_PATCH_TOKEN"]], special_tokens=True)
    if getattr(model.config, "mm_use_im_start_end", False):
        tokenizer.add_tokens(
            [libs["DEFAULT_IM_START_TOKEN"], libs["DEFAULT_IM_END_TOKEN"]],
            special_tokens=True,
        )
    model.resize_token_embeddings(len(tokenizer))

    vision_tower = model.get_vision_tower()
    if hasattr(vision_tower, "is_loaded") and not vision_tower.is_loaded:
        vision_tower.load_model()
    if vision_dtype is None:
        vision_dtype = torch.float16
    vision_tower.to(device=device, dtype=vision_dtype)
    return vision_tower.image_processor


def build_llava_base_model_and_tokenizer(
    *,
    base_model_path: str,
    adapter_reference_dir: str,
    device: torch.device,
    torch_dtype: Any,
    attn_impl: str,
    non_lora_checkpoint_dir: Optional[str] = None,
) -> Tuple[Any, Any, Any, Dict[str, Any]]:
    libs = load_llava_libs()
    tokenizer = libs["AutoTokenizer"].from_pretrained(base_model_path, use_fast=False)
    llava_config = libs["LlavaConfig"].from_pretrained(adapter_reference_dir)
    model = libs["LlavaLlamaForCausalLM"].from_pretrained(
        base_model_path,
        config=llava_config,
        **_resolved_model_kwargs(torch_dtype, attn_impl),
    )
    token_num, token_dim = model.lm_head.out_features, model.lm_head.in_features
    if model.lm_head.weight.shape[0] != token_num:
        model.lm_head.weight = nn.Parameter(
            torch.empty(token_num, token_dim, device=model.lm_head.weight.device, dtype=model.lm_head.weight.dtype)
        )
        model.model.embed_tokens.weight = nn.Parameter(
            torch.empty(
                token_num,
                token_dim,
                device=model.model.embed_tokens.weight.device,
                dtype=model.model.embed_tokens.weight.dtype,
            )
        )
    if non_lora_checkpoint_dir:
        load_non_lora_trainables(model, non_lora_checkpoint_dir)

    model.to(device)
    vision_dtype = torch.float16
    if torch_dtype in {torch.float16, torch.bfloat16, torch.float32}:
        vision_dtype = torch_dtype
    image_processor = prepare_llava_tokenizer_and_vision(
        model,
        tokenizer,
        device=device,
        vision_dtype=vision_dtype,
        libs=libs,
    )
    model.eval()
    return model, tokenizer, image_processor, libs


def build_llava_prompt(
    *,
    question_text: str,
    conv_mode: str,
    mm_use_im_start_end: bool,
    has_image: bool,
    libs: Dict[str, Any],
) -> str:
    cleaned = str(question_text or "").replace("<image>\n", "").replace("<image>", "").strip()
    prompt_text = cleaned
    if has_image:
        if mm_use_im_start_end:
            image_prefix = (
                libs["DEFAULT_IM_START_TOKEN"]
                + libs["DEFAULT_IMAGE_TOKEN"]
                + libs["DEFAULT_IM_END_TOKEN"]
            )
        else:
            image_prefix = libs["DEFAULT_IMAGE_TOKEN"]
        prompt_text = image_prefix + "\n" + cleaned

    conversation = libs["conv_templates"][conv_mode].copy()
    conversation.append_message(conversation.roles[0], prompt_text)
    conversation.append_message(conversation.roles[1], None)
    return conversation.get_prompt()


def _to_image_tensor(processed: Any) -> torch.Tensor:
    if isinstance(processed, torch.Tensor):
        return processed
    if isinstance(processed, list):
        if not processed:
            raise ValueError("process_images returned an empty list.")
        if not all(isinstance(item, torch.Tensor) for item in processed):
            raise TypeError("process_images returned a non-tensor list.")
        return torch.stack(processed, dim=0)
    raise TypeError(f"Unsupported process_images return type: {type(processed)!r}")


def build_llava_inputs(
    *,
    tokenizer: Any,
    image_processor: Any,
    model_config: Any,
    libs: Dict[str, Any],
    question_text: str,
    image_path: Optional[str],
    conv_mode: str,
    device: torch.device,
    image_dtype: torch.dtype,
) -> Dict[str, Any]:
    has_image = bool(image_path)
    prompt = build_llava_prompt(
        question_text=question_text,
        conv_mode=conv_mode,
        mm_use_im_start_end=bool(getattr(model_config, "mm_use_im_start_end", False)),
        has_image=has_image,
        libs=libs,
    )
    input_ids = libs["tokenizer_image_token"](
        prompt,
        tokenizer,
        libs["IMAGE_TOKEN_INDEX"],
        return_tensors="pt",
    ).unsqueeze(0)
    encoded: Dict[str, Any] = {
        "input_ids": input_ids.to(device=device, dtype=torch.long),
        "attention_mask": torch.ones_like(input_ids, device=device, dtype=torch.long),
    }

    if not has_image:
        return encoded

    with Image.open(str(image_path)) as image_handle:
        image = image_handle.convert("RGB")
        image_size = [int(image.width), int(image.height)]
        processed = libs["process_images"]([image], image_processor, model_config)
    images = _to_image_tensor(processed)
    if images.ndim == 3:
        images = images.unsqueeze(0)
    encoded["images"] = images.to(device=device, dtype=image_dtype)
    encoded["image_sizes"] = [image_size]
    return encoded

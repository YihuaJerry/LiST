from __future__ import annotations

import gc
from typing import Dict

import torch


_MISSING_TORCH_DTYPE_FALLBACKS = {
    # Newer PEFT versions may probe this dtype name unconditionally, while older
    # torch builds do not expose it yet.
    "float8_e4m3fn": ("bfloat16", "float16", "float32"),
    "float8_e4m3fnuz": ("float8_e4m3fn", "bfloat16", "float16", "float32"),
    "float8_e5m2": ("bfloat16", "float16", "float32"),
    "float8_e5m2fnuz": ("float8_e5m2", "bfloat16", "float16", "float32"),
    "float8_e8m0fnu": ("float8_e5m2", "float8_e4m3fn", "bfloat16", "float16"),
}


def _patch_transformers_cache_compat(applied: Dict[str, str]) -> None:
    try:
        import transformers  # type: ignore
    except Exception:
        return

    cache_base = getattr(transformers, "Cache", object)
    dynamic_cache_cls = getattr(transformers, "DynamicCache", None)
    cache_utils_module = None
    try:
        import transformers.cache_utils as cache_utils_module  # type: ignore
    except Exception:
        cache_utils_module = None

    if not hasattr(transformers, "EncoderDecoderCache"):
        class EncoderDecoderCache(cache_base):  # type: ignore[misc, valid-type]
            def __init__(self, self_attention_cache=None, cross_attention_cache=None):
                self.self_attention_cache = self_attention_cache
                self.cross_attention_cache = cross_attention_cache

            @classmethod
            def from_legacy_cache(cls, past_key_values=None):
                if dynamic_cache_cls is not None and hasattr(dynamic_cache_cls, "from_legacy_cache"):
                    try:
                        self_attention_cache = dynamic_cache_cls.from_legacy_cache(past_key_values)
                    except Exception:
                        self_attention_cache = past_key_values
                else:
                    self_attention_cache = past_key_values
                return cls(self_attention_cache=self_attention_cache, cross_attention_cache=None)

            def to_legacy_cache(self):
                if self.self_attention_cache is None:
                    return None
                if hasattr(self.self_attention_cache, "to_legacy_cache"):
                    try:
                        return self.self_attention_cache.to_legacy_cache()
                    except Exception:
                        return self.self_attention_cache
                return self.self_attention_cache

            def get_seq_length(self, *args, **kwargs):
                if self.self_attention_cache is not None and hasattr(self.self_attention_cache, "get_seq_length"):
                    try:
                        return self.self_attention_cache.get_seq_length(*args, **kwargs)
                    except Exception:
                        return 0
                return 0

            def __len__(self):
                if self.self_attention_cache is not None and hasattr(self.self_attention_cache, "__len__"):
                    try:
                        return len(self.self_attention_cache)
                    except Exception:
                        return 0
                return 0

        setattr(transformers, "EncoderDecoderCache", EncoderDecoderCache)
        if cache_utils_module is not None:
            setattr(cache_utils_module, "EncoderDecoderCache", EncoderDecoderCache)
        applied["transformers.EncoderDecoderCache"] = "runtime_stub"


def ensure_peft_torch_dtype_compat() -> Dict[str, str]:
    applied: Dict[str, str] = {}
    for missing_name, fallback_names in _MISSING_TORCH_DTYPE_FALLBACKS.items():
        if hasattr(torch, missing_name):
            continue
        for fallback_name in fallback_names:
            if hasattr(torch, fallback_name):
                setattr(torch, missing_name, getattr(torch, fallback_name))
                applied[missing_name] = fallback_name
                break

    # Newer PEFT versions import this helper from accelerate, while some older
    # accelerate builds used in existing training environments do not expose it.
    try:
        import accelerate.utils.memory as accelerate_memory  # type: ignore

        if not hasattr(accelerate_memory, "clear_device_cache"):
            def _clear_device_cache(device=None):  # type: ignore[no-untyped-def]
                del device
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            setattr(accelerate_memory, "clear_device_cache", _clear_device_cache)
            applied["accelerate.utils.memory.clear_device_cache"] = "runtime_stub"
    except Exception:
        pass

    _patch_transformers_cache_compat(applied)
    return applied

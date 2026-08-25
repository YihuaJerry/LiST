from __future__ import annotations

from typing import Dict

import torch


_MISSING_TORCH_DTYPE_FALLBACKS = {
    # Newer PEFT versions may probe this dtype name unconditionally, while older
    # torch builds do not expose it yet.
    "float8_e8m0fnu": ("float8_e5m2", "float8_e4m3fn", "bfloat16", "float16"),
}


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
    return applied

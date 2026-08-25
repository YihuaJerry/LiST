"""Qwen3-VL inference helpers used by ``qwen_eval/model_vqa.py``.

The functions here intentionally avoid any task-specific behaviour. The
per-task prompts already live in the ``text`` field of every MM-MergeBench
instruction file, so a single generic inference loop is enough to produce
JSONL prediction files compatible with the vendored qwen_eval.scoring.

Public entry points:
    * :func:`load_model_and_processor` builds a (base + optional LoRA)
      :class:`Qwen3VLForConditionalGeneration` ready for ``model.generate``.
    * :func:`generate_for_question` tokenises one ``(question, image)``
      record and returns the decoded model output.
    * :func:`run_inference` walks a question file end-to-end and writes the
      JSONL records consumed by ``qwen_eval.scoring.eval_*``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from .path_utils import resolve_image_path_with_fallbacks
from .postprocess import available_tasks, normalize_answer


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def add_common_args(parser: argparse.ArgumentParser) -> None:
    """Register flags shared by every per-task ``model_*.py`` script.

    Flag names follow the LLaVA-style ``model_vqa_*.py`` convention so existing
    ``scripts/eval_merge/*.sh`` driver patterns transfer one-to-one.
    """

    parser.add_argument("--model-path", type=str, required=True,
                        help="Path to a Qwen3-VL LoRA adapter directory or a fully merged checkpoint.")
    parser.add_argument("--model-base", type=str, default=None,
                        help="Base Qwen3-VL checkpoint when --model-path is a LoRA adapter.")
    parser.add_argument("--question-file", type=str, required=True,
                        help="JSON list with `question_id`, `image`, `text` fields.")
    parser.add_argument("--image-folder", type=str, required=True,
                        help="Directory used as image_folder for the fuzzy resolver.")
    parser.add_argument("--answers-file", type=str, required=True)
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-pixels", type=int, default=401408,
                        help="Override processor.image_processor.max_pixels (in pixels).")
    parser.add_argument("--min-pixels", type=int, default=12544)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--attn-impl", type=str, default="sdpa",
                        choices=("sdpa", "eager", "flash_attention_2"),
                        help="`flash_attention_2` requires the flash-attn package.")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Optional cap on the number of samples (for smoke tests).")
    parser.add_argument("--task", type=str, default="none",
                        choices=available_tasks(),
                        help=("Per-task output normalizer applied before writing the "
                              "JSONL. ``none`` keeps Qwen3-VL's raw text. See "
                              "``qwen_eval/postprocess.py`` for what each tag does."))


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def _is_lora_adapter(path: str) -> bool:
    return os.path.isfile(os.path.join(path, "adapter_config.json"))


def load_model_and_processor(
    model_path: str,
    *,
    model_base: Optional[str] = None,
    dtype: str = "bfloat16",
    attn_impl: str = "sdpa",
    device: str = "cuda",
    min_pixels: Optional[int] = None,
    max_pixels: Optional[int] = None,
) -> Tuple[Qwen3VLForConditionalGeneration, Any]:
    torch_dtype = _DTYPE_MAP[dtype]
    is_adapter = _is_lora_adapter(model_path)
    base_for_processor = model_base if (is_adapter and model_base) else model_path

    if is_adapter:
        if not model_base:
            raise ValueError(
                f"{model_path!r} looks like a LoRA adapter directory but "
                "no --model-base was provided."
            )
        from peft import PeftModel

        base_model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_base,
            torch_dtype=torch_dtype,
            attn_implementation=attn_impl,
        )
        model = PeftModel.from_pretrained(base_model, model_path)
        model = model.merge_and_unload() if hasattr(model, "merge_and_unload") else model
    else:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            attn_implementation=attn_impl,
        )

    model.eval()
    model.to(device)

    processor = AutoProcessor.from_pretrained(base_for_processor)
    if min_pixels is not None or max_pixels is not None:
        ip = processor.image_processor
        if hasattr(ip, "min_pixels") and min_pixels is not None:
            ip.min_pixels = int(min_pixels)
        if hasattr(ip, "max_pixels") and max_pixels is not None:
            ip.max_pixels = int(max_pixels)
        if hasattr(ip, "size") and isinstance(ip.size, dict):
            if min_pixels is not None:
                ip.size["shortest_edge"] = int(min_pixels)
            if max_pixels is not None:
                ip.size["longest_edge"] = int(max_pixels)
    return model, processor


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def build_messages(
    question_text: str,
    *,
    image_path: Optional[str],
) -> List[Dict[str, Any]]:
    """Construct a single-turn message for Qwen3-VL.

    The MM-MergeBench instruction files include a leading ``<image>\\n`` token
    in the conversations field but the ``text`` field already strips it; we
    additionally guard against a stray ``<image>`` placeholder in case future
    splits keep it.
    """
    cleaned = question_text.replace("<image>\n", "").replace("<image>", "").strip()
    content: List[Dict[str, Any]] = []
    if image_path:
        content.append({"type": "image", "image": image_path})
    content.append({"type": "text", "text": cleaned})
    return [{"role": "user", "content": content}]


def generate_for_question(
    model: Qwen3VLForConditionalGeneration,
    processor: Any,
    *,
    question_text: str,
    image_path: Optional[str],
    temperature: float = 0.0,
    top_p: Optional[float] = None,
    num_beams: int = 1,
    max_new_tokens: int = 128,
) -> str:
    messages = build_messages(question_text, image_path=image_path)
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {k: (v.to(model.device) if hasattr(v, "to") else v) for k, v in inputs.items()}

    do_sample = temperature is not None and temperature > 0
    gen_kwargs: Dict[str, Any] = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        num_beams=num_beams,
        use_cache=True,
    )
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        if top_p is not None:
            gen_kwargs["top_p"] = float(top_p)

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)
    prompt_len = inputs["input_ids"].shape[1]
    generated = output_ids[0][prompt_len:]
    text = processor.tokenizer.decode(generated, skip_special_tokens=True)
    return text.strip()


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------


def load_questions(question_file: str) -> List[Dict[str, Any]]:
    with open(question_file, "r", encoding="utf-8") as handle:
        text = handle.read().strip()
    if not text:
        return []
    if text.lstrip().startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def get_chunk(records: List[Dict[str, Any]], num_chunks: int, chunk_idx: int) -> List[Dict[str, Any]]:
    if num_chunks <= 1:
        return records
    chunk_size = math.ceil(len(records) / num_chunks)
    start = chunk_idx * chunk_size
    end = start + chunk_size
    return records[start:end]


def _short_uuid() -> str:
    try:
        import shortuuid

        return shortuuid.uuid()
    except ImportError:  # pragma: no cover
        import uuid

        return uuid.uuid4().hex[:22]


def run_inference(args: argparse.Namespace) -> str:
    """Drive the full inference loop. Returns the answers file path."""

    model, processor = load_model_and_processor(
        args.model_path,
        model_base=args.model_base,
        dtype=args.dtype,
        attn_impl=args.attn_impl,
        device=args.device,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )

    questions = load_questions(args.question_file)
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
    if args.max_samples is not None:
        questions = questions[: args.max_samples]

    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file) or ".", exist_ok=True)
    model_id = Path(args.model_path).resolve().name or "qwen3_vl"

    skipped: List[str] = []
    with open(answers_file, "w", encoding="utf-8") as handle:
        for item in tqdm(questions, desc=Path(args.answers_file).name):
            qid = item["question_id"]
            cur_prompt = item.get("text", "")
            image_field = item.get("image")
            image_path: Optional[str] = None
            if image_field:
                try:
                    image_path = resolve_image_path_with_fallbacks(
                        image_field,
                        image_folder=args.image_folder,
                        data_paths=(args.question_file,),
                    )
                except FileNotFoundError as exc:
                    skipped.append(f"{qid}: {exc}")
                    continue
                # Sanity check: open once to confirm decodability.
                try:
                    with Image.open(image_path) as img:
                        img.verify()
                except Exception as exc:  # pragma: no cover - best effort
                    skipped.append(f"{qid}: image decode failed - {exc}")
                    continue

            try:
                raw_text = generate_for_question(
                    model,
                    processor,
                    question_text=cur_prompt,
                    image_path=image_path,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    num_beams=args.num_beams,
                    max_new_tokens=args.max_new_tokens,
                )
            except Exception as exc:  # pragma: no cover - keep going on bad samples
                skipped.append(f"{qid}: generate failed - {exc}")
                continue

            answer_text = normalize_answer(raw_text, args.task)
            metadata: Dict[str, Any] = {"task": args.task}
            if answer_text != raw_text:
                metadata["raw_text"] = raw_text

            handle.write(json.dumps({
                "question_id": qid,
                "prompt": cur_prompt,
                "text": answer_text,
                "answer_id": _short_uuid(),
                "model_id": model_id,
                "metadata": metadata,
            }) + "\n")
            handle.flush()

    if skipped:
        log_path = answers_file + ".skipped.log"
        with open(log_path, "w", encoding="utf-8") as fp:
            fp.write("\n".join(skipped))
        print(f"[run_inference] {len(skipped)} skipped samples logged to {log_path}")

    return answers_file

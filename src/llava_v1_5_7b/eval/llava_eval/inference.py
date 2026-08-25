"""Generic LLaVA inference helpers used by ``llava_eval/model_vqa.py``."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from PIL import Image
from tqdm import tqdm

from ...tools.llava_loading import build_llava_base_model_and_tokenizer, build_llava_inputs
from ...tools.peft_loading import load_peft_model_like_version5
from ...tools.torch_compat import ensure_peft_torch_dtype_compat

from .path_utils import resolve_image_path
from .postprocess import available_tasks, normalize_answer


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model-path", type=str, required=True, help="LoRA adapter directory.")
    parser.add_argument("--model-base", type=str, required=True, help="Base LLaVA checkpoint.")
    parser.add_argument("--question-file", type=str, required=True)
    parser.add_argument("--image-folder", type=str, required=True)
    parser.add_argument("--answers-file", type=str, required=True)
    parser.add_argument("--conv-mode", type=str, default="vicuna_v1")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="float16", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--attn-impl", type=str, default="sdpa", choices=("sdpa", "eager", "flash_attention_2"))
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--task", type=str, default="none", choices=available_tasks())


_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def load_model_components(args: argparse.Namespace):
    ensure_peft_torch_dtype_compat()
    from peft import PeftModel  # type: ignore

    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    model, tokenizer, image_processor, llava_libs = build_llava_base_model_and_tokenizer(
        base_model_path=args.model_base,
        adapter_reference_dir=args.model_path,
        device=device,
        torch_dtype=_DTYPE_MAP[args.dtype],
        attn_impl=args.attn_impl,
        non_lora_checkpoint_dir=args.model_path,
    )
    model, _ = load_peft_model_like_version5(
        PeftModel,
        model,
        args.model_path,
        is_trainable=False,
    )
    model.eval()
    return model, tokenizer, image_processor, llava_libs, device


def load_questions(question_file: str) -> List[Dict[str, Any]]:
    with open(question_file, "r", encoding="utf-8") as handle:
        text = handle.read().strip()
    if not text:
        return []
    if text.lstrip().startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _resolve_record_image_path(image_field: str, image_folder: str, question_file: str) -> str:
    last_error: Optional[Exception] = None
    for candidate_data_path in (question_file, ""):
        try:
            return resolve_image_path(
                image_field,
                image_folder=image_folder,
                data_path=candidate_data_path or None,
            )
        except FileNotFoundError as exc:
            last_error = exc
            continue
    if last_error is not None:
        raise last_error
    raise FileNotFoundError(f"Unable to resolve image field: {image_field}")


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
    except ImportError:
        import uuid

        return uuid.uuid4().hex[:22]


def run_inference(args: argparse.Namespace) -> str:
    model, tokenizer, image_processor, llava_libs, device = load_model_components(args)
    questions = get_chunk(load_questions(args.question_file), args.num_chunks, args.chunk_idx)
    if args.max_samples is not None:
        questions = questions[: args.max_samples]

    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file) or ".", exist_ok=True)
    model_id = Path(args.model_path).resolve().name or "llava"
    image_dtype = getattr(model, "dtype", torch.float16)
    if not isinstance(image_dtype, torch.dtype):
        image_dtype = torch.float16

    with open(answers_file, "w", encoding="utf-8") as handle:
        for item in tqdm(questions, desc=Path(args.answers_file).name):
            qid = item["question_id"]
            prompt = item.get("text", "")
            image_path: Optional[str] = None
            if item.get("image"):
                image_path = _resolve_record_image_path(
                    item["image"],
                    image_folder=args.image_folder,
                    question_file=args.question_file,
                )
                with Image.open(image_path) as image_handle:
                    image_handle.verify()

            encoded = build_llava_inputs(
                tokenizer=tokenizer,
                image_processor=image_processor,
                model_config=model.config,
                libs=llava_libs,
                question_text=prompt,
                image_path=image_path,
                conv_mode=args.conv_mode,
                device=device,
                image_dtype=image_dtype,
            )
            gen_kwargs: Dict[str, Any] = {
                "inputs": encoded["input_ids"],
                "attention_mask": encoded.get("attention_mask"),
                "max_new_tokens": int(args.max_new_tokens),
                "do_sample": bool(args.temperature > 0.0),
                "num_beams": int(args.num_beams),
                "use_cache": True,
            }
            if "images" in encoded:
                gen_kwargs["images"] = encoded["images"]
            if "image_sizes" in encoded:
                gen_kwargs["image_sizes"] = encoded["image_sizes"]
            if args.temperature > 0.0:
                gen_kwargs["temperature"] = float(args.temperature)
                if args.top_p is not None:
                    gen_kwargs["top_p"] = float(args.top_p)

            with torch.inference_mode():
                output_ids = model.generate(**gen_kwargs)
            text = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
            answer_text = normalize_answer(text, args.task)
            metadata: Dict[str, Any] = {"task": args.task}
            if answer_text != text:
                metadata["raw_text"] = text
            handle.write(
                json.dumps(
                    {
                        "question_id": qid,
                        "prompt": prompt,
                        "text": answer_text,
                        "answer_id": _short_uuid(),
                        "model_id": model_id,
                        "metadata": metadata,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return answers_file

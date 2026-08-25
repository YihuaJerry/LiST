from __future__ import annotations

import importlib
import json
import os
import re
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Tuple

from ..model.tasks import get_task_info, is_caption_task


def _find_bundled_java() -> str | None:
    method_root = Path(__file__).resolve().parents[3]
    project_root = method_root.parent
    search_roots = [
        method_root / "java",
        method_root / "resources" / "java",
        project_root / "resources" / "java",
        project_root / "baselines" / "resources" / "java",
    ]
    seen: set[str] = set()
    for root in search_roots:
        root_str = str(root)
        if root_str in seen or not root.is_dir():
            continue
        seen.add(root_str)
        for candidate in (root / "bin" / "java", root / "bin" / "java.exe", root / "java", root / "java.exe"):
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
        for pattern in ("*/bin/java", "*/bin/java.exe", "**/bin/java", "**/bin/java.exe"):
            for candidate in root.glob(pattern):
                if candidate.is_file() and os.access(candidate, os.X_OK):
                    return str(candidate)
    return None


def _ensure_java_on_path() -> str | None:
    bundled_java = _find_bundled_java()
    if bundled_java:
        java_bin = str(Path(bundled_java).parent)
        current_path = os.environ.get("PATH", "")
        path_items = current_path.split(os.pathsep) if current_path else []
        if java_bin not in path_items:
            os.environ["PATH"] = java_bin if not current_path else java_bin + os.pathsep + current_path
        os.environ["JAVA_HOME"] = str(Path(java_bin).parent)
        return bundled_java
    return shutil.which("java")


def _index_annotations(annotations: Iterable[Dict[str, Any]]) -> Dict[Any, Dict[str, Any]]:
    indexed: Dict[Any, Dict[str, Any]] = {}
    for ann in annotations:
        indexed[ann["question_id"]] = ann
        indexed[str(ann["question_id"])] = ann
    return indexed


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def load_annotations(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else 0.0


def _normalize_match_text(raw: Any) -> str:
    text = str(raw or "").strip().lower()
    text = re.sub(r"^[\"'`*_]+|[\"'`*_.!,;:]+$", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _first_choice_token(text: Any) -> str:
    cleaned = str(text or "").strip()
    match = re.search(r"\b(?:answer|option|choice)\s*(?:is|:|=|-)?\s*([A-Za-z]|\d+)\b", cleaned, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    match = re.match(r"^\s*[\(\[]?\s*([A-Za-z]|\d+)(?:\s*[\)\]\.:\-]|\s*$)", cleaned)
    if match:
        return match.group(1).upper()
    return ""


def _choice_map(prompt: Any) -> Dict[str, str]:
    choices: Dict[str, str] = {}
    for line in str(prompt or "").splitlines():
        match = re.match(r"^\s*([A-Za-z]|\d+)\s*[\.\)]\s*(.+?)\s*$", line)
        if match:
            choices[match.group(1).upper()] = _normalize_match_text(match.group(2))
    return choices


def _option_answer_match(pred_text: Any, ann: Dict[str, Any]) -> bool:
    gt = str(ann.get("answer", "")).strip()
    pred_norm = _normalize_match_text(pred_text)
    gt_norm = _normalize_match_text(gt)
    if pred_norm == gt_norm:
        return True

    choices = _choice_map(ann.get("text", ""))
    token = _first_choice_token(pred_text)
    labels = {gt.upper()}
    if gt.isdigit():
        idx = int(gt)
        if 0 <= idx < 26:
            labels.add(chr(ord("A") + idx))
    if token and token in labels:
        return True

    option_text = choices.get(gt.upper())
    if option_text and (pred_norm == option_text or option_text in pred_norm):
        return True
    if gt.isdigit():
        label = chr(ord("A") + int(gt)) if int(gt) < 26 else ""
        option_text = choices.get(label)
        if option_text and (pred_norm == option_text or option_text in pred_norm):
            return True
    return False


def _numbers_equal(pred_text: Any, answer_text: Any) -> bool:
    pred_numbers = re.findall(r"-?\d+(?:\.\d+)?", str(pred_text or "").replace(",", ""))
    answer_numbers = re.findall(r"-?\d+(?:\.\d+)?", str(answer_text or "").replace(",", ""))
    if not pred_numbers or not answer_numbers:
        return False
    try:
        return abs(float(pred_numbers[0]) - float(answer_numbers[0])) <= 1.0e-6
    except Exception:
        return False


def _short_answer_match(pred_text: Any, answer_text: Any) -> bool:
    if _numbers_equal(pred_text, answer_text):
        return True
    return _normalize_match_text(pred_text) == _normalize_match_text(answer_text)


def _parse_scienceqa_letter(text: str) -> str:
    if text in {"A", "B", "C", "D", "E"}:
        return text
    if len(text) >= 3 and text[0] in {"A", "B", "C", "D", "E"} and text[1:3] == ". ":
        return text[0]
    match = re.search(r"The answer is ([A-Z])\.", text)
    if match:
        return match.group(1)
    return "FAILED"


def _parse_grounding_bbox(text: str):
    cleaned = text.replace("[", "").replace("]", "")
    try:
        return [float(x) for x in cleaned[1:-1].split(",")]
    except Exception:
        return None


def compute_fast_metric(task_name: str, predictions: List[Dict[str, Any]], annotations: Any) -> Tuple[float, str]:
    normalized = task_name.strip().lower()
    task_info = get_task_info(normalized)

    if task_info.metric_task_name in {"iconqa", "vqav2", "ocr_vqa"}:
        indexed = _index_annotations(annotations)
        right = 0
        total = 0
        for pred in predictions:
            ann = indexed.get(pred["question_id"]) or indexed.get(str(pred["question_id"]))
            if ann is None:
                continue
            total += 1
            answer = str(pred["text"])
            ground_truth = str(ann["answer"])
            if task_info.metric_task_name == "ocr_vqa" and "Unanswerable" in answer:
                continue
            if answer.upper() == ground_truth.upper():
                right += 1
        return _safe_div(right, total), "accuracy"

    if task_info.metric_task_name == "aokvqa":
        indexed = _index_annotations(annotations)
        right = 0
        total = 0
        for pred in predictions:
            ann = indexed.get(pred["question_id"]) or indexed.get(str(pred["question_id"]))
            if ann is None:
                continue
            total += 1
            if _option_answer_match(pred.get("text", ""), ann):
                right += 1
        return _safe_div(right, total), "accuracy"

    if task_info.metric_task_name in {"imagenet", "imagenet_r"}:
        indexed = _index_annotations(annotations)
        right = 0
        total = 0
        for pred in predictions:
            ann = indexed.get(pred["question_id"]) or indexed.get(str(pred["question_id"]))
            if ann is None:
                continue
            total += 1
            answer = str(pred["text"]).upper()
            ground_truth = str(ann["answer"]).upper()
            if ground_truth in answer or answer in ground_truth:
                right += 1
        return _safe_div(right, total), "accuracy"

    if task_info.metric_task_name == "scienceqa":
        indexed = _index_annotations(annotations)
        right = 0
        total = 0
        options = ["A", "B", "C", "D", "E"]
        for pred in predictions:
            ann = indexed.get(pred["question_id"]) or indexed.get(str(pred["question_id"]))
            if ann is None:
                continue
            total += 1
            pred_letter = _parse_scienceqa_letter(str(pred["text"]))
            raw_gt = str(ann.get("answer"))
            ground_truth = options[int(raw_gt)] if raw_gt.isdigit() and 0 <= int(raw_gt) < len(options) else raw_gt.upper()
            if pred_letter == ground_truth:
                right += 1
        return _safe_div(right, total), "accuracy"

    if task_info.metric_task_name == "tabmwp":
        indexed = _index_annotations(annotations)
        right = 0
        total = 0
        for pred in predictions:
            ann = indexed.get(pred["question_id"]) or indexed.get(str(pred["question_id"]))
            if ann is None:
                continue
            total += 1
            if _short_answer_match(pred.get("text", ""), ann.get("answer", "")):
                right += 1
        return _safe_div(right, total), "accuracy"

    if task_info.metric_task_name == "grounding":
        indexed = _index_annotations(annotations)
        right = 0
        total = 0
        for pred in predictions:
            ann = indexed.get(pred["question_id"]) or indexed.get(str(pred["question_id"]))
            if ann is None:
                continue
            total += 1
            pred_bbox = _parse_grounding_bbox(str(pred["text"]))
            if not pred_bbox or len(pred_bbox) != 4:
                continue
            gt_text = str(ann["answer_bbox"]).replace("[", "").replace("]", "")
            gt_bbox = [float(x) for x in gt_text.split(",")]
            size = ann.get("size", [1, 1])
            scale = max(size)
            pred_bbox = [value * scale for value in pred_bbox]
            gt_bbox = [value * scale for value in gt_bbox]
            inter = max(0, min(pred_bbox[2], gt_bbox[2]) - max(pred_bbox[0], gt_bbox[0])) * max(
                0, min(pred_bbox[3], gt_bbox[3]) - max(pred_bbox[1], gt_bbox[1])
            )
            union = (
                (pred_bbox[2] - pred_bbox[0]) * (pred_bbox[3] - pred_bbox[1])
                + (gt_bbox[2] - gt_bbox[0]) * (gt_bbox[3] - gt_bbox[1])
                - inter
            )
            iou = inter / union if union > 0 else 0.0
            if iou > 0.5:
                right += 1
        return _safe_div(right, total), "iou>0.5"

    return 0.0, task_info.metric_name


def _write_result_text(path: str, metric_name: str, metric_value: float, total: int) -> None:
    ensure_dir = os.path.dirname(os.path.abspath(path))
    if ensure_dir:
        os.makedirs(ensure_dir, exist_ok=True)
    pretty = metric_name.replace("_", " ").title()
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(f"Samples: {total}\n{pretty}: {metric_value * 100:.2f}%\n")


def _run_caption_metric(task_name: str, annotation_file: str, result_file: str, output_dir: str) -> Tuple[float, str]:
    _ensure_java_on_path()
    module_name = (
        "qwen3_vl_8b.eval.qwen_eval.scoring.eval_vizwiz_caption"
        if task_name == "vizwiz"
        else "qwen3_vl_8b.eval.qwen_eval.scoring.eval_flickr30k"
    )
    scorer = importlib.import_module(module_name)
    scorer.args = SimpleNamespace(output_dir=output_dir)
    pred_coco_path, total = scorer.create_coco_type(annotation_file, result_file, output_dir)
    merge_captions = getattr(scorer, "merge_captions", None)
    if callable(merge_captions):
        merge_captions(pred_coco_path, annotation_file, os.path.join(output_dir, "ans_gt.json"))
    scorer.eval_single(pred_coco_path, annotation_file, total)
    result_text_path = os.path.join(output_dir, "Result.text")
    with open(result_text_path, "r", encoding="utf-8") as handle:
        text = handle.read()
    match = re.search(r"Average:\s*([0-9.]+)", text)
    metric_value = float(match.group(1)) / 100.0 if match else 0.0
    return metric_value, "average"


def evaluate_predictions(
    task_name: str,
    annotation_file: str,
    result_file: str,
    output_dir: str,
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    predictions = load_jsonl(result_file)

    if is_caption_task(task_name):
        metric_value, metric_name = _run_caption_metric(task_name, annotation_file, result_file, output_dir)
        return {
            "metric_name": metric_name,
            "metric_value": metric_value,
            "num_predictions": len(predictions),
            "result_text_path": os.path.join(output_dir, "Result.text"),
        }

    annotations = load_annotations(annotation_file)
    metric_value, metric_name = compute_fast_metric(task_name, predictions, annotations)
    result_text_path = os.path.join(output_dir, "Result.text")
    _write_result_text(result_text_path, metric_name, metric_value, len(predictions))
    return {
        "metric_name": metric_name,
        "metric_value": metric_value,
        "num_predictions": len(predictions),
        "result_text_path": result_text_path,
    }

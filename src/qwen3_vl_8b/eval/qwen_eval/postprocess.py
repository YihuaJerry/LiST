"""Per-task answer normalizers for Qwen3-VL inference.

Goal
----
Make Qwen3-VL outputs look closer to LLaVA-style answers before they are
handed to the vendored ``qwen_eval.scoring.eval_*`` modules. The scoring
scripts are byte-identical to ``LoRA_LLAVA/llava/eval/eval_*.py`` and were
designed for short, terse LLaVA outputs:

* short-answer tasks (IconQA / VQAv2 / OCR-VQA) score with
  ``pred.upper() == gt.upper()`` -- any "The answer is X." prefix or a
  trailing period costs the sample.
* multiple-choice tasks (ScienceQA) parse one of {A, ..., E} from the
  prediction with a small set of regexes.
* captioning tasks (VizWiz / Flickr30k) feed the text directly to
  COCOEvalCap so verbose chat openings ("Sure! The image shows...") shift
  the n-gram statistics.
* ImageNet uses bidirectional substring match -- relatively lenient but
  benefits from stripping "This is a photo of ..." style prefixes.
* Grounding parses the bbox out of a ``[a, b, c, d]`` literal; the upstream
  parser is buggy (``replace('[','').replace(']','').split(',')[1:-1]``)
  so we emit a space-padded form that survives the slicing.

Public API
----------
``normalize_answer(text, task)`` returns the post-processed string.
``task`` is a short tag picked by ``scripts/eval_merge/<n>_eval_<task>.sh``
through the ``--task`` flag of ``qwen_eval.model_vqa``.

If ``task`` is unknown, ``"none"`` or empty, the input is returned
unchanged so this module never breaks an existing run.
"""

from __future__ import annotations

import re
from typing import Callable, Dict


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


_GENERIC_PREFIXES = (
    "the answer is",
    "answer is",
    "answer:",
    "the response is",
    "response:",
    "i think",
    "sure!",
    "sure,",
    "sure.",
    "of course,",
    "well,",
    "in this image,",
    "in the image,",
    "based on the image,",
    "looking at the image,",
    "from the image,",
    "the image shows",
    "the image depicts",
    "this image shows",
    "this image depicts",
    "this is a picture of",
    "this is a photo of",
    "this is an image of",
    "the picture shows",
    "the picture depicts",
    "yes,",
    "no,",
)

_QUOTE_CHARS = "*\"'`"
_TRIM_CHARS = " \t\n.?!,:;\u3002\uff1f\uff01"
_QWEN_SPECIAL_RE = re.compile(r"<\|[^|]*\|>")
_WHITESPACE_RE = re.compile(r"\s+")
_FIRST_SENTENCE_RE = re.compile(r"[\.\?!](?:\s|$)")


def _strip_special_tokens(text: str) -> str:
    return _QWEN_SPECIAL_RE.sub("", text)


def _strip_quotes_and_emph(text: str) -> str:
    text = text.strip()
    while text and text[0] in _QUOTE_CHARS:
        text = text[1:]
    while text and text[-1] in _QUOTE_CHARS:
        text = text[:-1]
    return text.strip()


def _strip_leading_phrases(
    text: str,
    phrases: tuple = _GENERIC_PREFIXES,
    max_iters: int = 4,
) -> str:
    for _ in range(max_iters):
        stripped = text.lstrip(_TRIM_CHARS)
        lower = stripped.lower()
        matched = False
        for phrase in phrases:
            if lower.startswith(phrase):
                stripped = stripped[len(phrase):]
                stripped = stripped.lstrip(_TRIM_CHARS)
                text = stripped
                matched = True
                break
        if not matched:
            text = stripped
            break
    return text


def _strip_trailing_punct(text: str) -> str:
    return text.rstrip(_TRIM_CHARS)


def _take_first_sentence(text: str) -> str:
    match = _FIRST_SENTENCE_RE.search(text)
    if match:
        return text[: match.start()]
    return text


def _collapse_ws(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


# ---------------------------------------------------------------------------
# Per-task normalizers
# ---------------------------------------------------------------------------


def _normalize_short_answer(text: str) -> str:
    """For exact-match scorers (IconQA / VQAv2 / OCR-VQA)."""
    text = _strip_special_tokens(text)
    text = _strip_quotes_and_emph(text)
    text = _strip_leading_phrases(text)
    text = _take_first_sentence(text)
    text = _strip_quotes_and_emph(text)
    text = _strip_trailing_punct(text)
    text = _collapse_ws(text)
    return text


def _normalize_caption(text: str) -> str:
    """For COCOEvalCap-style scorers (VizWiz / Flickr30k) and ImageNet."""
    text = _strip_special_tokens(text)
    text = _strip_quotes_and_emph(text)
    text = _strip_leading_phrases(text)
    text = _strip_quotes_and_emph(text)
    text = _strip_trailing_punct(text)
    text = _collapse_ws(text)
    return text


def _normalize_science_qa(text: str) -> str:
    """ScienceQA wants a bare option letter (``"A"`` ... ``"E"``).

    The MM-MergeBench training target for ScienceQA is the bare letter, the
    test ``answer`` field is the bare letter and the upstream scorer's first
    branch (``pred_text in args.options``) accepts that directly, so we emit
    exactly that. The other two branches (``"A. ..."`` and ``"The answer is
    X."``) are still acceptable but synthetic, and would be a longer string
    that doesn't appear in either the training data or the ground truth.
    """

    raw = text
    cleaned = _strip_special_tokens(text)
    cleaned = _strip_quotes_and_emph(cleaned)
    cleaned = cleaned.strip()

    if not cleaned:
        return raw

    # 1. exact single letter
    if len(cleaned) == 1 and cleaned.upper() in "ABCDE":
        return cleaned.upper()

    # 2. "A." / "A) ..." / "A: ..."
    m = re.match(r"^([A-Ea-e])[\.\)\:\s]", cleaned)
    if m:
        return m.group(1).upper()

    # 3. existing "The answer is X." form
    m = re.search(r"\bThe answer is ([A-Ea-e])\b", cleaned)
    if m:
        return m.group(1).upper()

    # 4. "Answer: X" / "Answer = X"
    m = re.search(r"\bAnswer\s*[:=\-]\s*([A-Ea-e])\b", cleaned)
    if m:
        return m.group(1).upper()

    # 5. first standalone capital letter A-E in the text
    m = re.search(r"\b([A-E])\b", cleaned)
    if m:
        return m.group(1)

    return raw


_BBOX_RE = re.compile(
    r"[\[\(]\s*"
    r"(-?\d+(?:\.\d+)?)\s*,\s*"
    r"(-?\d+(?:\.\d+)?)\s*,\s*"
    r"(-?\d+(?:\.\d+)?)\s*,\s*"
    r"(-?\d+(?:\.\d+)?)\s*"
    r"[\]\)]"
)


def _normalize_grounding(text: str) -> str:
    """Extract the first bbox quadruple and emit a parser-safe form.

    The upstream scorer does::

        pred = pred.replace('[', '').replace(']', '')
        floats = [float(x) for x in pred[1:-1].split(',')]

    so any prediction must keep one extra wrapper character on each side
    once the brackets are removed. Emitting ``"[ a, b, c, d ]"`` (with the
    inner spaces) survives that slicing exactly.
    """

    cleaned = _strip_special_tokens(text)
    match = _BBOX_RE.search(cleaned)
    if not match:
        return text
    a, b, c, d = match.groups()
    return f"[ {a}, {b}, {c}, {d} ]"


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


_TASK_NORMALIZERS: Dict[str, Callable[[str], str]] = {
    # short-answer (exact match, case-insensitive)
    "iconqa": _normalize_short_answer,
    "vqav2": _normalize_short_answer,
    "ocrvqa": _normalize_short_answer,
    "ocr_vqa": _normalize_short_answer,
    "tabmwp": _normalize_short_answer,
    # captioning + ImageNet (substring/COCOEvalCap, mostly cosmetic strip)
    "imagenet": _normalize_caption,
    "imagenet_r": _normalize_caption,
    "imagenet-r": _normalize_caption,
    "vizwiz_caption": _normalize_caption,
    "vizwiz": _normalize_caption,
    "flickr30k": _normalize_caption,
    "flickr": _normalize_caption,
    "screen2words": _normalize_caption,
    # multiple choice
    "science_qa": _normalize_science_qa,
    "scienceqa": _normalize_science_qa,
    "aokvqa": _normalize_science_qa,
    "aok_vqa": _normalize_science_qa,
    # grounding bbox
    "grounding": _normalize_grounding,
    "rec": _normalize_grounding,
    "rec_coco": _normalize_grounding,
    "rec-coco": _normalize_grounding,
}


def available_tasks() -> tuple:
    """Tags accepted by the ``--task`` flag (``"none"`` disables post-processing)."""

    return ("none",) + tuple(sorted(_TASK_NORMALIZERS.keys()))


def normalize_answer(text: str, task: str) -> str:
    if text is None:
        return text
    if not task or task == "none":
        return text
    fn = _TASK_NORMALIZERS.get(task.lower().strip())
    if fn is None:
        return text
    try:
        return fn(text)
    except Exception:
        # Never let a normalizer crash inference; fall back to the raw text.
        return text


# ---------------------------------------------------------------------------
# Tiny self-check (run with ``python -m qwen_eval.postprocess``)
# ---------------------------------------------------------------------------


_SELF_CHECK = [
    # (task, raw_text, expected)
    ("iconqa", "The answer is 4.", "4"),
    ("iconqa", "**4**", "4"),
    ("iconqa", "Answer: red", "red"),
    ("iconqa", "Sure! The answer is yes.", "yes"),
    ("vqav2", "yes.", "yes"),
    ("vqav2", "The answer is no.", "no"),
    ("ocrvqa", "Coca-Cola", "Coca-Cola"),
    ("ocrvqa", '"Coca-Cola"', "Coca-Cola"),
    ("imagenet", "This is a photo of a golden retriever.", "a golden retriever"),
    ("imagenet", "The image shows a tabby cat sitting on a couch.",
     "a tabby cat sitting on a couch"),
    ("vizwiz_caption", "The image shows a man riding a bike.",
     "a man riding a bike"),
    ("flickr30k", "Sure! Two children playing soccer in a field.",
     "Two children playing soccer in a field"),
    ("science_qa", "A", "A"),
    ("science_qa", "A. mammal", "A"),
    ("science_qa", "The answer is C.", "C"),
    ("science_qa", "Answer: B", "B"),
    ("science_qa", "I think the correct option is D because ...", "D"),
    ("science_qa", "**B**", "B"),
    ("grounding", "[0.123, 0.456, 0.789, 0.910]",
     "[ 0.123, 0.456, 0.789, 0.910 ]"),
    ("grounding", "<|box_start|>[0.1,0.2,0.3,0.4]<|box_end|>",
     "[ 0.1, 0.2, 0.3, 0.4 ]"),
    ("grounding", "The bounding box is (0.1, 0.2, 0.3, 0.4).",
     "[ 0.1, 0.2, 0.3, 0.4 ]"),
    ("none", "anything goes here.", "anything goes here."),
    ("unknown_task", "Sure! 42.", "Sure! 42."),
]


def _run_self_check() -> int:
    fails = 0
    for task, raw, expected in _SELF_CHECK:
        got = normalize_answer(raw, task)
        ok = got == expected
        marker = "OK" if ok else "FAIL"
        print(f"  [{marker}] task={task!r:20s} raw={raw!r:60s} "
              f"-> {got!r}" + ("" if ok else f"  expected {expected!r}"))
        if not ok:
            fails += 1
    print(f"\n{len(_SELF_CHECK) - fails}/{len(_SELF_CHECK)} self-checks passed")
    return fails


if __name__ == "__main__":
    import sys
    sys.exit(_run_self_check())

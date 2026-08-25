from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence

import numpy as np

from ..model.tasks import TASK_INFO, normalize_task_name


OFFICIAL_GLUE_METRIC_NAMES: Dict[str, List[str]] = {
    "cola": ["matthews_correlation"],
    "mnli": ["accuracy"],
    "mnli_m": ["accuracy"],
    "mnli_mm": ["accuracy"],
    "mrpc": ["accuracy", "f1", "combined_score"],
    "qnli": ["accuracy"],
    "qqp": ["accuracy", "f1", "combined_score"],
    "rte": ["accuracy"],
    "sst2": ["accuracy"],
    "stsb": ["pearson", "spearmanr", "combined_score"],
    "wnli": ["accuracy"],
}

OFFICIAL_GLUE_PRIMARY_METRIC: Dict[str, str] = {
    "cola": "matthews_correlation",
    "mnli": "accuracy",
    "mnli_m": "accuracy",
    "mnli_mm": "accuracy",
    "mrpc": "combined_score",
    "qnli": "accuracy",
    "qqp": "combined_score",
    "rte": "accuracy",
    "sst2": "accuracy",
    "stsb": "combined_score",
    "wnli": "accuracy",
}

LEGACY_METRIC_KEY_ALIASES = {
    "mcc": "matthews_correlation",
    "spearman": "spearmanr",
    "accuracy_f1_avg": "combined_score",
}


def normalize_metric_name(metric_name: str) -> str:
    normalized = str(metric_name).strip().lower()
    return LEGACY_METRIC_KEY_ALIASES.get(normalized, normalized)


def _dedupe(items: Iterable[str]) -> List[str]:
    seen = set()
    deduped: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        deduped.append(item)
    return deduped


def resolve_glue_metric_config(task_name: str, task_config: Dict[str, Any]) -> Dict[str, Any]:
    normalized_task = normalize_task_name(task_name)
    task_info = TASK_INFO.get(normalized_task)
    raw_metric_cfg = dict(task_config.get("metrics", {}) or {})

    configured_names = [normalize_metric_name(name) for name in raw_metric_cfg.get("names", [])]
    default_names = list(OFFICIAL_GLUE_METRIC_NAMES.get(normalized_task, [task_info.metric_name if task_info else "accuracy"]))
    metric_names = _dedupe(configured_names or default_names)

    configured_primary = raw_metric_cfg.get("primary")
    primary_metric = normalize_metric_name(configured_primary) if configured_primary else OFFICIAL_GLUE_PRIMARY_METRIC.get(
        normalized_task,
        metric_names[0] if metric_names else "accuracy",
    )
    if primary_metric not in metric_names:
        metric_names.append(primary_metric)

    num_labels = int(task_info.num_labels) if task_info else 2
    return {
        "names": metric_names,
        "primary": primary_metric,
        "greater_is_better": bool(raw_metric_cfg.get("greater_is_better", True)),
        "problem_type": "regression" if normalized_task == "stsb" else "classification",
        "f1_average": raw_metric_cfg.get("f1_average", "binary" if num_labels == 2 else "macro"),
        "positive_label": int(raw_metric_cfg.get("positive_label", 1)),
    }


def _safe_float(value: Any) -> float:
    if isinstance(value, tuple):
        value = value[0]
    if hasattr(value, "statistic"):
        value = value.statistic
    value = float(value)
    if np.isnan(value):
        return 0.0
    return value


def _rankdata(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return values

    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        average_rank = 0.5 * (start + end - 1) + 1.0
        ranks[order[start:end]] = average_rank
        start = end
    return ranks


def _pearsonr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if x.size != y.size or x.size < 2:
        return 0.0
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denominator = np.sqrt(np.sum(x_centered ** 2) * np.sum(y_centered ** 2))
    if denominator <= 0.0:
        return 0.0
    return _safe_float(np.sum(x_centered * y_centered) / denominator)


def _spearmanr(x: np.ndarray, y: np.ndarray) -> float:
    return _pearsonr(_rankdata(x), _rankdata(y))


def _accuracy_score(labels: np.ndarray, predictions: np.ndarray) -> float:
    labels = np.asarray(labels).reshape(-1)
    predictions = np.asarray(predictions).reshape(-1)
    if labels.size == 0 or labels.size != predictions.size:
        return 0.0
    return float(np.mean(labels == predictions))


def _matthews_corrcoef(labels: np.ndarray, predictions: np.ndarray) -> float:
    labels = np.asarray(labels).reshape(-1)
    predictions = np.asarray(predictions).reshape(-1)
    if labels.size == 0 or labels.size != predictions.size:
        return 0.0

    classes = sorted(set(labels.tolist()) | set(predictions.tolist()))
    if not classes:
        return 0.0

    class_to_index = {class_id: idx for idx, class_id in enumerate(classes)}
    confusion = np.zeros((len(classes), len(classes)), dtype=np.float64)
    for gold, pred in zip(labels, predictions):
        confusion[class_to_index[gold], class_to_index[pred]] += 1.0

    total = confusion.sum()
    if total <= 0.0:
        return 0.0

    correct = np.trace(confusion)
    true_marginals = confusion.sum(axis=1)
    pred_marginals = confusion.sum(axis=0)
    cov_ytyp = correct * total - np.dot(true_marginals, pred_marginals)
    cov_ypyp = total * total - np.dot(pred_marginals, pred_marginals)
    cov_ytyt = total * total - np.dot(true_marginals, true_marginals)
    denominator = np.sqrt(max(cov_ytyt, 0.0) * max(cov_ypyp, 0.0))
    if denominator <= 0.0:
        return 0.0
    return float(cov_ytyp / denominator)


def _binary_f1_score(labels: np.ndarray, predictions: np.ndarray, positive_label: int) -> float:
    labels = np.asarray(labels).reshape(-1)
    predictions = np.asarray(predictions).reshape(-1)
    positive_mask = labels == positive_label
    predicted_positive_mask = predictions == positive_label

    true_positive = float(np.sum(positive_mask & predicted_positive_mask))
    false_positive = float(np.sum(~positive_mask & predicted_positive_mask))
    false_negative = float(np.sum(positive_mask & ~predicted_positive_mask))

    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) > 0 else 0.0
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) > 0 else 0.0
    if precision + recall <= 0.0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


def _macro_f1_score(labels: np.ndarray, predictions: np.ndarray) -> float:
    classes = sorted(set(np.asarray(labels).reshape(-1).tolist()) | set(np.asarray(predictions).reshape(-1).tolist()))
    if not classes:
        return 0.0
    per_class_scores = [_binary_f1_score(labels, predictions, positive_label=int(class_id)) for class_id in classes]
    return float(np.mean(per_class_scores))


def compute_glue_metrics(
    task_name: str,
    labels: Sequence[Any],
    predictions: Sequence[Any],
    metric_cfg: Dict[str, Any],
) -> Dict[str, float]:
    normalized_task = normalize_task_name(task_name)
    names = [normalize_metric_name(name) for name in metric_cfg.get("names", [])]
    problem_type = str(metric_cfg.get("problem_type", "classification")).strip().lower()

    if not labels or not predictions:
        return {}

    label_array = np.asarray(labels)
    prediction_array = np.asarray(predictions)
    if label_array.shape[0] != prediction_array.shape[0]:
        raise ValueError(
            f"Prediction/label count mismatch for {normalized_task}: {prediction_array.shape[0]} vs {label_array.shape[0]}"
        )

    results: Dict[str, float] = {}
    if problem_type == "regression":
        gold = label_array.astype(np.float64).reshape(-1)
        preds = prediction_array.astype(np.float64).reshape(-1)
        if "pearson" in names:
            results["pearson"] = _pearsonr(gold, preds)
        if "spearmanr" in names:
            results["spearmanr"] = _spearmanr(gold, preds)
    else:
        gold = label_array.astype(np.int64).reshape(-1)
        preds = prediction_array.astype(np.int64).reshape(-1)
        if "matthews_correlation" in names:
            results["matthews_correlation"] = _matthews_corrcoef(gold, preds)
        if "accuracy" in names:
            results["accuracy"] = _accuracy_score(gold, preds)
        if "f1" in names:
            if str(metric_cfg.get("f1_average", "binary")).strip().lower() == "macro":
                results["f1"] = _macro_f1_score(gold, preds)
            else:
                results["f1"] = _binary_f1_score(gold, preds, positive_label=int(metric_cfg.get("positive_label", 1)))

    if "combined_score" in names and len(results) > 1:
        base_values = [value for key, value in results.items() if key != "combined_score"]
        if base_values:
            results["combined_score"] = float(np.mean(base_values).item())
    return results

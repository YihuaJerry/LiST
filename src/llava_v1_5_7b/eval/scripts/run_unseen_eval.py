#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import os
import sys


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
SRC_ROOT = os.path.dirname(PROJECT_ROOT)
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)
os.chdir(PROJECT_ROOT)

from llava_v1_5_7b.eval.runtime import run_tta_eval
from llava_v1_5_7b.model.pipeline import (
    build_offline_artifacts,
    load_offline_artifacts,
    resolve_offline_artifacts_path,
)
from llava_v1_5_7b.model.tasks import LLAVA_UNSEEN_TASKS
from llava_v1_5_7b.tools.io import load_config_file

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None


DEFAULT_OUTPUT_ROOT = os.path.join("results", "unseen")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate LiST LLaVA-v1.5-7B on Unseen_data using seen-task artifacts."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=os.path.join(PROJECT_ROOT, "config", "config.yaml"),
        help="Path to YAML/JSON config file.",
    )
    parser.add_argument(
        "--artifacts",
        type=str,
        default="",
        help="Optional override for offline artifacts path. The artifacts must come from the seen task bank.",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="",
        choices=tuple(LLAVA_UNSEEN_TASKS),
        help="Run a single unseen task.",
    )
    parser.add_argument(
        "--all-tasks",
        action="store_true",
        help="Run all unseen tasks.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=DEFAULT_OUTPUT_ROOT,
        help="Runtime output root for unseen evaluation.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=-1,
        help="Optional override for online.max_samples_per_task. Negative keeps the config value.",
    )
    return parser.parse_args()


def resolve_artifacts_path(config: dict, override_path: str) -> str:
    if override_path:
        return os.path.abspath(override_path)
    return resolve_offline_artifacts_path(config)


def progress_iter(iterable, **kwargs):
    if tqdm is None:
        return iterable
    return tqdm(iterable, **kwargs)


def prepare_runtime_config(config: dict, *, output_root: str, max_samples: int) -> dict:
    prepared = copy.deepcopy(config)
    paths_cfg = dict(prepared.get("paths", {}) or {})
    paths_cfg["runtime_output_dir"] = output_root
    prepared["paths"] = paths_cfg
    if max_samples >= 0:
        online_cfg = dict(prepared.get("online", {}) or {})
        online_cfg["max_samples_per_task"] = max_samples
        prepared["online"] = online_cfg
    return prepared


def main() -> None:
    args = parse_args()
    config = load_config_file(os.path.abspath(args.config))
    config = prepare_runtime_config(config, output_root=args.output_root, max_samples=args.max_samples)

    tasks = [args.task] if args.task else []
    if args.all_tasks or not tasks:
        tasks = list(LLAVA_UNSEEN_TASKS)

    artifacts_path = resolve_artifacts_path(config, args.artifacts)
    if os.path.isfile(artifacts_path):
        artifacts = load_offline_artifacts(artifacts_path)
        print(f"Loaded seen offline artifacts: {artifacts_path}")
    else:
        print(f"Seen offline artifacts not found, building now: {artifacts_path}")
        artifacts = build_offline_artifacts(config, output_path=artifacts_path)
        print(f"Built seen offline artifacts: {artifacts_path}")

    print("Unseen evaluation reuses the seen adapter bank stored in offline_artifacts.pt.")

    if len(tasks) == 1:
        summary = run_tta_eval(
            config=config,
            artifacts=artifacts,
            artifacts_path=artifacts_path,
            task_name=tasks[0],
        )
        print("Unseen TTA evaluation finished.")
        if summary.get("offline_config_warning"):
            print("offline_config_warning:", summary["offline_config_warning"])
            print("offline_config_mismatch_keys:", summary.get("offline_config_mismatch_keys", []))
        for key, value in summary.items():
            print(f"{key}: {value}")
        return

    print(f"Running unseen TTA evaluation for {len(tasks)} tasks.")
    task_iterator = progress_iter(tasks, desc="Unseen Tasks", unit="task")
    for task_name in task_iterator:
        summary = run_tta_eval(
            config=config,
            artifacts=artifacts,
            artifacts_path=artifacts_path,
            task_name=task_name,
        )
        if summary.get("offline_config_warning"):
            print(f"[{task_name}] offline_config_warning: {summary['offline_config_warning']}")
            print(f"[{task_name}] offline_config_mismatch_keys: {summary.get('offline_config_mismatch_keys', [])}")
        if tqdm is not None and hasattr(task_iterator, "set_postfix"):
            task_iterator.set_postfix(task=task_name, samples=summary.get("num_samples", 0))
        print(f"[{task_name}] finished.")
        for key, value in summary.items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()

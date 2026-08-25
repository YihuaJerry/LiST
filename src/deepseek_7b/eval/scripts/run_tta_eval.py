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

from deepseek_7b.eval.runtime import run_tta_eval
from deepseek_7b.model.pipeline import (
    build_offline_artifacts,
    load_offline_artifacts,
    resolve_offline_artifacts_path,
)
from deepseek_7b.tools.io import load_config_file

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - tqdm is optional at runtime
    tqdm = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run sample-wise LiST evaluation on DeepSeek-7B.")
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
        help="Optional override for offline artifacts path.",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="",
        help="Optional override for runtime.task_name.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="",
        choices=["train", "validation", "test"],
        help="Optional override for online.eval_split. Use validation/dev when you need labeled GLUE metrics.",
    )
    parser.add_argument(
        "--all-tasks",
        action="store_true",
        help="Run TTA evaluation for every task listed in adapter_bank.tasks.",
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


def main() -> None:
    args = parse_args()
    config = load_config_file(os.path.abspath(args.config))
    if args.split:
        config = copy.deepcopy(config)
        online_cfg = dict(config.get("online", {}) or {})
        online_cfg["eval_split"] = args.split
        config["online"] = online_cfg

        paths_cfg = dict(config.get("paths", {}) or {})
        base_output_dir = paths_cfg.get("runtime_output_dir", "results")
        paths_cfg["runtime_output_dir"] = os.path.join(base_output_dir, args.split)
        config["paths"] = paths_cfg
        if args.split == "test":
            print("Warning: test split is often unlabeled in GLUE-style evaluation; use validation/dev to obtain comparable metrics.")

    tasks = [args.task] if args.task else []
    if args.all_tasks:
        tasks = list(config.get("adapter_bank", {}).get("tasks") or [])
    if not tasks:
        tasks = [config.get("runtime", {}).get("task_name", "")]

    artifacts_path = resolve_artifacts_path(config, args.artifacts)
    if os.path.isfile(artifacts_path):
        artifacts = load_offline_artifacts(artifacts_path)
        print(f"Loaded offline artifacts: {artifacts_path}")
    else:
        print(f"Offline artifacts not found, building now: {artifacts_path}")
        artifacts = build_offline_artifacts(config, output_path=artifacts_path)
        print(f"Built offline artifacts: {artifacts_path}")

    if len(tasks) == 1:
        summary = run_tta_eval(
            config=config,
            artifacts=artifacts,
            artifacts_path=artifacts_path,
            task_name=tasks[0] or None,
        )
        print("TTA evaluation finished.")
        if summary.get("offline_config_warning"):
            print("offline_config_warning:", summary["offline_config_warning"])
            print("offline_config_mismatch_keys:", summary.get("offline_config_mismatch_keys", []))
        for key, value in summary.items():
            print(f"{key}: {value}")
        return

    print(f"Running TTA evaluation for {len(tasks)} tasks.")
    task_iterator = progress_iter(tasks, desc="Tasks", unit="task")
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

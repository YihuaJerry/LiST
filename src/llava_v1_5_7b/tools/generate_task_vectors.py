#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import os
import sys


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
SRC_ROOT = os.path.dirname(PROJECT_ROOT)
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)
os.chdir(PROJECT_ROOT)

from llava_v1_5_7b.model.prior_generate import generate_task_vectors
from llava_v1_5_7b.tools.io import load_config_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate LLaVA task vectors with the final decoder last-step hidden-state route."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=os.path.join(PROJECT_ROOT, "config", "config.yaml"),
        help="Path to YAML/JSON config file.",
    )
    parser.add_argument(
        "--task",
        type=str,
        action="append",
        default=[],
        help="Generate a specific task vector. Can be passed multiple times.",
    )
    parser.add_argument(
        "--all-tasks",
        action="store_true",
        help="Generate task vectors for every task listed in adapter_bank.tasks.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="",
        choices=["train", "validation", "test"],
        help="Optional override for task_vector_generation.split.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Optional override for task_vector_generation.max_samples.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate task vectors even if output files already exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config_file(os.path.abspath(args.config))
    config = copy.deepcopy(config)

    generation_cfg = dict(config.get("task_vector_generation", {}) or {})
    if args.split:
        generation_cfg["split"] = args.split
    if args.max_samples > 0:
        generation_cfg["max_samples"] = args.max_samples
    if args.overwrite:
        generation_cfg["overwrite"] = True
    config["task_vector_generation"] = generation_cfg

    tasks = list(args.task)
    if args.all_tasks or not tasks:
        tasks = list(config.get("adapter_bank", {}).get("tasks") or [])

    results = generate_task_vectors(config=config, task_names=tasks, overwrite=args.overwrite or None)
    print(f"Generated {len(results)} task vector(s).")
    for item in results:
        print(f"[{item.task_name}] samples={item.num_samples} hidden_dim={item.hidden_dim}")
        print(f"output_path: {item.output_path}")
        print(f"metadata_path: {item.metadata_path}")


if __name__ == "__main__":
    main()

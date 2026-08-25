#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
SRC_ROOT = os.path.dirname(PROJECT_ROOT)
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)
os.chdir(PROJECT_ROOT)

from llava_v1_5_7b.model.pipeline import build_offline_artifacts
from llava_v1_5_7b.tools.io import load_config_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build offline artifacts for LiST on LLaVA-v1.5-7B.")
    parser.add_argument(
        "--config",
        type=str,
        default=os.path.join(PROJECT_ROOT, "config", "config.yaml"),
        help="Path to YAML/JSON config file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional override for offline_artifacts.pt output path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config_file(os.path.abspath(args.config))
    artifacts = build_offline_artifacts(config, output_path=os.path.abspath(args.output) if args.output else None)
    print("Built offline artifacts successfully.")
    print("Tasks:", ", ".join(artifacts.adapter_bank.task_order))
    print("Build device:", artifacts.manifold.anchor_matrix.device)
    print("Anchor dim:", artifacts.manifold.interface_dim)
    print("Anchor effective rank:", artifacts.manifold.effective_rank)
    print("Local set size:", artifacts.local_simplex.local_set_size)
    print("Task vector projected dim:", artifacts.task_vector_projection.projected_dim)


if __name__ == "__main__":
    main()

"""Generic Qwen3-VL inference entrypoint.

Usage::

    python -m qwen_eval.model_vqa \\
        --model-base models/Qwen3-VL-8B-Instruct \\
        --model-path checkpoints/qwen3_vl_8b/output_iconqa \\
        --question-file /.../IconQA/val.json \\
        --image-folder /.../Seen_data/IconQA \\
        --answers-file /tmp/iconqa_pred.jsonl

The output JSONL is consumed verbatim by the vendored
``qwen_eval.scoring.eval_*`` modules to compute task metrics.
"""

from __future__ import annotations

import argparse
import sys

from .inference import add_common_args, run_inference


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    args = parser.parse_args(argv)
    run_inference(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Generic LLaVA inference entrypoint."""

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

#!/usr/bin/env python3
"""Run the matched 500-task Value Learning ablations, offline oracle, or comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

from agent_verify.analysis.darc_fulltree_value import VARIANTS
from agent_verify.analysis.darc_fulltree_value_experiment import run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/darc_qwen38_fulltree_value_500.yaml"))
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("check", "smoke", "train", "oracle", "report"):
        modes.add_argument(f"--{mode}", dest="mode", action="store_const", const=mode)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (args.mode == "train") != (args.variant is not None):
        parser.error("--variant is required with --train and only valid in training mode")
    if args.resume and args.mode != "train":
        parser.error("--resume only applies to --train")
    path = run(args.config, mode=args.mode, variant=args.variant, device=args.device, resume=args.resume)
    print(f"Completed: {path.resolve()}")


if __name__ == "__main__":
    main()

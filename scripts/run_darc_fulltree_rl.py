#!/usr/bin/env python3
"""Run or compare PPO, GRPO, and A2C on the matched DARC Full-Tree cohort."""

import argparse
from pathlib import Path

from agent_verify.analysis.darc_fulltree_rl_experiment import run_matrix
from agent_verify.analysis.darc_fulltree_rl_report import ALGORITHMS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/darc_qwen38_fulltree_rl_500.yaml"))
    parser.add_argument("--encoder", choices=("qwen3", "unixcoder"))
    parser.add_argument("--algorithm", choices=ALGORITHMS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("all", "train", "check", "smoke", "report"):
        modes.add_argument(f"--{mode}", dest="mode", action="store_const", const=mode)
    args = parser.parse_args()
    if args.mode == "train" and (not args.encoder or not args.algorithm):
        parser.error("--train requires --encoder and --algorithm")
    if args.mode != "train" and (args.encoder or args.algorithm):
        parser.error("--encoder and --algorithm require --train")
    if args.resume and args.mode not in ("all", "train"):
        parser.error("--resume applies only to --all or --train")
    path = run_matrix(
        args.config,
        mode=args.mode,
        resume=args.resume,
        encoder=args.encoder,
        algorithm=args.algorithm,
        device=args.device,
    )
    print(f"Completed: {path.resolve()}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run the paper-adapted verification baselines benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from agent_verify.analysis.darc_paper_baselines_experiment import run


def _integers(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def _fractions(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/darc_qwen38_paper_baselines.yaml"),
    )
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--crossval", action="store_true")
    parser.add_argument(
        "--method",
        choices=("all", "sevra_lr", "latentgate", "evoroute_ts", "voi"),
        default="all",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seeds", type=_integers)
    parser.add_argument("--budgets", type=_fractions)
    args = parser.parse_args()
    mode = "dry-run" if args.dry_run else "smoke" if args.smoke else "crossval"
    output = run(
        args.config,
        mode=mode,
        method=args.method,
        resume=args.resume,
        seed_override=args.seeds,
        budget_override=args.budgets,
    )
    print(f"Completed: {output.resolve()}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""CLI for the disjoint Qwen3.8 Full40 eight-trajectory pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent_verify.analysis.qwen38_full_pilot import (
    check_apis,
    check_evaluators,
    dry_run,
    load_config,
    run,
)


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser()
    command.add_argument("--config", default="configs/darc_qwen38_full40_gpu0.yaml")
    mode = command.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--check-apis", action="store_true")
    mode.add_argument("--check-evaluators", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    command.add_argument("--resume", action="store_true")
    return command


def main() -> None:
    args = parser().parse_args()
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / args.config)
    if args.dry_run:
        output = dry_run(config, root)
    elif args.check_apis:
        output = check_apis(config)
    elif args.check_evaluators:
        output = check_evaluators(config, root)
    else:
        output = run(
            config,
            root,
            mode="smoke" if args.smoke else "full",
            resume=args.resume,
        )
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
set -Eeuo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$script_dir/run_qwen38_direct_solve_503_gpu2_overnight.sh" --agent-workflow "$@"

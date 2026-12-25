#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export FULL40_CONFIG="configs/darc_qwen38_full45_gpu0.yaml"
export FULL40_OUTPUT_ROOT="results/darc_qwen38_full45_gpu0"
exec bash scripts/run_darc_qwen38_full40_gpu0.sh "$@"

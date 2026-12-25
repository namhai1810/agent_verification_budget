#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export FULL40_GPU2_CONFIG="configs/darc_qwen38_full45_gpu2.yaml"
export FULL40_GPU2_OUTPUT_ROOT="results/darc_qwen38_full45_gpu2"
exec bash scripts/run_darc_qwen38_full40_gpu2.sh "$@"

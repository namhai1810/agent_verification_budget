#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-2}"
export PYTHONPATH="src${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLBACKEND=Agg
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

DARC_PYTHON="${DARC_PYTHON:-/home/llm/hainn/miniconda3/envs/agent_verify/bin/python}"
LOG_DIR=results/darc_qwen38_fulltree_rl_500/logs
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/$(date -u +'%Y%m%d_%H%M%S')_$$.log"
echo "Full-Tree RL log: $LOG"
"$DARC_PYTHON" -u scripts/run_darc_fulltree_rl.py "$@" 2>&1 | tee "$LOG"

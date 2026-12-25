#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

CONFIG="configs/darc_qwen38_paper_baselines.yaml"
MODE=""
METHOD="all"
RESUME=0
SEEDS=""
BUDGETS=""

usage() {
  cat <<'EOF'
Usage: bash scripts/run_darc_paper_baselines.sh MODE [OPTIONS]

Modes (choose one):
  --dry-run       Validate the 297-task data/fold/accounting contract only.
  --smoke         Run a small end-to-end model/feature smoke test.
  --crossval      Run 5-fold task-disjoint cross-validation.

Options:
  --method all|sevra_lr|latentgate|evoroute_ts|voi
  --seeds 20261031,20261101,20261117
  --budgets 0,0.25,0.5,0.75,1.0
  --resume
  --config PATH
EOF
}

while (($#)); do
  case "$1" in
    --dry-run|--smoke|--crossval)
      [[ -z "$MODE" ]] || { echo "Choose exactly one mode" >&2; exit 2; }
      MODE="$1"; shift ;;
    --method) METHOD="${2:?missing method}"; shift 2 ;;
    --seeds) SEEDS="${2:?missing seeds}"; shift 2 ;;
    --budgets) BUDGETS="${2:?missing budgets}"; shift 2 ;;
    --config) CONFIG="${2:?missing config}"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

[[ -n "$MODE" ]] || { usage; exit 2; }

PYTHON_BIN="${PYTHON_BIN:-/home/llm/hainn/miniconda3/envs/agent_verify/bin/python}"
OUTPUT_ROOT="$("$PYTHON_BIN" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["output"]["root"])' "$CONFIG")"
mkdir -p "$OUTPUT_ROOT/logs"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="$OUTPUT_ROOT/logs/${MODE#--}_${METHOD}_${STAMP}.log"

COMMAND=("$PYTHON_BIN" -u scripts/run_darc_paper_baselines.py "$MODE" --config "$CONFIG" --method "$METHOD")
(( RESUME == 0 )) || COMMAND+=(--resume)
[[ -z "$SEEDS" ]] || COMMAND+=(--seeds "$SEEDS")
[[ -z "$BUDGETS" ]] || COMMAND+=(--budgets "$BUDGETS")

echo "[$(date -u +%FT%TZ)] START paper-adapted baselines" | tee "$LOG"
echo "Command: ${COMMAND[*]}" | tee -a "$LOG"
"${COMMAND[@]}" 2>&1 | tee -a "$LOG"
status=${PIPESTATUS[0]}
if (( status != 0 )); then
  echo "FAILED (status=$status). Resume with the same arguments plus --resume." | tee -a "$LOG"
  exit "$status"
fi
echo "[$(date -u +%FT%TZ)] DONE" | tee -a "$LOG"
if [[ "$MODE" == "--dry-run" ]]; then
  echo "Integrity: $OUTPUT_ROOT/integrity.json"
elif [[ "$MODE" == "--smoke" ]]; then
  echo "Smoke report: $OUTPUT_ROOT/smoke_report.json"
else
  echo "Report: $OUTPUT_ROOT/report/darc_qwen38_paper_baselines.md"
  echo "Summary: $OUTPUT_ROOT/tables/budget_summary.csv"
fi
echo "Log: $LOG"


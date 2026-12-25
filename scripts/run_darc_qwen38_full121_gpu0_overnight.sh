#!/usr/bin/env bash
set -Eeuo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

if (( $# > 1 )) || [[ -n "${1:-}" && "$1" != "--dry-run" ]]; then
  echo "Usage: bash $0 [--dry-run]" >&2
  exit 2
fi

readonly config="configs/darc_qwen38_full121_gpu0.yaml"
readonly output="results/darc_qwen38_full121_gpu0"
readonly gpu_id="${GPU_ID:-0}" student_port=8015 teacher_port=8016
if [[ ! "$gpu_id" =~ ^[0-9]+$ ]]; then
  echo "GPU_ID must be a physical GPU index, got: $gpu_id" >&2
  exit 2
fi
readonly python_bin="/home/llm/hainn/miniconda3/envs/agent_verify/bin/python"
readonly server_env="/home/llm/hainn/miniconda3/envs/agent_verify_vllm"
readonly teacher_host="scripts/host_darc_qwen38_thinking_budget.sh"
readonly student_host="scripts/start_vllm_gpu2.sh"

mkdir -p "$output/logs"
exec 9>"$output/overnight.lock"
flock -n 9 || { echo "A Full121 run already holds the lock." >&2; exit 1; }

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
log_file="$output/logs/overnight_${stamp}_$$.log"
exec > >(tee -a "$log_file" 9>&-) 2>&1
echo "Log: $log_file"

run_experiment=("$python_bin" -u scripts/run_darc_qwen38_full40.py --config "$config")
"${run_experiment[@]}" --dry-run
"${run_experiment[@]}" --check-evaluators
if [[ "${1:-}" == "--dry-run" ]]; then
  exit 0
fi

if "$python_bin" - "$output/run_manifest.json" <<'PY'
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
if not path.exists():
    sys.exit(1)
manifest = json.loads(path.read_text())
sys.exit(not (manifest["status"] == "complete" and manifest["completed"] == 121))
PY
then
  echo "Full121 already complete. Report: $output/report/darc_qwen38_full121_report.md"
  exit 0
fi

snapshot_file="results/vllm_qwen38/model_snapshot_path.txt"
if [[ ! -s "$snapshot_file" ]] || [[ ! -f "$(<"$snapshot_file")/config.json" ]]; then
  echo "Local Qwen3.8 FP8 snapshot unavailable. Inspect $snapshot_file." >&2
  exit 1
fi

port_is_open() {
  (echo >/dev/tcp/127.0.0.1/"$1") >/dev/null 2>&1
}

if port_is_open "$student_port" || port_is_open "$teacher_port"; then
  echo "A process already owns port $student_port or $teacher_port." >&2
  exit 1
fi

# Require room for the planned 90% combined allocation plus startup headroom.
echo "Waiting for physical GPU $gpu_id: used <5000 MiB and free >=45056 MiB (44 GiB)."
consecutive_ready=0
while (( consecutive_ready < 2 )); do
  usage="$(nvidia-smi -i "$gpu_id" --query-gpu=memory.used,memory.free --format=csv,noheader,nounits)"
  IFS=, read -r used_mib free_mib <<< "${usage// /}"
  if [[ ! "$used_mib" =~ ^[0-9]+$ || ! "$free_mib" =~ ^[0-9]+$ ]]; then
    echo "Invalid GPU $gpu_id memory reading: $usage" >&2
    exit 1
  fi
  echo "[$(date -Is)] GPU $gpu_id: used ${used_mib} MiB, free ${free_mib} MiB"
  if (( used_mib < 5000 && free_mib >= 45056 )); then
    consecutive_ready=$((consecutive_ready + 1))
    if (( consecutive_ready < 2 )); then
      sleep 5
    fi
  else
    consecutive_ready=0
    sleep 60
  fi
done

gpu_uuid="$(nvidia-smi -i "$gpu_id" --query-gpu=uuid --format=csv,noheader)"
if [[ ! "$gpu_uuid" =~ ^GPU-[a-fA-F0-9-]+$ ]]; then
  echo "Unable to resolve the CUDA UUID for physical GPU $gpu_id." >&2
  exit 1
fi

# Fresh state isolates PIDs and logs from every other run.
state="$(mktemp -d "$project_root/$output/logs/vllm_${stamp}_XXXXXX")"
export VLLM_API_KEY="${VLLM_API_KEY:-local-vllm}"
teacher_env=(
  "GPU_ID=$gpu_uuid" "CHILD_PORT=$student_port" "TEACHER_PORT=$teacher_port"
  "SERVER_ENV=$server_env" "VLLM_BIN=$server_env/bin/vllm"
  "TEACHER_MEMORY_FRACTION=0.72" "COMBINED_MEMORY_FRACTION=0.72" "MAX_MODEL_LEN=12288"
  "QWEN38_SERVED_MODEL=Qwen/Qwen3.8-27B" "THINKING_TOKEN_BUDGET=3500"
  "QWEN38_BASE_SNAPSHOT_FILE=$project_root/$snapshot_file"
  "QWEN38_THINKING_BUDGET_STATE_DIR=$state"
)
student_env=(
  "GPU_ID=$gpu_uuid" "CHILD_PORT=$student_port" "TEACHER_PORT=$teacher_port"
  "VLLM_BIN=$server_env/bin/vllm" "STATE_DIR=$state"
  "CHILD_MODEL=Qwen/Qwen2.5-Coder-7B-Instruct-AWQ"
  "CHILD_MEMORY_FRACTION=0.18" "COMBINED_MEMORY_FRACTION=0.18"
  "MAX_MODEL_LEN=8192" "MAX_NUM_SEQS=1" "STARTUP_TIMEOUT_SECONDS=1200"
)
cleanup() {
  local status=$?
  if [[ -f "$state/child.pid" ]]; then
    env "${student_env[@]}" bash "$student_host" stop-child ||
      echo "Could not stop the tracked Student. Inspect $state." >&2
  fi
  if [[ -f "$state/teacher.pid" ]]; then
    env "${teacher_env[@]}" bash "$teacher_host" stop ||
      echo "Could not stop the tracked Teacher. Inspect $state." >&2
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "Starting Teacher and Student on GPU $gpu_id. Server logs: $state"
env "${teacher_env[@]}" bash "$teacher_host" start 9>&-
# The generic launcher switches to COMBINED_MEMORY_FRACTION when the peer's
# port is open. Keep that override at the Student's own 0.18 allocation.
env "${student_env[@]}" bash "$student_host" start-child 9>&-
"${run_experiment[@]}" --check-apis
env "${teacher_env[@]}" bash "$teacher_host" verify-budget

echo "Starting Full121 with resume enabled."
"${run_experiment[@]}" --full --resume
echo "Report: $output/report/darc_qwen38_full121_report.md"

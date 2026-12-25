#!/usr/bin/env bash
set -Eeuo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

if [[ "${1:-}" == "--agent-workflow" ]]; then
  shift
  readonly config="configs/darc_qwen38_agents_500_gpu2.yaml"
  task_count=500
  output="results/darc_qwen38_agents_500_gpu2"
  task_args=()
  if [[ "${1:-}" == "--task-count" ]]; then
    if [[ ! "${2:-}" =~ ^[1-9][0-9]{0,2}$ ]] || (( $2 > 500 )); then
      echo "--task-count must be an integer from 1 to 500." >&2
      exit 2
    fi
    task_count="$2"
    task_args=(--task-count "$task_count")
    if (( task_count < 500 )); then
      output+="_${task_count}tasks"
    fi
    shift 2
  fi
  planned_tasks=$task_count
  after_suffix=""
  while [[ "${1:-}" == "--after-task-count" ]]; do
    if (( ${#task_args[@]} == 0 )) || [[ ! "${2:-}" =~ ^[1-9][0-9]{0,2}$ ]] || (( planned_tasks + $2 > 500 )); then
      echo "Use --task-count N before --after-task-count K, with no more than 500 tasks across all batches." >&2
      exit 2
    fi
    planned_tasks=$((planned_tasks + $2))
    task_args+=(--after-task-count "$2")
    after_suffix+="_$2"
    shift 2
  done
  if [[ -n "$after_suffix" ]]; then
    output+="_after${after_suffix#_}"
  fi
  readonly output task_count
  readonly runner="scripts/run_qwen38_agents.py" max_context=16384
  readonly report_name="qwen38_agents_${task_count}.md" experiment="Qwen3.8 Planner-Coder-Reviewer"
  resume_args=()
else
  readonly config="configs/darc_qwen38_direct_solve_503_gpu2.yaml"
  readonly output="results/darc_qwen38_direct_solve_503_gpu2"
  readonly runner="scripts/run_qwen38_direct_solve.py" task_count=503 max_context=12288
  readonly report_name="qwen38_direct_solve_503_report.md" experiment="Qwen3.8 DirectSolve503"
  resume_args=(--resume)
  task_args=()
fi

if (( $# > 1 )) || [[ -n "${1:-}" && "$1" != "--dry-run" ]]; then
  echo "Usage: bash $0 [--agent-workflow [--task-count N [--after-task-count K]]] [--dry-run]" >&2
  exit 2
fi

readonly gpu_id=2 teacher_port=8017 unused_child_port=8018
readonly python_bin="/home/llm/hainn/miniconda3/envs/agent_verify/bin/python"
readonly server_env="/home/llm/hainn/miniconda3/envs/agent_verify_vllm"
readonly teacher_host="scripts/host_darc_qwen38_thinking_budget.sh"

mkdir -p "$output/logs"
exec 9>"$output/overnight.lock"
flock -n 9 || { echo "A $experiment run already holds the lock." >&2; exit 1; }

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
log_file="$output/logs/overnight_${stamp}_$$.log"
exec > >(tee -a "$log_file" 9>&-) 2>&1
echo "Log: $log_file"

run_experiment=("$python_bin" -u "$runner" --config "$config" "${task_args[@]}")
"${run_experiment[@]}" --dry-run
if [[ "${1:-}" == "--dry-run" ]]; then
  exit 0
fi

if "$python_bin" - "$output/run_manifest.json" "$task_count" <<'PY'
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
if not path.exists():
    sys.exit(1)
manifest = json.loads(path.read_text())
sys.exit(not (manifest["status"] == "complete" and manifest["completed_results"] == int(sys.argv[2])))
PY
then
  echo "$experiment already complete. Report: $output/report/$report_name"
  exit 0
fi

if [[ "${AGENT_VERIFY_ALLOW_SPEND:-}" != YES ]]; then
  echo "Set AGENT_VERIFY_ALLOW_SPEND=YES to enable model calls." >&2
  exit 2
fi

snapshot_file="results/vllm_qwen38/model_snapshot_path.txt"
if [[ ! -s "$snapshot_file" ]] || [[ ! -f "$(<"$snapshot_file")/config.json" ]]; then
  echo "Local Qwen3.8 FP8 snapshot unavailable. Inspect $snapshot_file." >&2
  exit 1
fi

port_is_open() {
  (echo >/dev/tcp/127.0.0.1/"$1") >/dev/null 2>&1
}

if port_is_open "$teacher_port"; then
  echo "A process already owns port $teacher_port." >&2
  exit 1
fi

# Wait until physical GPU 2 has <10 GB used (and >=37 GiB free for 0.72 Teacher VRAM).
echo "Waiting for physical GPU 2: used <10240 MiB (<10 GiB) and free >=37888 MiB (37 GiB)."
consecutive_ready=0
while (( consecutive_ready < 2 )); do
  usage="$(nvidia-smi -i "$gpu_id" --query-gpu=memory.used,memory.free --format=csv,noheader,nounits)"
  IFS=, read -r used_mib free_mib <<< "${usage// /}"
  if [[ ! "$used_mib" =~ ^[0-9]+$ || ! "$free_mib" =~ ^[0-9]+$ ]]; then
    echo "Invalid GPU 2 memory reading: $usage" >&2
    exit 1
  fi
  echo "[$(date -Is)] GPU 2: used ${used_mib} MiB, free ${free_mib} MiB"
  if (( used_mib < 10240 && free_mib >= 37888 )); then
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
  echo "Unable to resolve the CUDA UUID for physical GPU 2." >&2
  exit 1
fi

state="$(mktemp -d "$project_root/$output/logs/vllm_${stamp}_XXXXXX")"
export VLLM_API_KEY="${VLLM_API_KEY:-local-vllm}"
teacher_env=(
  "GPU_ID=$gpu_uuid" "CHILD_PORT=$unused_child_port" "TEACHER_PORT=$teacher_port"
  "SERVER_ENV=$server_env" "VLLM_BIN=$server_env/bin/vllm"
  "TEACHER_MEMORY_FRACTION=0.72" "MAX_MODEL_LEN=$max_context"
  "QWEN38_SERVED_MODEL=Qwen/Qwen3.8-27B" "THINKING_TOKEN_BUDGET=3500"
  "QWEN38_BASE_SNAPSHOT_FILE=$project_root/$snapshot_file"
  "QWEN38_THINKING_BUDGET_STATE_DIR=$state"
)
cleanup() {
  local status=$?
  if [[ -f "$state/teacher.pid" ]]; then
    env "${teacher_env[@]}" bash "$teacher_host" stop ||
      echo "Could not stop the tracked Teacher. Inspect $state." >&2
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "Starting Qwen3.8-27B on GPU 2 (port $teacher_port). Server logs: $state"
env "${teacher_env[@]}" bash "$teacher_host" start 9>&-
if [[ "$runner" == "scripts/run_qwen38_direct_solve.py" ]]; then
  "${run_experiment[@]}" --check-teacher
fi
env "${teacher_env[@]}" bash "$teacher_host" verify-budget

echo "Starting $experiment with resume enabled."
"${run_experiment[@]}" --full "${resume_args[@]}"
echo "Report: $output/report/$report_name"

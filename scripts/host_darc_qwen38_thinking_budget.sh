#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_DIR}"

SERVER_ENV="${SERVER_ENV:-/home/llm/hainn/miniconda3/envs/agent_verify_vllm}"
VLLM_BIN="${VLLM_BIN:-${SERVER_ENV}/bin/vllm}"
LOAD_MODEL="${QWEN38_LOAD_MODEL:-Qwen/Qwen3.8-27B-FP8}"
SERVED_MODEL="${QWEN38_SERVED_MODEL:-Qwen/Qwen3.8-27B}"
GPU_ID="${GPU_ID:-0}"
TEACHER_PORT="${TEACHER_PORT:-8012}"
THINKING_TOKEN_BUDGET="${THINKING_TOKEN_BUDGET:-3500}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-12288}"
TEACHER_CHECK_CONFIG="${TEACHER_CHECK_CONFIG:-configs/darc_qwen38_problem_only_thinking_budget_30.yaml}"
STATE_DIR="${QWEN38_THINKING_BUDGET_STATE_DIR:-${PROJECT_DIR}/results/vllm_qwen38_thinking_budget}"
BASE_SNAPSHOT_FILE="${QWEN38_BASE_SNAPSHOT_FILE:-${PROJECT_DIR}/results/vllm_qwen38/model_snapshot_path.txt}"
MODEL_SOURCE="${LOAD_MODEL}"
if [[ -s "${BASE_SNAPSHOT_FILE}" ]]; then
  MODEL_SOURCE="$(<"${BASE_SNAPSHOT_FILE}")"
fi

common_env=(
  "STATE_DIR=${STATE_DIR}"
  "GPU_ID=${GPU_ID}"
  "TEACHER_PORT=${TEACHER_PORT}"
  "TEACHER_MODEL=${MODEL_SOURCE}"
  "TEACHER_SERVED_MODEL_NAME=${SERVED_MODEL}"
  "TEACHER_LANGUAGE_MODEL_ONLY=1"
  'TEACHER_DEFAULT_CHAT_TEMPLATE_KWARGS={"enable_thinking":true}'
  "TEACHER_REASONING_PARSER=qwen3"
  "TEACHER_MEMORY_FRACTION=${TEACHER_MEMORY_FRACTION:-0.90}"
  "MAX_MODEL_LEN=${MAX_MODEL_LEN}"
  "MAX_NUM_SEQS=1"
  "STARTUP_TIMEOUT_SECONDS=${STARTUP_TIMEOUT_SECONDS:-1200}"
  "VLLM_BIN=${VLLM_BIN}"
)

static_support_check() {
  "${SERVER_ENV}/bin/python" - <<'PY'
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.reasoning import ReasoningParserManager
from vllm.sampling_params import SamplingParams

assert "thinking_token_budget" in ChatCompletionRequest.model_fields
assert ReasoningParserManager.get_reasoning_parser("qwen3") is not None
params = SamplingParams(max_tokens=7000, thinking_token_budget=3500)
assert params.thinking_token_budget == 3500
print("native thinking_token_budget support: yes")
print("qwen3 reasoning parser: yes")
PY
}

case "${1:-status}" in
  preflight)
    echo "Checkpoint: ${MODEL_SOURCE}"
    echo "Served name: ${SERVED_MODEL}"
    echo "GPU: ${GPU_ID}; port: ${TEACHER_PORT}"
    echo "max_model_len=${MAX_MODEL_LEN}; max_output_tokens=7000; thinking_budget=${THINKING_TOKEN_BUDGET}"
    "${VLLM_BIN}" --version
    static_support_check
    if (( MAX_MODEL_LEN < 9000 )); then
      echo "ERROR: MAX_MODEL_LEN=${MAX_MODEL_LEN} leaves insufficient prompt/final margin." >&2
      exit 1
    fi
    if (echo >/dev/tcp/127.0.0.1/"${TEACHER_PORT}") >/dev/null 2>&1; then
      echo "ERROR: port ${TEACHER_PORT} is occupied; stop the tracked server first." >&2
      exit 1
    fi
    nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv,noheader
    ;;
  start)
    static_support_check
    env "${common_env[@]}" bash scripts/start_vllm_gpu2.sh start-teacher
    ;;
  status)
    env "${common_env[@]}" bash scripts/start_vllm_gpu2.sh status
    export VLLM_API_KEY="${VLLM_API_KEY:-local-vllm}"
    /home/llm/hainn/miniconda3/envs/agent_verify/bin/python \
      scripts/run_darc_execution_repair_pilot.py \
      --config "${TEACHER_CHECK_CONFIG}" \
      --check-teacher
    ;;
  verify-budget)
    export VLLM_API_KEY="${VLLM_API_KEY:-local-vllm}"
    /home/llm/hainn/miniconda3/envs/agent_verify/bin/python \
      scripts/check_vllm_thinking_budget.py \
      --base-url "http://127.0.0.1:${TEACHER_PORT}/v1" \
      --model "${SERVED_MODEL}" \
      --probe-budget 64
    ;;
  stop)
    env "${common_env[@]}" bash scripts/start_vllm_gpu2.sh stop-teacher
    ;;
  logs)
    mkdir -p "${STATE_DIR}"
    touch "${STATE_DIR}/teacher.log"
    tail -n 100 -F "${STATE_DIR}/teacher.log"
    ;;
  *)
    echo "Usage: bash scripts/host_darc_qwen38_thinking_budget.sh {preflight|start|status|verify-budget|stop|logs}" >&2
    exit 2
    ;;
esac

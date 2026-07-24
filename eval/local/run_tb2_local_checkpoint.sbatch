#!/usr/bin/env bash
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:8
#SBATCH --cpus-per-task=128
#SBATCH --time=48:00:00
#SBATCH --exclusive
#SBATCH --job-name=tb2-local-sft
#SBATCH --output=/work/derek/code/OpenThoughts-Agent/eval_runs/slurm_logs/%x-%j.out
#SBATCH --open-mode=append

set -euo pipefail

CHECKPOINT_PATH="${CHECKPOINT_PATH:-}"
if [[ -z "${CHECKPOINT_PATH}" ]]; then
  echo "required: CHECKPOINT_PATH=/path/to/local/checkpoint" >&2
  exit 2
fi
if [[ ! -d "${CHECKPOINT_PATH}" ]]; then
  echo "checkpoint path does not exist: ${CHECKPOINT_PATH}" >&2
  exit 2
fi

OPEN_THOUGHTS_ROOT="${OPEN_THOUGHTS_ROOT:-/work/derek/code/OpenThoughts-Agent}"
PYTHON_BIN="${PYTHON_BIN:-${OPEN_THOUGHTS_ROOT}/.venv/bin/python}"
HARBOR_BIN="${HARBOR_BIN:-${OPEN_THOUGHTS_ROOT}/.venv/bin/harbor}"
HARBOR_SOURCE_ROOT="${HARBOR_SOURCE_ROOT:-}"
SERVING_BACKEND="${SERVING_BACKEND:-vllm}"

RUN_TAG="${RUN_TAG:-$(basename "${CHECKPOINT_PATH}")-tb2-local-${SLURM_JOB_ID:-manual}}"
RESULT_ROOT="${RESULT_ROOT:-${OPEN_THOUGHTS_ROOT}/eval_runs/tb2_local_checkpoint/${RUN_TAG}}"
JOBS_DIR="${JOBS_DIR:-${RESULT_ROOT}/harbor_jobs}"
JOB_NAME="${JOB_NAME:-${RUN_TAG}}"
SERVER_LOG="${SERVER_LOG:-${RESULT_ROOT}/${SERVING_BACKEND}_server.log}"
EVAL_LOG="${EVAL_LOG:-${RESULT_ROOT}/harbor_eval.log}"
SUMMARY_JSON="${SUMMARY_JSON:-${RESULT_ROOT}/summary.json}"
SUMMARY_MD="${SUMMARY_MD:-${RESULT_ROOT}/summary.md}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8101}"
API_BASE="${API_BASE:-http://${HOST}:${PORT}/v1}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-otagent-sft-local}"
BASE_MODEL="${BASE_MODEL:-}"
BASE_SERVED_NAME="${BASE_SERVED_NAME:-base-local}"

MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
MAX_OUTPUT_TOKENS="${MAX_OUTPUT_TOKENS:-156000}"
N_CONCURRENT="${N_CONCURRENT:-8}"
NUM_SEEDS="${NUM_SEEDS:-1}"
MAX_TURNS="${MAX_TURNS:-100}"
ENABLE_SUMMARIZE="${ENABLE_SUMMARIZE:-true}"
PROACTIVE_SUMMARIZATION_THRESHOLD="${PROACTIVE_SUMMARIZATION_THRESHOLD:-96000}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.8}"
PRESENCE_PENALTY="${PRESENCE_PENALTY:-1.5}"
TIMEOUT_MULTIPLIER="${TIMEOUT_MULTIPLIER:-2.0}"
AGENT_SETUP_TIMEOUT_MULTIPLIER="${AGENT_SETUP_TIMEOUT_MULTIPLIER:-6.0}"
AGENT_TIMEOUT_MULTIPLIER="${AGENT_TIMEOUT_MULTIPLIER:-2.0}"
VERIFIER_TIMEOUT_MULTIPLIER="${VERIFIER_TIMEOUT_MULTIPLIER:-2.0}"
CHAT_TEMPLATE_ENABLE_THINKING="${CHAT_TEMPLATE_ENABLE_THINKING:-true}"
CHAT_TEMPLATE_PRESERVE_THINKING="${CHAT_TEMPLATE_PRESERVE_THINKING:-true}"
FORWARD_REASONING_HISTORY="${FORWARD_REASONING_HISTORY:-false}"
ASSERT_FORWARDED_REASONING_HISTORY="${ASSERT_FORWARDED_REASONING_HISTORY:-false}"
REASONING_HISTORY_ASSERT_SCRIPT="${REASONING_HISTORY_ASSERT_SCRIPT:-${OPEN_THOUGHTS_ROOT}/eval/local/assert_reasoning_history_forwarding.py}"
REASONING_HISTORY_CONTRACT="${REASONING_HISTORY_CONTRACT:-qwen36-preserved}"
REASONING_MODEL_CONTRACT_PROFILE="${REASONING_MODEL_CONTRACT_PROFILE:-}"
REASONING_MODEL_CONTRACT_ASSERT_SCRIPT="${REASONING_MODEL_CONTRACT_ASSERT_SCRIPT:-}"
REASONING_CONTRACT_PROBE_ONLY="${REASONING_CONTRACT_PROBE_ONLY:-false}"
LLM_CALL_KWARGS_JSON="${LLM_CALL_KWARGS_JSON:-}"
if [[ -z "${LLM_CALL_KWARGS_JSON}" ]]; then
  if [[ "${CHAT_TEMPLATE_ENABLE_THINKING}" == "true" && "${CHAT_TEMPLATE_PRESERVE_THINKING}" == "true" ]]; then
    LLM_CALL_KWARGS_JSON="{\"max_tokens\":${MAX_OUTPUT_TOKENS},\"extra_body\":{\"top_k\":20,\"chat_template_kwargs\":{\"enable_thinking\":true,\"preserve_thinking\":true}}}"
  elif [[ "${CHAT_TEMPLATE_ENABLE_THINKING}" == "true" ]]; then
    LLM_CALL_KWARGS_JSON="{\"max_tokens\":${MAX_OUTPUT_TOKENS},\"extra_body\":{\"top_k\":20,\"chat_template_kwargs\":{\"enable_thinking\":true}}}"
  else
    LLM_CALL_KWARGS_JSON="{\"max_tokens\":${MAX_OUTPUT_TOKENS},\"extra_body\":{\"top_k\":20,\"chat_template_kwargs\":{\"enable_thinking\":false}}}"
  fi
fi
ALL_TASKS="${ALL_TASKS:-true}"
INCLUDE_TASKS="${INCLUDE_TASKS:-}"
TASK_FILE="${TASK_FILE:-}"
DATASET="${DATASET-terminal-bench@2.0}"
TASK_PATH="${TASK_PATH:-}"
EXPECTED_TASK_COUNT="${EXPECTED_TASK_COUNT:-}"
MODEL_INFO="${MODEL_INFO:-}"

if ! [[ "${MAX_MODEL_LEN}" =~ ^[1-9][0-9]*$ && "${MAX_OUTPUT_TOKENS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "MAX_MODEL_LEN and MAX_OUTPUT_TOKENS must be positive integers" >&2
  exit 2
fi
if (( MAX_OUTPUT_TOKENS >= MAX_MODEL_LEN )); then
  echo "MAX_OUTPUT_TOKENS must be smaller than MAX_MODEL_LEN" >&2
  exit 2
fi
MAX_INPUT_TOKENS=$((MAX_MODEL_LEN - MAX_OUTPUT_TOKENS))
if [[ -z "${MODEL_INFO}" ]]; then
  MODEL_INFO="{\"max_input_tokens\":${MAX_INPUT_TOKENS},\"max_output_tokens\":${MAX_OUTPUT_TOKENS},\"input_cost_per_token\":0.0,\"output_cost_per_token\":0.0}"
fi
if [[ "${ENABLE_SUMMARIZE}" == "true" ]]; then
  if ! [[ "${PROACTIVE_SUMMARIZATION_THRESHOLD}" =~ ^[0-9]+$ ]]; then
    echo "PROACTIVE_SUMMARIZATION_THRESHOLD must be a non-negative integer" >&2
    exit 2
  fi
  if (( PROACTIVE_SUMMARIZATION_THRESHOLD >= MAX_INPUT_TOKENS )); then
    echo "PROACTIVE_SUMMARIZATION_THRESHOLD (${PROACTIVE_SUMMARIZATION_THRESHOLD}) must be smaller than available input tokens (${MAX_INPUT_TOKENS}); otherwise Terminus summarizes before the first action prompt" >&2
    exit 2
  fi
fi

GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.92}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_LORA_RANK="${MAX_LORA_RANK:-}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-}"
DATA_PARALLEL_SIZE="${DATA_PARALLEL_SIZE:-1}"
SWAP_SPACE="${SWAP_SPACE:-}"
LIMIT_MM_PER_PROMPT="${LIMIT_MM_PER_PROMPT:-}"
VLLM_BIN="${VLLM_BIN:-/shared_work/derek/miniconda3/envs/agent_harness_evolve/bin/vllm}"
SGLANG_IMAGE="${SGLANG_IMAGE:-lmsysorg/sglang:v0.5.14-cu130-runtime}"
SGLANG_DOCKER_BIN="${SGLANG_DOCKER_BIN:-docker}"
SGLANG_CONTAINER="${SGLANG_CONTAINER:-tb2-sglang-${SLURM_JOB_ID:-manual}}"
SGLANG_MODEL_MOUNT_SOURCE="${SGLANG_MODEL_MOUNT_SOURCE:-${CHECKPOINT_PATH}}"
SGLANG_MODEL_MOUNT="${SGLANG_MODEL_MOUNT:-/models/checkpoint}"
SGLANG_MODEL_PATH="${SGLANG_MODEL_PATH:-${SGLANG_MODEL_MOUNT}}"
SGLANG_MEM_FRACTION_STATIC="${SGLANG_MEM_FRACTION_STATIC:-0.94}"
SGLANG_MAX_RUNNING_REQUESTS="${SGLANG_MAX_RUNNING_REQUESTS:-${MAX_NUM_SEQS}}"
SGLANG_SCHEDULE_POLICY="${SGLANG_SCHEDULE_POLICY:-lpm}"
REASONING_PARSER="${REASONING_PARSER:-qwen3}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-}"
ENABLE_AUTO_TOOL_CHOICE="${ENABLE_AUTO_TOOL_CHOICE:-false}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-false}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-true}"
DISTRIBUTED_EXECUTOR_BACKEND="${DISTRIBUTED_EXECUTOR_BACKEND:-mp}"
DISABLE_CUSTOM_ALL_REDUCE="${DISABLE_CUSTOM_ALL_REDUCE:-true}"
ENFORCE_EAGER="${ENFORCE_EAGER:-true}"
RUN_DOCKER_PREFLIGHT="${RUN_DOCKER_PREFLIGHT:-false}"
HARBOR_DELETE_ENVIRONMENT="${HARBOR_DELETE_ENVIRONMENT:-false}"
HARBOR_EXTRA_DOCKER_COMPOSE="${HARBOR_EXTRA_DOCKER_COMPOSE:-}"

if [[ "${SERVING_BACKEND}" != "vllm" && "${SERVING_BACKEND}" != "sglang" ]]; then
  echo "SERVING_BACKEND must be vllm or sglang" >&2
  exit 2
fi
if [[ "${HARBOR_DELETE_ENVIRONMENT}" != "true" && "${HARBOR_DELETE_ENVIRONMENT}" != "false" ]]; then
  echo "HARBOR_DELETE_ENVIRONMENT must be true or false" >&2
  exit 2
fi
if [[ -n "${HARBOR_EXTRA_DOCKER_COMPOSE}" ]]; then
  if [[ "${HARBOR_EXTRA_DOCKER_COMPOSE}" != /* ]]; then
    echo "HARBOR_EXTRA_DOCKER_COMPOSE must be an absolute path" >&2
    exit 2
  fi
  if [[ ! -r "${HARBOR_EXTRA_DOCKER_COMPOSE}" ]]; then
    echo "HARBOR_EXTRA_DOCKER_COMPOSE is not readable: ${HARBOR_EXTRA_DOCKER_COMPOSE}" >&2
    exit 2
  fi
fi
if [[ "${FORWARD_REASONING_HISTORY}" != "true" && "${FORWARD_REASONING_HISTORY}" != "false" ]]; then
  echo "FORWARD_REASONING_HISTORY must be true or false" >&2
  exit 2
fi
if [[ "${ASSERT_FORWARDED_REASONING_HISTORY}" != "true" && "${ASSERT_FORWARDED_REASONING_HISTORY}" != "false" ]]; then
  echo "ASSERT_FORWARDED_REASONING_HISTORY must be true or false" >&2
  exit 2
fi
if [[ "${ASSERT_FORWARDED_REASONING_HISTORY}" == "true" && "${FORWARD_REASONING_HISTORY}" != "true" ]]; then
  echo "ASSERT_FORWARDED_REASONING_HISTORY=true requires FORWARD_REASONING_HISTORY=true" >&2
  exit 2
fi
if [[ "${REASONING_HISTORY_CONTRACT}" != "qwen36-preserved" && "${REASONING_HISTORY_CONTRACT}" != "glm47-preserved" ]]; then
  echo "REASONING_HISTORY_CONTRACT must be qwen36-preserved or glm47-preserved" >&2
  exit 2
fi
if [[ -n "${REASONING_MODEL_CONTRACT_PROFILE}" && "${REASONING_MODEL_CONTRACT_PROFILE}" != "qwen36-preserved" && "${REASONING_MODEL_CONTRACT_PROFILE}" != "glm47-preserved" ]]; then
  echo "REASONING_MODEL_CONTRACT_PROFILE must be empty, qwen36-preserved, or glm47-preserved" >&2
  exit 2
fi
if [[ "${REASONING_CONTRACT_PROBE_ONLY}" != "true" && "${REASONING_CONTRACT_PROBE_ONLY}" != "false" ]]; then
  echo "REASONING_CONTRACT_PROBE_ONLY must be true or false" >&2
  exit 2
fi
if [[ "${REASONING_CONTRACT_PROBE_ONLY}" == "true" ]]; then
  if [[ "${ASSERT_FORWARDED_REASONING_HISTORY}" != "true" ]]; then
    echo "REASONING_CONTRACT_PROBE_ONLY=true requires ASSERT_FORWARDED_REASONING_HISTORY=true" >&2
    exit 2
  fi
  if [[ -z "${REASONING_MODEL_CONTRACT_PROFILE}" ]]; then
    echo "REASONING_CONTRACT_PROBE_ONLY=true requires REASONING_MODEL_CONTRACT_PROFILE" >&2
    exit 2
  fi
fi
if [[ -n "${EXPECTED_TASK_COUNT}" ]] && ! [[ "${EXPECTED_TASK_COUNT}" =~ ^[1-9][0-9]*$ ]]; then
  echo "EXPECTED_TASK_COUNT must be empty or a positive integer" >&2
  exit 2
fi

mkdir -p "${RESULT_ROOT}" "${JOBS_DIR}" "${OPEN_THOUGHTS_ROOT}/eval_runs/slurm_logs"

if [[ -n "${DC_AGENT_SECRET_ENV:-}" && -f "${DC_AGENT_SECRET_ENV}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${DC_AGENT_SECRET_ENV}"
  set +a
fi

if [[ ! -d "${OPEN_THOUGHTS_ROOT}" ]]; then
  echo "OpenThoughts-Agent root does not exist: ${OPEN_THOUGHTS_ROOT}" >&2
  exit 2
fi
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python binary is not executable: ${PYTHON_BIN}" >&2
  exit 2
fi
if [[ ! -x "${HARBOR_BIN}" ]]; then
  echo "Harbor binary is not executable: ${HARBOR_BIN}" >&2
  exit 2
fi
if [[ -n "${HARBOR_SOURCE_ROOT}" ]]; then
  if [[ ! -f "${HARBOR_SOURCE_ROOT}/src/harbor/__init__.py" ]]; then
    echo "Harbor source checkout is invalid: ${HARBOR_SOURCE_ROOT}" >&2
    exit 2
  fi
  export PYTHONPATH="${HARBOR_SOURCE_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
fi
if [[ "${SERVING_BACKEND}" == "vllm" ]]; then
  if [[ ! -x "${VLLM_BIN}" ]]; then
    echo "vLLM binary is not executable: ${VLLM_BIN}" >&2
    exit 2
  fi
elif ! command -v "${SGLANG_DOCKER_BIN}" >/dev/null 2>&1; then
  echo "SGLang Docker binary is not executable: ${SGLANG_DOCKER_BIN}" >&2
  exit 2
fi

export PATH="$(dirname "${HARBOR_BIN}"):${OPEN_THOUGHTS_ROOT}/.venv/bin:${HOME}/.local/bin:${PATH}"
if [[ "${SERVING_BACKEND}" == "vllm" ]]; then
  export PATH="$(dirname "${VLLM_BIN}"):${PATH}"
fi
export OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
export RAY_DEDUP_LOGS="${RAY_DEDUP_LOGS:-0}"
export VLLM_ALLOW_LONG_MAX_MODEL_LEN="${VLLM_ALLOW_LONG_MAX_MODEL_LEN:-1}"
export CHECKPOINT_PATH RESULT_ROOT JOBS_DIR JOB_NAME SERVED_MODEL_NAME BASE_MODEL API_BASE
export MAX_MODEL_LEN MAX_OUTPUT_TOKENS N_CONCURRENT NUM_SEEDS MAX_TURNS
export PROACTIVE_SUMMARIZATION_THRESHOLD TEMPERATURE TOP_P PRESENCE_PENALTY
export TIMEOUT_MULTIPLIER AGENT_SETUP_TIMEOUT_MULTIPLIER AGENT_TIMEOUT_MULTIPLIER VERIFIER_TIMEOUT_MULTIPLIER
export LLM_CALL_KWARGS_JSON VLLM_BIN CHAT_TEMPLATE_ENABLE_THINKING CHAT_TEMPLATE_PRESERVE_THINKING
export FORWARD_REASONING_HISTORY ASSERT_FORWARDED_REASONING_HISTORY REASONING_HISTORY_ASSERT_SCRIPT
export REASONING_HISTORY_CONTRACT REASONING_PARSER TOOL_CALL_PARSER
export REASONING_MODEL_CONTRACT_PROFILE REASONING_MODEL_CONTRACT_ASSERT_SCRIPT
export REASONING_CONTRACT_PROBE_ONLY
export MAX_LORA_RANK
export ALL_TASKS INCLUDE_TASKS TASK_FILE DATASET TASK_PATH EXPECTED_TASK_COUNT MODEL_INFO HARBOR_BIN HARBOR_SOURCE_ROOT PYTHON_BIN
export HARBOR_DELETE_ENVIRONMENT HARBOR_EXTRA_DOCKER_COMPOSE
export SERVING_BACKEND SGLANG_IMAGE SGLANG_DOCKER_BIN SGLANG_CONTAINER
export SGLANG_MODEL_MOUNT_SOURCE SGLANG_MODEL_MOUNT SGLANG_MODEL_PATH
export SGLANG_MEM_FRACTION_STATIC SGLANG_MAX_RUNNING_REQUESTS SGLANG_SCHEDULE_POLICY

derive_gpu_ids() {
  if [[ -n "${GPU_IDS:-}" ]]; then
    printf '%s\n' "${GPU_IDS}"
    return
  fi
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    printf '%s\n' "${CUDA_VISIBLE_DEVICES}"
    return
  fi
  local count
  count="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
  if [[ "${count}" -le 0 ]]; then
    echo "no GPUs visible to nvidia-smi" >&2
    exit 2
  fi
  local ids=()
  local i
  for ((i = 0; i < count; i++)); do
    ids+=("${i}")
  done
  local IFS=,
  printf '%s\n' "${ids[*]}"
}

GPU_IDS="$(derive_gpu_ids)"
IFS=',' read -r -a GPU_ARRAY <<< "${GPU_IDS}"

derive_docker_gpu_ids() {
  local slurm_gpu_ids="${SLURM_JOB_GPUS:-${SLURM_STEP_GPUS:-}}"
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    if [[ -z "${slurm_gpu_ids}" ]]; then
      echo "physical Docker GPU IDs are unavailable for Slurm job ${SLURM_JOB_ID}; expected SLURM_JOB_GPUS or SLURM_STEP_GPUS" >&2
      exit 2
    fi
    if [[ -n "${DOCKER_GPU_IDS:-}" && "${DOCKER_GPU_IDS}" != "${slurm_gpu_ids}" ]]; then
      echo "DOCKER_GPU_IDS (${DOCKER_GPU_IDS}) does not match Slurm physical allocation (${slurm_gpu_ids})" >&2
      exit 2
    fi
    printf '%s\n' "${slurm_gpu_ids}"
    return
  fi
  if [[ -n "${DOCKER_GPU_IDS:-}" ]]; then
    printf '%s\n' "${DOCKER_GPU_IDS}"
    return
  fi
  printf '%s\n' "${GPU_IDS}"
}

DOCKER_GPU_IDS=""
if [[ "${SERVING_BACKEND}" == "sglang" ]]; then
  DOCKER_GPU_IDS="$(derive_docker_gpu_ids)"
  if [[ ! "${DOCKER_GPU_IDS}" =~ ^[A-Za-z0-9_.:-]+(,[A-Za-z0-9_.:-]+)*$ ]]; then
    echo "invalid physical Docker GPU ID list: ${DOCKER_GPU_IDS}" >&2
    exit 2
  fi
  IFS=',' read -r -a DOCKER_GPU_ARRAY <<< "${DOCKER_GPU_IDS}"
  if (( ${#DOCKER_GPU_ARRAY[@]} != ${#GPU_ARRAY[@]} )); then
    echo "Docker physical GPU count (${#DOCKER_GPU_ARRAY[@]}) does not match job-visible logical GPU count (${#GPU_ARRAY[@]})" >&2
    exit 2
  fi
fi
if ! [[ "${DATA_PARALLEL_SIZE}" =~ ^[1-9][0-9]*$ ]]; then
  echo "DATA_PARALLEL_SIZE must be a positive integer" >&2
  exit 2
fi
if [[ -z "${TP_SIZE:-}" ]]; then
  if (( DATA_PARALLEL_SIZE > 1 )); then
    if (( ${#GPU_ARRAY[@]} % DATA_PARALLEL_SIZE != 0 )); then
      echo "visible GPU count (${#GPU_ARRAY[@]}) must divide evenly by DATA_PARALLEL_SIZE (${DATA_PARALLEL_SIZE}) when TP_SIZE is unset" >&2
      exit 2
    fi
    TP_SIZE="$(( ${#GPU_ARRAY[@]} / DATA_PARALLEL_SIZE ))"
  else
    TP_SIZE="${#GPU_ARRAY[@]}"
  fi
fi
if ! [[ "${TP_SIZE}" =~ ^[1-9][0-9]*$ ]]; then
  echo "TP_SIZE must be a positive integer" >&2
  exit 2
fi
if (( TP_SIZE * DATA_PARALLEL_SIZE > ${#GPU_ARRAY[@]} )); then
  echo "TP_SIZE (${TP_SIZE}) * DATA_PARALLEL_SIZE (${DATA_PARALLEL_SIZE}) exceeds visible GPU count (${#GPU_ARRAY[@]})" >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
export GPU_IDS DOCKER_GPU_IDS TP_SIZE DATA_PARALLEL_SIZE

write_run_manifest() {
  "${PYTHON_BIN}" - "$RESULT_ROOT/run_manifest.json" <<'PY'
import json
import os
import sys
from pathlib import Path

keys = [
    "SLURM_JOB_ID",
    "SLURM_JOB_NAME",
    "SLURM_NODELIST",
    "CHECKPOINT_PATH",
    "RESULT_ROOT",
    "JOBS_DIR",
    "JOB_NAME",
    "SERVED_MODEL_NAME",
    "BASE_MODEL",
    "API_BASE",
    "SERVING_BACKEND",
    "GPU_IDS",
    "CUDA_VISIBLE_DEVICES",
    "SLURM_JOB_GPUS",
    "SLURM_STEP_GPUS",
    "DOCKER_GPU_IDS",
    "TP_SIZE",
    "DATA_PARALLEL_SIZE",
    "MAX_MODEL_LEN",
    "MAX_OUTPUT_TOKENS",
    "N_CONCURRENT",
    "NUM_SEEDS",
    "MAX_TURNS",
    "PROACTIVE_SUMMARIZATION_THRESHOLD",
    "TEMPERATURE",
    "TOP_P",
    "PRESENCE_PENALTY",
    "TIMEOUT_MULTIPLIER",
    "AGENT_SETUP_TIMEOUT_MULTIPLIER",
    "AGENT_TIMEOUT_MULTIPLIER",
    "VERIFIER_TIMEOUT_MULTIPLIER",
    "LLM_CALL_KWARGS_JSON",
    "CHAT_TEMPLATE_ENABLE_THINKING",
    "CHAT_TEMPLATE_PRESERVE_THINKING",
    "FORWARD_REASONING_HISTORY",
    "ASSERT_FORWARDED_REASONING_HISTORY",
    "REASONING_HISTORY_ASSERT_SCRIPT",
    "REASONING_HISTORY_CONTRACT",
    "REASONING_MODEL_CONTRACT_PROFILE",
    "REASONING_MODEL_CONTRACT_ASSERT_SCRIPT",
    "REASONING_CONTRACT_PROBE_ONLY",
    "REASONING_PARSER",
    "TOOL_CALL_PARSER",
    "ALL_TASKS",
    "INCLUDE_TASKS",
    "TASK_FILE",
    "DATASET",
    "TASK_PATH",
    "EXPECTED_TASK_COUNT",
    "MODEL_INFO",
    "VLLM_BIN",
    "SGLANG_IMAGE",
    "SGLANG_DOCKER_BIN",
    "SGLANG_CONTAINER",
    "SGLANG_MODEL_MOUNT_SOURCE",
    "SGLANG_MODEL_MOUNT",
    "SGLANG_MODEL_PATH",
    "SGLANG_MEM_FRACTION_STATIC",
    "SGLANG_MAX_RUNNING_REQUESTS",
    "SGLANG_SCHEDULE_POLICY",
    "MAX_LORA_RANK",
    "SWAP_SPACE",
    "LIMIT_MM_PER_PROMPT",
    "HARBOR_BIN",
    "HARBOR_SOURCE_ROOT",
    "HARBOR_DELETE_ENVIRONMENT",
    "HARBOR_EXTRA_DOCKER_COMPOSE",
    "PYTHON_BIN",
    "VLLM_ALLOW_LONG_MAX_MODEL_LEN",
]
manifest = {key: os.environ.get(key, "") for key in keys}
Path(sys.argv[1]).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
PY
}

validate_local_task_discovery() {
  if [[ -z "${TASK_PATH}" ]]; then
    return
  fi
  if [[ ! -d "${TASK_PATH}" ]]; then
    echo "TASK_PATH does not exist: ${TASK_PATH}" >&2
    exit 2
  fi
  local report="${RESULT_ROOT}/task_discovery_preflight.json"
  local discovered_count
  if ! discovered_count="$("${PYTHON_BIN}" - "${TASK_PATH}" "${report}" <<'PY'
import json
import sys
from pathlib import Path

from harbor.models.task.task import Task

root = Path(sys.argv[1]).resolve()
report_path = Path(sys.argv[2])
candidates = sorted(
    child
    for child in root.iterdir()
    if child.is_dir() and (child / "task.toml").is_file()
)
valid = []
invalid = []
for candidate in candidates:
    if Task.is_valid_dir(candidate):
        valid.append(candidate.name)
        continue
    try:
        Task(candidate)
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
    else:
        reason = "Task.is_valid_dir returned false"
    invalid.append({"task_name": candidate.name, "reason": reason})
payload = {
    "task_path": str(root),
    "candidate_count": len(candidates),
    "discovered_count": len(valid),
    "discovered_task_names": valid,
    "invalid_count": len(invalid),
    "invalid_task_names": [record["task_name"] for record in invalid],
    "invalid_tasks": invalid,
}
report_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
print(len(valid))
PY
)"; then
    echo "failed to inspect Harbor local task discovery under ${TASK_PATH}" >&2
    exit 2
  fi
  echo "Harbor local task discovery: discovered=${discovered_count} report=${report}"
  if [[ -n "${EXPECTED_TASK_COUNT}" && "${discovered_count}" != "${EXPECTED_TASK_COUNT}" ]]; then
    echo "Harbor discovered ${discovered_count} local tasks; expected ${EXPECTED_TASK_COUNT}; see ${report}" >&2
    exit 2
  fi
}

server_is_alive() {
  if [[ "${SERVING_BACKEND}" == "sglang" ]]; then
    [[ "$("${SGLANG_DOCKER_BIN}" inspect -f '{{.State.Running}}' "${SGLANG_CONTAINER}" 2>/dev/null || true)" == "true" ]]
  else
    [[ -n "${SERVER_PID:-}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null
  fi
}

print_server_log_tail() {
  if [[ "${SERVING_BACKEND}" == "sglang" ]]; then
    "${SGLANG_DOCKER_BIN}" logs --tail 200 "${SGLANG_CONTAINER}" >&2 2>/dev/null || true
  else
    tail -200 "${SERVER_LOG}" >&2 2>/dev/null || true
  fi
}

wait_for_server() {
  local deadline="${SERVER_READY_TIMEOUT_SECONDS:-${VLLM_READY_TIMEOUT_SECONDS:-1800}}"
  local start
  start="$(date +%s)"
  while true; do
    if curl -fsS "${API_BASE}/models" >"${RESULT_ROOT}/models_probe.json" 2>"${RESULT_ROOT}/models_probe.err"; then
      if grep -q "${SERVED_MODEL_NAME}" "${RESULT_ROOT}/models_probe.json"; then
        echo "${SERVING_BACKEND} is ready at ${API_BASE}"
        return 0
      fi
    fi
    if ! server_is_alive; then
      echo "${SERVING_BACKEND} server exited before readiness" >&2
      print_server_log_tail
      return 1
    fi
    if (( $(date +%s) - start >= deadline )); then
      echo "timed out waiting for ${SERVING_BACKEND} readiness after ${deadline}s" >&2
      print_server_log_tail
      return 1
    fi
    sleep 10
  done
}

vllm_serve_supports_flag() {
  local flag="$1"
  local flag_name="${flag#--}"
  local help_timeout="${VLLM_HELP_TIMEOUT_SECONDS:-120}"
  local help_text

  # Newer vLLM CLIs group serve options and require --help=<flag> to inspect
  # individual arguments. Older CLIs expose all flags in plain --help.
  if help_text="$(timeout "${help_timeout}" "${VLLM_BIN}" serve "--help=${flag_name}" 2>&1)"; then
    if grep -q "No group or arguments matching" <<<"${help_text}"; then
      return 1
    fi
    if grep -q -- "${flag}" <<<"${help_text}"; then
      return 0
    fi
  fi

  timeout "${help_timeout}" "${VLLM_BIN}" serve --help 2>/dev/null | grep -q -- "${flag}"
}

cleanup() {
  local exit_code=$?
  if [[ -n "${SERVER_LOG_PID:-}" ]] && kill -0 "${SERVER_LOG_PID}" 2>/dev/null; then
    kill "${SERVER_LOG_PID}" 2>/dev/null || true
    wait "${SERVER_LOG_PID}" 2>/dev/null || true
  fi
  if [[ "${SERVING_BACKEND}" == "sglang" ]]; then
    if "${SGLANG_DOCKER_BIN}" inspect "${SGLANG_CONTAINER}" >/dev/null 2>&1; then
      echo "stopping SGLang container=${SGLANG_CONTAINER}"
      "${SGLANG_DOCKER_BIN}" rm -f "${SGLANG_CONTAINER}" >/dev/null 2>&1 || true
    fi
  fi
  if [[ -n "${SERVER_PID:-}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "stopping ${SERVING_BACKEND} server pid=${SERVER_PID}"
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
  exit "${exit_code}"
}
trap cleanup EXIT

if [[ -n "${DATASET}" && -n "${TASK_PATH}" ]]; then
  echo "DATASET cannot be combined with TASK_PATH" >&2
  exit 2
fi
if [[ -z "${DATASET}" && -z "${TASK_PATH}" ]]; then
  echo "one of DATASET or TASK_PATH is required" >&2
  exit 2
fi
if ! [[ "${NUM_SEEDS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "NUM_SEEDS must be a positive integer" >&2
  exit 2
fi

echo "============================================"
echo "TB2 local-checkpoint eval"
echo "============================================"
echo "checkpoint: ${CHECKPOINT_PATH}"
echo "result root: ${RESULT_ROOT}"
echo "job name: ${JOB_NAME}"
echo "api base: ${API_BASE}"
echo "served model: ${SERVED_MODEL_NAME}"
echo "serving backend: ${SERVING_BACKEND}"
echo "job-visible logical gpu ids: ${GPU_IDS}"
if [[ "${SERVING_BACKEND}" == "sglang" ]]; then
  echo "Docker physical gpu ids: ${DOCKER_GPU_IDS}"
fi
echo "tp size: ${TP_SIZE}"
echo "dp size: ${DATA_PARALLEL_SIZE}"
echo "timeouts: task=${TIMEOUT_MULTIPLIER} setup=${AGENT_SETUP_TIMEOUT_MULTIPLIER} agent=${AGENT_TIMEOUT_MULTIPLIER} verifier=${VERIFIER_TIMEOUT_MULTIPLIER}"
if [[ -n "${TASK_PATH}" ]]; then
  echo "task source: path=${TASK_PATH}"
else
  echo "task source: dataset=${DATASET}"
fi
echo "tasks: all=${ALL_TASKS} include='${INCLUDE_TASKS}' task_file='${TASK_FILE}'"
echo "chat_template_enable_thinking=${CHAT_TEMPLATE_ENABLE_THINKING} preserve=${CHAT_TEMPLATE_PRESERVE_THINKING} forward_reasoning_history=${FORWARD_REASONING_HISTORY}"
echo "reasoning_history_contract=${REASONING_HISTORY_CONTRACT} reasoning_parser=${REASONING_PARSER} tool_call_parser=${TOOL_CALL_PARSER}"
echo "reasoning_model_contract_profile=${REASONING_MODEL_CONTRACT_PROFILE} probe_only=${REASONING_CONTRACT_PROBE_ONLY}"
echo "harbor_delete_environment=${HARBOR_DELETE_ENVIRONMENT}"
echo "============================================"

write_run_manifest
validate_local_task_discovery

if [[ "${RUN_DOCKER_PREFLIGHT}" == "true" ]]; then
  "${PYTHON_BIN}" "${OPEN_THOUGHTS_ROOT}/eval/local/tbench_docker_preflight.py" --cleanup | tee "${RESULT_ROOT}/docker_preflight.log"
fi

ADAPTER_ONLY=false
if [[ -f "${CHECKPOINT_PATH}/adapter_config.json" && ! -f "${CHECKPOINT_PATH}/config.json" ]]; then
  ADAPTER_ONLY=true
fi

if [[ "${SERVING_BACKEND}" == "sglang" ]]; then
  if [[ "${ADAPTER_ONLY}" == "true" ]]; then
    echo "SGLang serving requires a merged full checkpoint; adapter-only input is not allowed: ${CHECKPOINT_PATH}" >&2
    exit 2
  fi
  if [[ "${DATA_PARALLEL_SIZE}" != "1" ]]; then
    echo "SGLang launcher currently requires DATA_PARALLEL_SIZE=1" >&2
    exit 2
  fi
  if [[ ! -d "${SGLANG_MODEL_MOUNT_SOURCE}" ]]; then
    echo "SGLang model mount source does not exist: ${SGLANG_MODEL_MOUNT_SOURCE}" >&2
    exit 2
  fi

  sglang_args=(
    python3 -m sglang.launch_server
    --model-path "${SGLANG_MODEL_PATH}"
    --served-model-name "${SERVED_MODEL_NAME}"
    --tp-size "${TP_SIZE}"
    --context-length "${MAX_MODEL_LEN}"
    --mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC}"
    --max-running-requests "${SGLANG_MAX_RUNNING_REQUESTS}"
    --schedule-policy "${SGLANG_SCHEDULE_POLICY}"
    --trust-remote-code
    --host "${HOST}"
    --port "${PORT}"
  )
  if [[ -n "${REASONING_PARSER}" ]]; then
    sglang_args+=(--reasoning-parser "${REASONING_PARSER}")
  fi
  if [[ -n "${TOOL_CALL_PARSER}" ]]; then
    sglang_args+=(--tool-call-parser "${TOOL_CALL_PARSER}")
  fi
  if [[ "${LANGUAGE_MODEL_ONLY}" == "true" ]]; then
    sglang_args+=(--language-only)
  fi

  printf -v sglang_exec '%q ' "${sglang_args[@]}"
  sglang_command="python3 -m pip install -q distro && exec ${sglang_exec% }"
  docker_gpu_request="\"device=${DOCKER_GPU_IDS}\""
  docker_cmd=(
    "${SGLANG_DOCKER_BIN}" run -d
    --name "${SGLANG_CONTAINER}"
    --network host
    --ipc host
    --shm-size 128g
    --ulimit memlock=-1
    --ulimit stack=67108864
    --gpus "${docker_gpu_request}"
    -e CUDA_DEVICE_ORDER=PCI_BUS_ID
    -v "${SGLANG_MODEL_MOUNT_SOURCE}:${SGLANG_MODEL_MOUNT}:ro"
    --entrypoint bash
    "${SGLANG_IMAGE}"
    -lc "${sglang_command}"
  )

  printf 'SGLang Docker command:'
  printf ' %q' "${docker_cmd[@]}"
  printf '\n'
  if "${SGLANG_DOCKER_BIN}" inspect "${SGLANG_CONTAINER}" >/dev/null 2>&1; then
    "${SGLANG_DOCKER_BIN}" rm -f "${SGLANG_CONTAINER}" >/dev/null 2>&1 || true
  fi
  SERVER_ID="$("${docker_cmd[@]}")"
  echo "SGLang container id=${SERVER_ID}"
  "${SGLANG_DOCKER_BIN}" logs -f "${SGLANG_CONTAINER}" >"${SERVER_LOG}" 2>&1 &
  SERVER_LOG_PID=$!
else
  if [[ "${ADAPTER_ONLY}" == "true" ]]; then
    if [[ -z "${BASE_MODEL}" ]]; then
      BASE_MODEL="$("${PYTHON_BIN}" - "${CHECKPOINT_PATH}/adapter_config.json" <<'PY'
import json
import sys
cfg = json.load(open(sys.argv[1]))
print(cfg.get("base_model_name_or_path") or "")
PY
      )"
    fi
    if [[ -z "${BASE_MODEL}" ]]; then
      echo "LoRA checkpoint needs BASE_MODEL or adapter_config.json base_model_name_or_path" >&2
      exit 2
    fi
    echo "starting LoRA vLLM server for base=${BASE_MODEL}"
    cmd=(
      "${VLLM_BIN}" serve "${BASE_MODEL}"
      --host "${HOST}"
      --port "${PORT}"
      --served-model-name "${BASE_SERVED_NAME}"
      --tensor-parallel-size "${TP_SIZE}"
      --distributed-executor-backend "${DISTRIBUTED_EXECUTOR_BACKEND}"
      --dtype bfloat16
      --max-model-len "${MAX_MODEL_LEN}"
      --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
      --max-num-seqs "${MAX_NUM_SEQS}"
      --trust-remote-code
      --enable-lora
      --lora-modules "${SERVED_MODEL_NAME}=${CHECKPOINT_PATH}"
    )
    if [[ -n "${MAX_LORA_RANK}" ]]; then
      cmd+=(--max-lora-rank "${MAX_LORA_RANK}")
    fi
  else
    echo "starting full-checkpoint vLLM server"
    cmd=(
      "${VLLM_BIN}" serve "${CHECKPOINT_PATH}"
      --host "${HOST}"
      --port "${PORT}"
      --served-model-name "${SERVED_MODEL_NAME}"
      --tensor-parallel-size "${TP_SIZE}"
      --distributed-executor-backend "${DISTRIBUTED_EXECUTOR_BACKEND}"
      --dtype bfloat16
      --max-model-len "${MAX_MODEL_LEN}"
      --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
      --max-num-seqs "${MAX_NUM_SEQS}"
      --trust-remote-code
    )
  fi

  if [[ -n "${REASONING_PARSER}" ]]; then
    cmd+=(--reasoning-parser "${REASONING_PARSER}")
  fi
  if [[ "${ENABLE_AUTO_TOOL_CHOICE}" == "true" ]]; then
    cmd+=(--enable-auto-tool-choice)
  fi
  if [[ -n "${TOOL_CALL_PARSER}" ]]; then
    cmd+=(--tool-call-parser "${TOOL_CALL_PARSER}")
  fi
  if [[ "${ENABLE_PREFIX_CACHING}" == "true" ]]; then
    cmd+=(--enable-prefix-caching)
  fi
  if [[ "${LANGUAGE_MODEL_ONLY}" == "true" ]]; then
    cmd+=(--language-model-only)
  fi
  if [[ "${DISABLE_CUSTOM_ALL_REDUCE}" == "true" ]]; then
    cmd+=(--disable-custom-all-reduce)
  fi
  if [[ "${ENFORCE_EAGER}" == "true" ]]; then
    cmd+=(--enforce-eager)
  fi
  if [[ -n "${MAX_NUM_BATCHED_TOKENS}" ]]; then
    cmd+=(--max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}")
  fi
  if [[ "${DATA_PARALLEL_SIZE}" != "1" ]]; then
    if vllm_serve_supports_flag "--data-parallel-size"; then
      cmd+=(--data-parallel-size "${DATA_PARALLEL_SIZE}")
    else
      echo "requested DATA_PARALLEL_SIZE=${DATA_PARALLEL_SIZE}, but vLLM serve does not support --data-parallel-size" >&2
      exit 2
    fi
  fi
  if [[ -n "${SWAP_SPACE}" ]]; then
    if vllm_serve_supports_flag "--swap-space"; then
      cmd+=(--swap-space "${SWAP_SPACE}")
    else
      echo "vLLM serve does not support --swap-space; omitting SWAP_SPACE=${SWAP_SPACE}"
    fi
  fi
  if [[ -n "${LIMIT_MM_PER_PROMPT}" ]]; then
    cmd+=(--limit-mm-per-prompt "${LIMIT_MM_PER_PROMPT}")
  fi

  printf 'vLLM command:'
  printf ' %q' "${cmd[@]}"
  printf '\n'
  "${cmd[@]}" >"${SERVER_LOG}" 2>&1 &
  SERVER_PID=$!
fi

wait_for_server

if [[ "${ASSERT_FORWARDED_REASONING_HISTORY}" == "true" ]]; then
  if [[ ! -f "${REASONING_HISTORY_ASSERT_SCRIPT}" ]]; then
    echo "reasoning-history assertion script does not exist: ${REASONING_HISTORY_ASSERT_SCRIPT}" >&2
    exit 2
  fi
  "${PYTHON_BIN}" "${REASONING_HISTORY_ASSERT_SCRIPT}" \
    --api-base "${API_BASE}" \
    --model "${SERVED_MODEL_NAME}" \
    --model-info-json "${MODEL_INFO}" \
    --llm-call-kwargs-json "${LLM_CALL_KWARGS_JSON}" \
    --contract "${REASONING_HISTORY_CONTRACT}" \
    --output "${RESULT_ROOT}/reasoning_history_forwarding_audit.json"
fi

if [[ -n "${REASONING_MODEL_CONTRACT_PROFILE}" ]]; then
  if [[ ! -f "${REASONING_MODEL_CONTRACT_ASSERT_SCRIPT}" ]]; then
    echo "reasoning-model contract assertion script does not exist: ${REASONING_MODEL_CONTRACT_ASSERT_SCRIPT}" >&2
    exit 2
  fi
  "${PYTHON_BIN}" "${REASONING_MODEL_CONTRACT_ASSERT_SCRIPT}" \
    --api-base "${API_BASE}" \
    --model "${SERVED_MODEL_NAME}" \
    --profile "${REASONING_MODEL_CONTRACT_PROFILE}" \
    --output "${RESULT_ROOT}/reasoning_model_contract_audit.json"
fi

if [[ "${REASONING_CONTRACT_PROBE_ONLY}" == "true" ]]; then
  echo "reasoning contract probes passed; skipping Harbor task execution"
  exit 0
fi

DEFAULT_TASKS=(
  fix-git
  cobol-modernization
  regex-log
  log-summary-date-ranges
  openssl-selfsigned-cert
)
TASKS=()
if [[ "${ALL_TASKS}" != "true" ]]; then
  if [[ -n "${TASK_FILE}" ]]; then
    if [[ ! -f "${TASK_FILE}" ]]; then
      echo "TASK_FILE does not exist: ${TASK_FILE}" >&2
      exit 2
    fi
    while IFS= read -r task; do
      [[ -z "${task}" || "${task}" =~ ^[[:space:]]*# ]] && continue
      TASKS+=("${task}")
    done < "${TASK_FILE}"
  fi
  if [[ -n "${INCLUDE_TASKS}" ]]; then
    read -r -a INCLUDE_TASK_ARRAY <<< "${INCLUDE_TASKS}"
    for task in "${INCLUDE_TASK_ARRAY[@]}"; do
      TASKS+=("${task}")
    done
  fi
  if [[ "${#TASKS[@]}" -eq 0 ]]; then
    TASKS=("${DEFAULT_TASKS[@]}")
  fi
fi

INCLUDE_ARGS=()
if [[ "${ALL_TASKS}" != "true" ]]; then
  for task in "${TASKS[@]}"; do
    INCLUDE_ARGS+=(--include-task-name "${task}")
  done
fi

AGENT_KWARGS=(
  --agent-kwarg "api_base=${API_BASE}"
  --agent-kwarg "model_info=${MODEL_INFO}"
  --agent-kwarg "temperature=${TEMPERATURE}"
  --agent-kwarg "top_p=${TOP_P}"
  --agent-kwarg "presence_penalty=${PRESENCE_PENALTY}"
  --agent-kwarg "max_turns=${MAX_TURNS}"
  --agent-kwarg "enable_summarize=${ENABLE_SUMMARIZE}"
  --agent-kwarg "proactive_summarization_threshold=${PROACTIVE_SUMMARIZATION_THRESHOLD}"
  --agent-kwarg "interleaved_thinking=${FORWARD_REASONING_HISTORY}"
  --agent-kwarg suppress_max_turns_warning=true
)
if [[ -n "${LLM_CALL_KWARGS_JSON}" ]]; then
  AGENT_KWARGS+=(--agent-kwarg "llm_call_kwargs=${LLM_CALL_KWARGS_JSON}")
fi

DATASET_ARGS=()
if [[ -n "${DATASET}" ]]; then
  DATASET_ARGS+=(--dataset "${DATASET}")
else
  DATASET_ARGS+=(--path "${TASK_PATH}")
fi

HARBOR_LIFECYCLE_ARGS=()
if [[ "${HARBOR_DELETE_ENVIRONMENT}" == "true" ]]; then
  HARBOR_LIFECYCLE_ARGS+=(--delete)
else
  HARBOR_LIFECYCLE_ARGS+=(--no-delete)
fi
HARBOR_ENVIRONMENT_ARGS=()
if [[ -n "${HARBOR_EXTRA_DOCKER_COMPOSE}" ]]; then
  HARBOR_ENVIRONMENT_ARGS+=(
    --extra-docker-compose "${HARBOR_EXTRA_DOCKER_COMPOSE}"
  )
fi

echo "nvidia-smi preflight before Harbor eval"
nvidia-smi
echo "Harbor eval settings: n_concurrent=${N_CONCURRENT} num_seeds=${NUM_SEEDS}"

set +e
"${HARBOR_BIN}" run \
  "${DATASET_ARGS[@]}" \
  "${INCLUDE_ARGS[@]}" \
  --agent terminus-2 \
  --model "hosted_vllm/${SERVED_MODEL_NAME}" \
  "${AGENT_KWARGS[@]}" \
  --n-concurrent "${N_CONCURRENT}" \
  --n-attempts "${NUM_SEEDS}" \
  --timeout-multiplier "${TIMEOUT_MULTIPLIER}" \
  --agent-setup-timeout-multiplier "${AGENT_SETUP_TIMEOUT_MULTIPLIER}" \
  --agent-timeout-multiplier "${AGENT_TIMEOUT_MULTIPLIER}" \
  --verifier-timeout-multiplier "${VERIFIER_TIMEOUT_MULTIPLIER}" \
  --jobs-dir "${JOBS_DIR}" \
  --job-name "${JOB_NAME}" \
  "${HARBOR_LIFECYCLE_ARGS[@]}" \
  "${HARBOR_ENVIRONMENT_ARGS[@]}" \
  --yes \
  2>&1 | tee "${EVAL_LOG}"
HARBOR_EXIT=${PIPESTATUS[0]}
set -e

RESULT_JSON="${JOBS_DIR}/${JOB_NAME}/result.json"
if [[ -f "${RESULT_JSON}" ]]; then
  "${PYTHON_BIN}" "${OPEN_THOUGHTS_ROOT}/eval/local/summarize_harbor_result.py" \
    --result "${RESULT_JSON}" \
    --output "${SUMMARY_JSON}" \
    --markdown-output "${SUMMARY_MD}" \
    --model "${SERVED_MODEL_NAME}"
else
  echo "Harbor aggregate result not found: ${RESULT_JSON}" >&2
fi

exit "${HARBOR_EXIT}"

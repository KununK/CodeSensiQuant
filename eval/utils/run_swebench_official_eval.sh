#!/usr/bin/env bash
set -euo pipefail

# Run the official SWE-bench harness for a generated predictions.jsonl file.
#
# Expected local layout:
#   CodeSensiQuant/
#   SWE-bench/
#
# Install the official repo once before using this wrapper:
#   cd ../SWE-bench
#   python -m pip install -e .
#
# Example:
#   DATASET_NAME=SWE-bench/SWE-bench_Verified \
#   PREDICTIONS_PATH=eval/outputs/swebench/verified/qwen25-coder-7b-instruct-fp16/predictions.jsonl \
#   RUN_ID=qwen25-coder-7b-instruct-fp16_verified \
#   bash eval/utils/run_swebench_official_eval.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CSQ_REPO_DEFAULT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
QUANT_ROOT_DEFAULT="$(cd "${CSQ_REPO_DEFAULT}/.." && pwd)"

CSQ_REPO="${CSQ_REPO:-${CSQ_REPO_DEFAULT}}"
SWE_BENCH_REPO="${SWE_BENCH_REPO:-${QUANT_ROOT_DEFAULT}/SWE-bench}"

DATASET_NAME="${DATASET_NAME:-SWE-bench/SWE-bench_Verified}"
DATASET_SPLIT="${DATASET_SPLIT:-test}"
PREDICTIONS_PATH="${PREDICTIONS_PATH:?PREDICTIONS_PATH is required}"
RUN_ID="${RUN_ID:-$(basename "$(dirname "${PREDICTIONS_PATH}")")}"
REPORT_DIR="${REPORT_DIR:-${CSQ_REPO}/eval/outputs/swebench_official_results/${RUN_ID}}"

SWEBENCH_MAX_WORKERS="${SWEBENCH_MAX_WORKERS:-4}"
SWEBENCH_TIMEOUT="${SWEBENCH_TIMEOUT:-1800}"
SWEBENCH_OPEN_FILE_LIMIT="${SWEBENCH_OPEN_FILE_LIMIT:-4096}"
SWEBENCH_CACHE_LEVEL="${SWEBENCH_CACHE_LEVEL:-env}"
SWEBENCH_CLEAN="${SWEBENCH_CLEAN:-false}"
SWEBENCH_FORCE_REBUILD="${SWEBENCH_FORCE_REBUILD:-false}"
SWEBENCH_NAMESPACE="${SWEBENCH_NAMESPACE:-swebench}"
SWEBENCH_INSTANCE_IMAGE_TAG="${SWEBENCH_INSTANCE_IMAGE_TAG:-latest}"
SWEBENCH_ENV_IMAGE_TAG="${SWEBENCH_ENV_IMAGE_TAG:-latest}"
SWEBENCH_REWRITE_REPORTS="${SWEBENCH_REWRITE_REPORTS:-false}"
SWEBENCH_MODAL="${SWEBENCH_MODAL:-false}"
SWEBENCH_INSTANCE_IDS="${SWEBENCH_INSTANCE_IDS:-}"

if [[ "${PREDICTIONS_PATH}" != /* ]]; then
  PREDICTIONS_PATH="${CSQ_REPO}/${PREDICTIONS_PATH}"
fi
if [[ "${REPORT_DIR}" != /* ]]; then
  REPORT_DIR="${CSQ_REPO}/${REPORT_DIR}"
fi

if [[ ! -d "${SWE_BENCH_REPO}" ]]; then
  echo "SWE_BENCH_REPO not found: ${SWE_BENCH_REPO}" >&2
  exit 1
fi
if [[ ! -f "${PREDICTIONS_PATH}" ]]; then
  echo "PREDICTIONS_PATH not found: ${PREDICTIONS_PATH}" >&2
  exit 1
fi
mkdir -p "${REPORT_DIR}"

instance_args=()
if [[ -n "${SWEBENCH_INSTANCE_IDS}" ]]; then
  # shellcheck disable=SC2206
  instance_args=(--instance_ids ${SWEBENCH_INSTANCE_IDS})
fi

report_file_name="$("${PYTHON_BIN:-python}" - "${PREDICTIONS_PATH}" "${RUN_ID}" <<'PY'
import json
import sys
from pathlib import Path

predictions_path = Path(sys.argv[1])
run_id = sys.argv[2]
first = None
with predictions_path.open("r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            first = json.loads(line)
            break
if first is None:
    raise SystemExit("predictions file is empty")
model_name = str(first.get("model_name_or_path", "None")).replace("/", "__")
print(f"{model_name}.{run_id}.json")
PY
)"

cd "${SWE_BENCH_REPO}"

PYTHONPATH="${SWE_BENCH_REPO}:${PYTHONPATH:-}" python -m swebench.harness.run_evaluation \
  --dataset_name "${DATASET_NAME}" \
  --split "${DATASET_SPLIT}" \
  --predictions_path "${PREDICTIONS_PATH}" \
  --max_workers "${SWEBENCH_MAX_WORKERS}" \
  --open_file_limit "${SWEBENCH_OPEN_FILE_LIMIT}" \
  --timeout "${SWEBENCH_TIMEOUT}" \
  --force_rebuild "${SWEBENCH_FORCE_REBUILD}" \
  --cache_level "${SWEBENCH_CACHE_LEVEL}" \
  --clean "${SWEBENCH_CLEAN}" \
  --run_id "${RUN_ID}" \
  --namespace "${SWEBENCH_NAMESPACE}" \
  --instance_image_tag "${SWEBENCH_INSTANCE_IMAGE_TAG}" \
  --env_image_tag "${SWEBENCH_ENV_IMAGE_TAG}" \
  --rewrite_reports "${SWEBENCH_REWRITE_REPORTS}" \
  --report_dir "${REPORT_DIR}" \
  --modal "${SWEBENCH_MODAL}" \
  "${instance_args[@]}"

if [[ -f "${SWE_BENCH_REPO}/${report_file_name}" ]]; then
  cp "${SWE_BENCH_REPO}/${report_file_name}" "${REPORT_DIR}/summary.json"
  printf '%s\n' "${SWE_BENCH_REPO}/${report_file_name}" > "${REPORT_DIR}/source_report.txt"
  printf 'Copied SWE-bench summary report to %s\n' "${REPORT_DIR}/summary.json"
else
  echo "Warning: SWE-bench summary report not found: ${SWE_BENCH_REPO}/${report_file_name}" >&2
fi

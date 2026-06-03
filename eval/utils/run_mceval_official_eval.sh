#!/usr/bin/env bash
set -euo pipefail

# Execute McEval official evaluation in Docker for every generated
# eval/outputs/mceval/<subset>/<run>/official_inputs directory.
#
# Pull the image once before running:
#   docker pull multilingualnlp/mceval
#
# The upstream image may miss beautifulsoup4. If so, build the local patched
# image once:
#   mkdir -p /tmp/mceval-build-context
#   docker build -f eval/utils/Dockerfile.mceval -t mceval-csq /tmp/mceval-build-context
#
# Usage:
#   CONTAINER_ENGINE=docker CONTAINER_IMAGE=mceval-csq \
#     bash eval/utils/run_mceval_official_eval.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CSQ_REPO_DEFAULT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
QUANT_ROOT_DEFAULT="$(cd "${CSQ_REPO_DEFAULT}/.." && pwd)"

CONTAINER_ENGINE="${CONTAINER_ENGINE:-docker}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-multilingualnlp/mceval}"
CONTAINER_USER="${CONTAINER_USER:-$(id -u):$(id -g)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MCEVAL_REPO="${MCEVAL_REPO:-${QUANT_ROOT_DEFAULT}/McEval}"
CSQ_REPO="${CSQ_REPO:-${CSQ_REPO_DEFAULT}}"
INPUT_ROOT="${INPUT_ROOT:-${CSQ_REPO}/eval/outputs/mceval}"
RESULT_ROOT="${RESULT_ROOT:-${CSQ_REPO}/eval/outputs/mceval_official_results}"
SUMMARY_CSV="${SUMMARY_CSV:-${CSQ_REPO}/eval/outputs/mceval_official_summary.csv}"
TMP_ROOT="${TMP_ROOT:-${CSQ_REPO}/eval/outputs/mceval_official_tmp}"
KEEP_OFFICIAL_TMP="${KEEP_OFFICIAL_TMP:-0}"
RESUME_EVAL="${RESUME_EVAL:-0}"
RUN_NAME_GLOB="${RUN_NAME_GLOB:-}"
RUN_NAME_REGEX="${RUN_NAME_REGEX:-}"
CLEAN_OFFICIAL="${CLEAN_OFFICIAL:-0}"

cd "${CSQ_REPO}"

ensure_under_csq_repo() {
  local label="$1"
  local path="$2"
  if [[ "${path}" != "${CSQ_REPO}/"* ]]; then
    echo "${label} must be under ${CSQ_REPO}: ${path}" >&2
    exit 1
  fi
}

ensure_under_csq_repo "RESULT_ROOT" "${RESULT_ROOT}"
ensure_under_csq_repo "TMP_ROOT" "${TMP_ROOT}"

mapfile -t INPUT_DIRS < <(find "${INPUT_ROOT}" -type d -name official_inputs | sort)
if [[ -n "${RUN_NAME_GLOB}" ]]; then
  FILTERED_INPUT_DIRS=()
  for input_dir in "${INPUT_DIRS[@]}"; do
    run_name="$(basename "$(dirname "${input_dir}")")"
    if [[ "${run_name}" == ${RUN_NAME_GLOB} ]]; then
      FILTERED_INPUT_DIRS+=("${input_dir}")
    fi
  done
  INPUT_DIRS=("${FILTERED_INPUT_DIRS[@]}")
fi
if [[ -n "${RUN_NAME_REGEX}" ]]; then
  FILTERED_INPUT_DIRS=()
  for input_dir in "${INPUT_DIRS[@]}"; do
    run_name="$(basename "$(dirname "${input_dir}")")"
    if [[ "${run_name}" =~ ${RUN_NAME_REGEX} ]]; then
      FILTERED_INPUT_DIRS+=("${input_dir}")
    fi
  done
  INPUT_DIRS=("${FILTERED_INPUT_DIRS[@]}")
fi
if [[ "${#INPUT_DIRS[@]}" -eq 0 ]]; then
  echo "No official_inputs directories found under ${INPUT_ROOT}" >&2
  exit 1
fi

if [[ "${CLEAN_OFFICIAL}" == "1" ]]; then
  rm -rf "${RESULT_ROOT}" "${TMP_ROOT}"
fi

for input_dir in "${INPUT_DIRS[@]}"; do
  if [[ "${input_dir}" != "${CSQ_REPO}/"* ]]; then
    echo "Input directory must be under ${CSQ_REPO}: ${input_dir}" >&2
    exit 1
  fi
  rel="${input_dir#${INPUT_ROOT}/}"
  run_rel="${rel%/official_inputs}"
  result_dir="${RESULT_ROOT}/${run_rel}"
  tmp_dir="${TMP_ROOT}/${run_rel}"
  ensure_under_csq_repo "Result directory" "${result_dir}"
  ensure_under_csq_repo "Temp directory" "${tmp_dir}"
  container_input_dir="/workspace/CodeSensiQuant/${input_dir#${CSQ_REPO}/}"
  container_result_dir="/workspace/CodeSensiQuant/${result_dir#${CSQ_REPO}/}"
  rm -rf "${tmp_dir}"
  mkdir -p "${result_dir}"
  mkdir -p "${tmp_dir}"
  if [[ "${RESUME_EVAL}" != "1" ]]; then
    rm -f "${result_dir}/official_inputs.jsonl" "${result_dir}/official_inputs_detail.jsonl"
  fi

  echo "===== McEval official evaluation: ${run_rel} ====="

  "${CONTAINER_ENGINE}" run \
    --rm \
    --user "${CONTAINER_USER}" \
    --network none \
    -v "${MCEVAL_REPO}:/workspace/MMCodeEval:rw" \
    -v "${tmp_dir}:/workspace/MMCodeEval/eval/tmp:rw" \
    -v "${CSQ_REPO}:/workspace/CodeSensiQuant:rw" \
    "${CONTAINER_IMAGE}" \
    bash -lc "cd /workspace/MMCodeEval/eval && mkdir -p tmp && ${PYTHON_BIN} -u /workspace/CodeSensiQuant/eval/utils/mceval_eval_wrapper.py --result_path '${container_input_dir}' --save_path '${container_result_dir}'"

  if [[ "${KEEP_OFFICIAL_TMP}" != "1" ]]; then
    rm -rf "${tmp_dir}"
  fi
done

python eval/utils/summarize_mceval_official.py \
  --result-root "${RESULT_ROOT}" \
  --output "${SUMMARY_CSV}"

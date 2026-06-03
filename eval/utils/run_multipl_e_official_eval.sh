#!/usr/bin/env bash
set -euo pipefail

# Convert CodeSensiQuant MultiPL-E generations to official MultiPL-E json.gz,
# execute them with the official MultiPL-E evaluation container, then compute
# pass@1 for each dataset/run directory.
#
# By default this expects the official repo next to CodeSensiQuant:
#   ../MultiPL-E
#
# Build/pull the container once before running this script. One option:
#   cd ../MultiPL-E/evaluation
#   make build

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CSQ_ROOT_DEFAULT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
QUANT_ROOT_DEFAULT="$(cd "${CSQ_ROOT_DEFAULT}/.." && pwd)"

MULTIPLE_REPO="${MULTIPLE_REPO:-${QUANT_ROOT_DEFAULT}/MultiPL-E}"
EXPORT_INPUT_ROOT="${EXPORT_INPUT_ROOT:-${CSQ_ROOT_DEFAULT}/eval/outputs/multipl_e}"
INPUT_ROOT="${INPUT_ROOT:-${CSQ_ROOT_DEFAULT}/eval/outputs/multipl_e_official_inputs}"
RESULT_ROOT="${RESULT_ROOT:-${CSQ_ROOT_DEFAULT}/eval/outputs/multipl_e_official_results}"
PASSK_CSV="${PASSK_CSV:-${CSQ_ROOT_DEFAULT}/eval/outputs/multipl_e_official_passk.csv}"
SUMMARY_CSV="${SUMMARY_CSV:-${CSQ_ROOT_DEFAULT}/eval/outputs/multipl_e_official_summary.csv}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-multipl-e-eval}"
CONTAINER_ENGINE="${CONTAINER_ENGINE:-docker}"
CONTAINER_USER="${CONTAINER_USER:-$(id -u):$(id -g)}"
RUN_NAME_GLOB="${RUN_NAME_GLOB:-}"
RUN_NAME_REGEX="${RUN_NAME_REGEX:-}"
CLEAN_OFFICIAL="${CLEAN_OFFICIAL:-0}"

cd "${CSQ_ROOT_DEFAULT}"

ensure_under_csq_root() {
  local label="$1"
  local path="$2"
  if [[ "${path}" != "${CSQ_ROOT_DEFAULT}/"* ]]; then
    echo "${label} must be under ${CSQ_ROOT_DEFAULT}: ${path}" >&2
    exit 1
  fi
}

ensure_under_csq_root "INPUT_ROOT" "${INPUT_ROOT}"
ensure_under_csq_root "RESULT_ROOT" "${RESULT_ROOT}"

if [[ "${CLEAN_OFFICIAL}" == "1" ]]; then
  rm -rf "${INPUT_ROOT}" "${RESULT_ROOT}"
fi

export_args=(
  --input-root "${EXPORT_INPUT_ROOT}"
  --output-root "${INPUT_ROOT}"
  --overwrite
)
if [[ -n "${RUN_NAME_GLOB}" ]]; then
  export_args+=(--run-name-glob "${RUN_NAME_GLOB}")
fi
if [[ -n "${RUN_NAME_REGEX}" ]]; then
  export_args+=(--run-name-regex "${RUN_NAME_REGEX}")
fi

python eval/utils/export_multipl_e_official.py \
  "${export_args[@]}"

mkdir -p "${RESULT_ROOT}"

"${CONTAINER_ENGINE}" run \
  --rm \
  --user "${CONTAINER_USER}" \
  --network none \
  -v "${INPUT_ROOT}:/inputs:ro" \
  -v "${RESULT_ROOT}:/outputs:rw" \
  "${CONTAINER_IMAGE}" --dir /inputs --output-dir /outputs --recursive

mapfile -t RESULT_DIRS < <(find "${RESULT_ROOT}" -mindepth 2 -maxdepth 2 -type d | sort)
if [[ "${#RESULT_DIRS[@]}" -eq 0 ]]; then
  mapfile -t RESULT_DIRS < <(find "${RESULT_ROOT}" -mindepth 1 -maxdepth 1 -type d | sort)
fi

python "${MULTIPLE_REPO}/pass_k.py" "${RESULT_DIRS[@]}" | tee "${PASSK_CSV}"

python eval/utils/summarize_multipl_e_official.py \
  --result-root "${RESULT_ROOT}" \
  --output "${SUMMARY_CSV}"

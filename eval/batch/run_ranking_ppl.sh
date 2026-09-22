#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

: "${PPL_CONFIG:?Set PPL_CONFIG to a perplexity YAML config}"
: "${PPL_DATASET_KEY:?Set PPL_DATASET_KEY, for example code_magicoder}"
: "${PPL_BASE_RUN:?Set PPL_BASE_RUN to the INT4 baseline run name}"

PPL_LAYER_REGEX="${PPL_LAYER_REGEX:-degrade-l([0-9]+)-}"
PPL_TITLE="${PPL_TITLE:-${PPL_DATASET_KEY}}"
OUTPUT_ROOT="perplexity/${PPL_DATASET_KEY}/${PROFILE_NAME}"

run_basic_matrix \
  full \
  "${PPL_TITLE} PPL" \
  eval/utils/run_perplexity.py \
  "${PPL_CONFIG}" \
  "${OUTPUT_ROOT}" \
  "${OUTPUT_ROOT}"

if [[ "${PPL_SKIP_SUMMARY:-0}" != "1" ]]; then
  "${PYTHON_BIN}" eval/utils/summarize_perplexity.py \
    --root "eval/outputs/${OUTPUT_ROOT}" \
    --base-run "${PPL_BASE_RUN}" \
    --layer-regex "${PPL_LAYER_REGEX}" \
    --ranking-mode degrade \
    --expected-layers 48 \
    --title "${PPL_TITLE}"
fi

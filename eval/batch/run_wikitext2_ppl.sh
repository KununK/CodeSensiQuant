#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

OUTPUT_ROOT="perplexity/wikitext2/${PROFILE_NAME}"
run_basic_matrix \
  full \
  "WikiText-2 PPL" \
  eval/utils/run_perplexity.py \
  eval/utils/wikitext2_ppl.yaml \
  "${OUTPUT_ROOT}" \
  "${OUTPUT_ROOT}"

"${PYTHON_BIN}" eval/utils/summarize_perplexity.py \
  --root "eval/outputs/${OUTPUT_ROOT}" \
  --base-run qwen25-coder-14b-instruct-gptq-int2-c4

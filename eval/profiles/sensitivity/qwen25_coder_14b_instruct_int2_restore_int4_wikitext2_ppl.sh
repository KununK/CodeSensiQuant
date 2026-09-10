#!/usr/bin/env bash

PROFILE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${PROFILE_DIR}/qwen25_coder_14b_instruct_int2_c4_restore_int4_by_layer.sh"
LAYER_RESTORE_SPECS=("${RUN_SPECS[@]}")

PROFILE_NAME="qwen25_coder_14b_instruct_int2_restore_int4_wikitext2_ppl"

# INT2 base and INT4 donor are included as reference points. The remaining
# entries restore exactly one complete transformer layer from INT4 into INT2.
RUN_SPECS=(
  "qwen25-coder-14b-instruct-gptq-int2-c4|quant/outputs/gptq/qwen-qwen2.5-coder-14b-instruct-gptq-int2-c4|auto|none"
  "qwen25-coder-14b-instruct-gptq-int4-c4|quant/outputs/gptq/qwen-qwen2.5-coder-14b-instruct-gptq-int4-c4|auto|none"
  "${LAYER_RESTORE_SPECS[@]}"
)

unset LAYER_RESTORE_SPECS PROFILE_DIR

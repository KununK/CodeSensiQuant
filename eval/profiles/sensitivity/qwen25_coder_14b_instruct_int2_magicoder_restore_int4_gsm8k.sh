#!/usr/bin/env bash

PROFILE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${PROFILE_DIR}/qwen25_coder_14b_instruct_int2_magicoder_restore_int4_by_layer.sh"
LAYER_RESTORE_SPECS=("${RUN_SPECS[@]}")

PROFILE_NAME="qwen25_coder_14b_instruct_int2_magicoder_restore_int4_gsm8k"

# INT2/INT4 reference points followed by 48 single-layer INT2-to-INT4 restores.
RUN_SPECS=(
  "qwen25-coder-14b-instruct-gptq-int2-magicoder|quant/outputs/gptq/qwen-qwen2.5-coder-14b-instruct-gptq-int2-magicoder|auto|none"
  "qwen25-coder-14b-instruct-gptq-int4-magicoder|quant/outputs/gptq/qwen-qwen2.5-coder-14b-instruct-gptq-int4-magicoder|auto|none"
  "${LAYER_RESTORE_SPECS[@]}"
)

unset LAYER_RESTORE_SPECS PROFILE_DIR

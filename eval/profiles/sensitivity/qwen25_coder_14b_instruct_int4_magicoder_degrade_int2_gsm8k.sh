#!/usr/bin/env bash

PROFILE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${PROFILE_DIR}/qwen25_coder_14b_instruct_int4_magicoder_degrade_int2_by_layer.sh"
LAYER_DEGRADE_SPECS=("${RUN_SPECS[@]}")

PROFILE_NAME="qwen25_coder_14b_instruct_int4_magicoder_degrade_int2_gsm8k"

# INT4 is the ranking baseline; INT2 is retained as a low-bit reference point.
# The remaining entries downgrade exactly one complete transformer layer to INT2.
RUN_SPECS=(
  "qwen25-coder-14b-instruct-gptq-int4-magicoder|quant/outputs/gptq/qwen-qwen2.5-coder-14b-instruct-gptq-int4-magicoder|auto|none"
  "qwen25-coder-14b-instruct-gptq-int2-magicoder|quant/outputs/gptq/qwen-qwen2.5-coder-14b-instruct-gptq-int2-magicoder|auto|none"
  "${LAYER_DEGRADE_SPECS[@]}"
)

unset LAYER_DEGRADE_SPECS PROFILE_DIR

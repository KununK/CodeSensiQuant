#!/usr/bin/env bash

PROFILE_NAME="qwen25_coder_14b_instruct_awq"

# Format:
#   run_name|model|dtype|quantization
RUN_SPECS=(
  "qwen25-coder-14b-instruct-awq-w4-g128-magicoder|quant/outputs/awq/qwen-qwen2.5-coder-14b-instruct-awq-w4-g128-magicoder-hf|auto|none"
)

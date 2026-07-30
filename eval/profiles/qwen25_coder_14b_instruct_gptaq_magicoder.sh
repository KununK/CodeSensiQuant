#!/usr/bin/env bash

PROFILE_NAME="qwen25_coder_14b_instruct_gptaq_magicoder"

# Format:
#   run_name|model|dtype|quantization
RUN_SPECS=(
  "qwen25-coder-14b-instruct-gptaq-int2-magicoder-alpha025|quant/outputs/gptaq/qwen-qwen2.5-coder-14b-instruct-gptaq-int2-magicoder-alpha025|auto|none"
  "qwen25-coder-14b-instruct-gptaq-int4-magicoder-alpha025|quant/outputs/gptaq/qwen-qwen2.5-coder-14b-instruct-gptaq-int4-magicoder-alpha025|fp16|none"
)

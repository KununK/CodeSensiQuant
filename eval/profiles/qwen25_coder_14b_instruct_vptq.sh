#!/usr/bin/env bash

PROFILE_NAME="qwen25_coder_14b_instruct_vptq"

# Format:
#   run_name|model|dtype|quantization
RUN_SPECS=(
  "qwen25-coder-14b-instruct-vptq-v8-k65536-0-magicoder|vptq:quant/outputs/vptq/qwen-qwen2.5-coder-14b-instruct-vptq-v8-k65536-0-magicoder-release/packed_model|auto|none"
  "qwen25-coder-14b-instruct-vptq-v8-k256-0-magicoder|vptq:quant/outputs/vptq/qwen-qwen2.5-coder-14b-instruct-vptq-v8-k256-0-magicoder-release/packed_model|auto|none"
  "qwen25-coder-14b-instruct-vptq-v4-k65536-0-magicoder|vptq:quant/outputs/vptq/qwen-qwen2.5-coder-14b-instruct-vptq-v4-k65536-0-magicoder-release/packed_model|auto|none"
)

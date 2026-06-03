#!/usr/bin/env bash

PROFILE_NAME="qwen25_coder_7b"

# This profile is for the non-Instruct model:
#   Qwen/Qwen2.5-Coder-7B
#
# Format:
#   run_name|model|dtype|quantization
RUN_SPECS=(
  "qwen25-coder-7b-fp32|Qwen/Qwen2.5-Coder-7B|fp32|none"
  "qwen25-coder-7b-fp16|Qwen/Qwen2.5-Coder-7B|fp16|none"
  "qwen25-coder-7b-bf16|Qwen/Qwen2.5-Coder-7B|bf16|none"
  "qwen25-coder-7b-bnb-int8|Qwen/Qwen2.5-Coder-7B|fp16|bnb_int8"
  "qwen25-coder-7b-bnb-nf4|Qwen/Qwen2.5-Coder-7B|fp16|bnb_nf4"
)

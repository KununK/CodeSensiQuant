#!/usr/bin/env bash

PROFILE_NAME="qwen25_coder_14b_instruct_aqlm"

# Format:
#   run_name|model|dtype|quantization
#
# These entries expect AQLM raw checkpoints from AQLM/main.py to be converted
# with AQLM/convert_to_hf.py first.
RUN_SPECS=(
  "qwen25-coder-14b-instruct-aqlm-1bit-1x8-magicoder|quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf|auto|none"
  "qwen25-coder-14b-instruct-aqlm-2bit-1x16-magicoder|quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf|auto|none"
  "qwen25-coder-14b-instruct-aqlm-4bit-2x16-magicoder|quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-4bit-2x16-magicoder-hf|auto|none"
)

#!/usr/bin/env bash

PROFILE_NAME="qwen25_coder_14b_instruct_csq_v1_hybrid"

# CSQ v1 hybrid-allocation checkpoints converted to HF inference format.
# Format: run_name|model|dtype|quantization
RUN_SPECS=(
  "qwen25-coder-14b-instruct-csq-v1-hybrid-target2.6000|quant/outputs/codesensiquant/csq-v1/qwen25-coder-14b-target2.6000-hybrid-hf|auto|none"
  "qwen25-coder-14b-instruct-csq-v1-hybrid-target3.3000|quant/outputs/codesensiquant/csq-v1/qwen25-coder-14b-target3.3000-hybrid-hf|auto|none"
  "qwen25-coder-14b-instruct-csq-v1-hybrid-target3.4800|quant/outputs/codesensiquant/csq-v1/qwen25-coder-14b-target3.4800-hybrid-hf|auto|none"
)

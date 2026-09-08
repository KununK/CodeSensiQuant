#!/usr/bin/env bash

PROFILE_NAME="qwen25_coder_14b_instruct_csq_v1"

# CSQ v1 independently loadable HF checkpoints.
# Format: run_name|model|dtype|quantization
RUN_SPECS=(
  "qwen25-coder-14b-instruct-csq-v1-target2.6000|quant/outputs/codesensiquant/csq-v1/qwen25-coder-14b-target2.6000-hf|auto|none"
  "qwen25-coder-14b-instruct-csq-v1-target3.2000|quant/outputs/codesensiquant/csq-v1/qwen25-coder-14b-target3.2000-hf|auto|none"
  "qwen25-coder-14b-instruct-csq-v1-target3.4800|quant/outputs/codesensiquant/csq-v1/qwen25-coder-14b-target3.4800-hf|auto|none"
)

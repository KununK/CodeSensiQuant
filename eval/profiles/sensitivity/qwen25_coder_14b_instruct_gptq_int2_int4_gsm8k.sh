#!/usr/bin/env bash

PROFILE_NAME="qwen25_coder_14b_instruct_gptq_int2_int4_gsm8k"

# GPTQ INT2 and INT4 reference checkpoints for GSM8K baseline evaluation.
RUN_SPECS=(
  "qwen25-coder-14b-instruct-gptq-int2-magicoder|quant/outputs/gptq/qwen-qwen2.5-coder-14b-instruct-gptq-int2-magicoder|auto|none"
  "qwen25-coder-14b-instruct-gptq-int4-magicoder|quant/outputs/gptq/qwen-qwen2.5-coder-14b-instruct-gptq-int4-magicoder|auto|none"
)

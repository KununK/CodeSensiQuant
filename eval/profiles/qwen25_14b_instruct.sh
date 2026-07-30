#!/usr/bin/env bash

PROFILE_NAME="qwen25_14b_instruct"

# Format:
#   run_name|model|dtype|quantization
RUN_SPECS=(
  "qwen25-14b-instruct-fp16|Qwen/Qwen2.5-14B-Instruct|fp16|none"
  "qwen25-14b-instruct-gptq-int2-magicoder|quant/outputs/gptq/qwen-qwen2.5-14b-instruct-gptq-int2-magicoder|auto|none"
  "qwen25-14b-instruct-gptq-int4-magicoder|quant/outputs/gptq/qwen-qwen2.5-14b-instruct-gptq-int4-magicoder|auto|none"
  "qwen25-14b-instruct-vptq-v8-k256-256-woft|vptq:VPTQ-community/Qwen2.5-14B-Instruct-v8-k256-256-woft|auto|none"
  "qwen25-14b-instruct-vptq-v8-k65536-0-woft|vptq:VPTQ-community/Qwen2.5-14B-Instruct-v8-k65536-0-woft|auto|none"
)

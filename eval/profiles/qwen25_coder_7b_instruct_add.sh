#!/usr/bin/env bash

PROFILE_NAME="qwen25_coder_7b_instruct"

# Format:
#   run_name|model|dtype|quantization
RUN_SPECS=(
  # "qwen25-coder-7b-instruct-fp32|Qwen/Qwen2.5-Coder-7B-Instruct|fp32|none"
  # "qwen25-coder-7b-instruct-fp16|Qwen/Qwen2.5-Coder-7B-Instruct|fp16|none"
  # "qwen25-coder-7b-instruct-bf16|Qwen/Qwen2.5-Coder-7B-Instruct|bf16|none"
  # "qwen25-coder-7b-instruct-bnb-int8|Qwen/Qwen2.5-Coder-7B-Instruct|fp16|bnb_int8"
  # "qwen25-coder-7b-instruct-bnb-nf4|Qwen/Qwen2.5-Coder-7B-Instruct|fp16|bnb_nf4"
  # "qwen25-coder-7b-instruct-gptq-int8|Qwen/Qwen2.5-Coder-7B-Instruct-GPTQ-Int8|auto|none"
  # "qwen25-coder-7b-instruct-gptq-int4|Qwen/Qwen2.5-Coder-7B-Instruct-GPTQ-Int4|auto|none"
  # "qwen25-coder-7b-instruct-gptq-int4-magicoder|quant/outputs/gptq/qwen-qwen2.5-coder-7b-instruct-gptq-int4-magicoder|auto|none"
  # "qwen25-coder-7b-instruct-gptq-int8-magicoder|quant/outputs/gptq/qwen-qwen2.5-coder-7b-instruct-gptq-int8-magicoder|auto|none"
  # "qwen25-coder-7b-instruct-gptq-int4-c4|quant/outputs/gptq/qwen-qwen2.5-coder-7b-instruct-gptq-int4-c4|auto|none"
  # "qwen25-coder-7b-instruct-gptq-int8-c4|quant/outputs/gptq/qwen-qwen2.5-coder-7b-instruct-gptq-int8-c4|auto|none"

  "qwen25-coder-7b-instruct-gptq-int2-magicoder|quant/outputs/gptq/qwen-qwen2.5-coder-7b-instruct-gptq-int2-magicoder|auto|none"
  "qwen25-coder-7b-instruct-gptq-int2-c4|quant/outputs/gptq/qwen-qwen2.5-coder-7b-instruct-gptq-int2-c4|auto|none"
)

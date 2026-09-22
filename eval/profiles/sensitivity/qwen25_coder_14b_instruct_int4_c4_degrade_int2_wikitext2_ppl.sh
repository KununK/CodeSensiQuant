#!/usr/bin/env bash

PROFILE_NAME="qwen25_coder_14b_instruct_int4_c4_degrade_int2_wikitext2_ppl"
BASE="quant/outputs/gptq/qwen-qwen2.5-coder-14b-instruct-gptq-int4-c4"
DONOR="quant/outputs/gptq/qwen-qwen2.5-coder-14b-instruct-gptq-int2-c4"
RUN_SPECS=(
  "qwen25-coder-14b-instruct-gptq-int4-c4|${BASE}|auto|none"
  "qwen25-coder-14b-instruct-gptq-int2-c4|${DONOR}|auto|none"
)
for layer in $(seq 0 47); do
  printf -v layer_padded '%02d' "${layer}"
  RUN_SPECS+=(
    "qwen25-coder-14b-instruct-gptq-int4-c4-degrade-l${layer_padded}-int2|mixed-gptq:base=${BASE};donor=${DONOR};tokenizer=${BASE};backend=triton;layers=${layer}|auto|none"
  )
done
unset BASE DONOR layer layer_padded


#!/usr/bin/env bash

PROFILE_NAME="qwen25_coder_14b_instruct_aqlm_near1bit_explore"

AQLM_1BIT="quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf"
AQLM_2BIT="quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf"
MLP="mlp.gate_proj,mlp.up_proj,mlp.down_proj"

# MBPP pre-screen pool for near-1bit candidates.
# Final 4-data recommendation should keep at most six configs from this track.
RUN_SPECS=(
  "qwen25-coder-14b-instruct-aqlm-near1bit-l28-2bit|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=28;tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-near1bit-l27-l28-2bit|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=27-28;tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-near1bit-l28-l29-2bit|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=28-29;tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-near1bit-l26-l29-2bit|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=26-29;tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-near1bit-l25-l29-v-2bit|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=25-29;modules=self_attn.v_proj;tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-near1bit-l24-l32-v-2bit|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=24-32;modules=self_attn.v_proj;tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-near1bit-l20-l40-v-2bit|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=20-40;modules=self_attn.v_proj;tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-near1bit-l16-l44-v-2bit|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=16-44;modules=self_attn.v_proj;tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-near1bit-l20-l40-o-2bit|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=20-40;modules=self_attn.o_proj;tokenizer=${AQLM_1BIT}|auto|none"
)

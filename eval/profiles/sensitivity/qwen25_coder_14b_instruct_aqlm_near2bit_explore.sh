#!/usr/bin/env bash

PROFILE_NAME="qwen25_coder_14b_instruct_aqlm_near2bit_explore"

AQLM_1BIT="quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf"
AQLM_2BIT="quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf"
ALL_LINEAR="self_attn.q_proj,self_attn.k_proj,self_attn.v_proj,self_attn.o_proj,mlp.gate_proj,mlp.up_proj,mlp.down_proj"
MLP_V="mlp.gate_proj,mlp.up_proj,mlp.down_proj,self_attn.v_proj"
MLP_V_O="mlp.gate_proj,mlp.up_proj,mlp.down_proj,self_attn.v_proj,self_attn.o_proj"
MLP_O="mlp.gate_proj,mlp.up_proj,mlp.down_proj,self_attn.o_proj"

# MBPP pre-screen pool for near-2bit candidates.
# Final 4-data recommendation should keep at most six configs from this track.
RUN_SPECS=(
  "qwen25-coder-14b-instruct-aqlm-near2bit-l8-l47-2bit|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=8-47;tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-near2bit-l10-l47-2bit|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=10-47;tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-near2bit-l12-l47-2bit|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=12-47;tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-near2bit-l14-l47-l12-l13-mlp-v-o|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=14-47;modules=${ALL_LINEAR};donor2=${AQLM_2BIT};layers2=12-13;modules2=${MLP_V_O};tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-near2bit-l14-l47-l12-l13-mlp-o|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=14-47;modules=${ALL_LINEAR};donor2=${AQLM_2BIT};layers2=12-13;modules2=${MLP_O};tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-near2bit-l16-l47-l12-l15-mlp-v-o|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=16-47;modules=${ALL_LINEAR};donor2=${AQLM_2BIT};layers2=12-15;modules2=${MLP_V_O};tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-near2bit-l16-l45-l12-l15-l46-l47-mlp-o|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=16-45;modules=${ALL_LINEAR};donor2=${AQLM_2BIT};layers2=12-15,46-47;modules2=${MLP_O};tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-near2bit-l16-l45-l12-l15-l46-l47-mlp-v|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=16-45;modules=${ALL_LINEAR};donor2=${AQLM_2BIT};layers2=12-15,46-47;modules2=${MLP_V};tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-near2bit-l16-l46-l12-l15-l47-mlp-v-o|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=16-46;modules=${ALL_LINEAR};donor2=${AQLM_2BIT};layers2=12-15,47;modules2=${MLP_V_O};tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-near2bit-l14-l45-l12-l13-l46-l47-mlp-v-o|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=14-45;modules=${ALL_LINEAR};donor2=${AQLM_2BIT};layers2=12-13,46-47;modules2=${MLP_V_O};tokenizer=${AQLM_1BIT}|auto|none"
)

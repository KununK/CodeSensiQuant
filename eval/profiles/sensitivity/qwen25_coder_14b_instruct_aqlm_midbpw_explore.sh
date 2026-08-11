#!/usr/bin/env bash

PROFILE_NAME="qwen25_coder_14b_instruct_aqlm_midbpw_explore"

AQLM_1BIT="quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf"
AQLM_2BIT="quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf"
ALL_LINEAR="self_attn.q_proj,self_attn.k_proj,self_attn.v_proj,self_attn.o_proj,mlp.gate_proj,mlp.up_proj,mlp.down_proj"
MLP_V="mlp.gate_proj,mlp.up_proj,mlp.down_proj,self_attn.v_proj"
MLP_V_O="mlp.gate_proj,mlp.up_proj,mlp.down_proj,self_attn.v_proj,self_attn.o_proj"
MLP_O="mlp.gate_proj,mlp.up_proj,mlp.down_proj,self_attn.o_proj"
GATE_DOWN_V="mlp.gate_proj,mlp.down_proj,self_attn.v_proj"
UP_DOWN_V="mlp.up_proj,mlp.down_proj,self_attn.v_proj"

# MBPP pre-screen pool for mid-BPW candidates.
# Final 4-data recommendation should keep at most six configs from this track.
RUN_SPECS=(
  "qwen25-coder-14b-instruct-aqlm-midbpw-l20-l40-all-linear-l16-l19-l41-l44-mlp-v|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=20-40;modules=${ALL_LINEAR};donor2=${AQLM_2BIT};layers2=16-19,41-44;modules2=${MLP_V};tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-midbpw-l20-l40-all-linear-l16-l19-l41-l45-mlp-v|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=20-40;modules=${ALL_LINEAR};donor2=${AQLM_2BIT};layers2=16-19,41-45;modules2=${MLP_V};tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-midbpw-l20-l40-all-linear-l15-l19-l41-l44-mlp-v|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=20-40;modules=${ALL_LINEAR};donor2=${AQLM_2BIT};layers2=15-19,41-44;modules2=${MLP_V};tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-midbpw-l20-l40-all-linear-l16-l19-l41-l44-gate-down-v|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=20-40;modules=${ALL_LINEAR};donor2=${AQLM_2BIT};layers2=16-19,41-44;modules2=${GATE_DOWN_V};tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-midbpw-l20-l40-all-linear-l16-l19-l41-l44-up-down-v|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=20-40;modules=${ALL_LINEAR};donor2=${AQLM_2BIT};layers2=16-19,41-44;modules2=${UP_DOWN_V};tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-midbpw-l20-l40-all-linear-l16-l19-l41-l47-mlp-v|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=20-40;modules=${ALL_LINEAR};donor2=${AQLM_2BIT};layers2=16-19,41-47;modules2=${MLP_V};tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-midbpw-l20-l40-all-linear-l13-l19-l41-l47-mlp-v|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=20-40;modules=${ALL_LINEAR};donor2=${AQLM_2BIT};layers2=13-19,41-47;modules2=${MLP_V};tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-midbpw-l20-l40-l47-all-linear-l16-l19-l41-l44-mlp-v|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=20-40,47;modules=${ALL_LINEAR};donor2=${AQLM_2BIT};layers2=16-19,41-44;modules2=${MLP_V};tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-midbpw-l18-l43-all-linear-l14-l17-l44-l47-mlp-v-o|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=18-43;modules=${ALL_LINEAR};donor2=${AQLM_2BIT};layers2=14-17,44-47;modules2=${MLP_V_O};tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-midbpw-l18-l43-all-linear-l14-l17-l44-l47-mlp-v|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=18-43;modules=${ALL_LINEAR};donor2=${AQLM_2BIT};layers2=14-17,44-47;modules2=${MLP_V};tokenizer=${AQLM_1BIT}|auto|none"
  "qwen25-coder-14b-instruct-aqlm-midbpw-l16-l43-all-linear-l12-l15-l44-l47-mlp-o|mixed-aqlm:base=${AQLM_1BIT};donor=${AQLM_2BIT};layers=16-43;modules=${ALL_LINEAR};donor2=${AQLM_2BIT};layers2=12-15,44-47;modules2=${MLP_O};tokenizer=${AQLM_1BIT}|auto|none"
)

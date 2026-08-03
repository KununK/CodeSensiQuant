#!/usr/bin/env bash

PROFILE_NAME="qwen25_coder_14b_instruct_aqlm_module_ablation"

# Format:
#   run_name|model|dtype|quantization
# Module-level mixed AQLM probes. Base is AQLM 1bit, donor is AQLM 2bit.
# The first batch keeps the best whole-layer window fixed at layers 16-44.
RUN_SPECS=(
  "qwen25-coder-14b-instruct-aqlm-1bit-l16-l44-attn-all-2bit|mixed-aqlm:base=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf;donor=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf;tokenizer=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf;layers=16-44;modules=self_attn.q_proj,self_attn.k_proj,self_attn.v_proj,self_attn.o_proj|auto|none"
  "qwen25-coder-14b-instruct-aqlm-1bit-l16-l44-mlp-all-2bit|mixed-aqlm:base=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf;donor=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf;tokenizer=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf;layers=16-44;modules=mlp.gate_proj,mlp.up_proj,mlp.down_proj|auto|none"
  "qwen25-coder-14b-instruct-aqlm-1bit-l16-l44-q-proj-2bit|mixed-aqlm:base=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf;donor=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf;tokenizer=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf;layers=16-44;modules=self_attn.q_proj|auto|none"
  "qwen25-coder-14b-instruct-aqlm-1bit-l16-l44-k-proj-2bit|mixed-aqlm:base=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf;donor=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf;tokenizer=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf;layers=16-44;modules=self_attn.k_proj|auto|none"
  "qwen25-coder-14b-instruct-aqlm-1bit-l16-l44-v-proj-2bit|mixed-aqlm:base=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf;donor=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf;tokenizer=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf;layers=16-44;modules=self_attn.v_proj|auto|none"
  "qwen25-coder-14b-instruct-aqlm-1bit-l16-l44-o-proj-2bit|mixed-aqlm:base=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf;donor=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf;tokenizer=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf;layers=16-44;modules=self_attn.o_proj|auto|none"
  "qwen25-coder-14b-instruct-aqlm-1bit-l16-l44-gate-proj-2bit|mixed-aqlm:base=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf;donor=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf;tokenizer=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf;layers=16-44;modules=mlp.gate_proj|auto|none"
  "qwen25-coder-14b-instruct-aqlm-1bit-l16-l44-up-proj-2bit|mixed-aqlm:base=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf;donor=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf;tokenizer=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf;layers=16-44;modules=mlp.up_proj|auto|none"
  "qwen25-coder-14b-instruct-aqlm-1bit-l16-l44-down-proj-2bit|mixed-aqlm:base=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf;donor=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf;tokenizer=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf;layers=16-44;modules=mlp.down_proj|auto|none"
)

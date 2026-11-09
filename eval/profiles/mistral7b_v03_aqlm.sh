#!/usr/bin/env bash

PROFILE_NAME="mistral7b_v03_aqlm"
RUN_SPECS=(
  "mistral7b-v03-fp16|/data/vlm/.cache/huggingface/hub/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71|float16|none"
  "mistral7b-v03-aqlm-1bit-formal|quant/outputs/aqlm/mistral-7b-instruct-v0.3-aqlm-1bit-1x8-magicoder-formal-hf|auto|none"
  "mistral7b-v03-aqlm-2bit-formal|quant/outputs/aqlm/mistral-7b-instruct-v0.3-aqlm-2bit-1x16-magicoder-formal-hf|auto|none"
)

#!/usr/bin/env bash

PROFILE_NAME="llama3_8b_instruct_aqlm"

# These paths are populated after AQLM quantization and HF conversion.
RUN_SPECS=(
  "llama3-8b-instruct-aqlm-1bit-1x8-magicoder|quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-1bit-1x8-magicoder-hf|auto|none"
  "llama3-8b-instruct-aqlm-2bit-1x16-magicoder|quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-2bit-1x16-magicoder-hf|auto|none"
)

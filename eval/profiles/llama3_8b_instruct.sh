#!/usr/bin/env bash

PROFILE_NAME="llama3_8b_instruct"

LLAMA3_MODEL="${LLAMA3_MODEL:-/data/vlm/.cache/huggingface/hub/models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/8afb486c1db24fe5011ec46dfbe5b5dccdb575c2}"

# Keep the same completion-style evaluation protocol used by the Qwen runs.
RUN_SPECS=(
  "llama3-8b-instruct-fp16|${LLAMA3_MODEL}|fp16|none"
)

unset LLAMA3_MODEL

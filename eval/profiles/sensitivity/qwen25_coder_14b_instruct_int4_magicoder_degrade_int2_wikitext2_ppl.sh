#!/usr/bin/env bash

PROFILE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${PROFILE_DIR}/qwen25_coder_14b_instruct_int4_magicoder_degrade_int2_gsm8k.sh"
PROFILE_NAME="qwen25_coder_14b_instruct_int4_magicoder_degrade_int2_wikitext2_ppl"
unset PROFILE_DIR

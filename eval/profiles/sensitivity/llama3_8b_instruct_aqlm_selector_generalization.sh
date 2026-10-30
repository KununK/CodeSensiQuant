#!/usr/bin/env bash

PROFILE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "${PROFILE_DIR}/../llama3_8b_instruct_aqlm.sh"
BASELINE_RUN_SPECS=("${RUN_SPECS[@]}")

source "${PROFILE_DIR}/llama3_8b_instruct_aqlm_calibration_selector_zero_shot.sh"
SELECTOR_RUN_SPECS=("${RUN_SPECS[@]}")

source "${PROFILE_DIR}/llama3_8b_instruct_aqlm_random_modules.sh"
RANDOM_RUN_SPECS=("${RUN_SPECS[@]}")

PROFILE_NAME="llama3_8b_instruct_aqlm_selector_generalization"
RUN_SPECS=(
  "${BASELINE_RUN_SPECS[@]}"
  "${SELECTOR_RUN_SPECS[@]}"
  "${RANDOM_RUN_SPECS[@]}"
)

unset PROFILE_DIR BASELINE_RUN_SPECS SELECTOR_RUN_SPECS RANDOM_RUN_SPECS

#!/usr/bin/env bash

PROFILE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${PROFILE_DIR}/qwen25_coder_14b_instruct_aqlm_mlp_selector.sh"
MLP_SPECS=("${RUN_SPECS[@]}")

PROFILE_NAME="qwen25_coder_14b_instruct_aqlm_mlp_bigcodebench_generalization"
# Only the two new frozen allocations; existing baseline/logistic/random scores are reused.
RUN_SPECS=()
for run_spec in "${MLP_SPECS[@]}"; do
  case "${run_spec%%|*}" in
    *-target3.2000|*-target3.4800) RUN_SPECS+=("${run_spec}") ;;
  esac
done

unset PROFILE_DIR MLP_SPECS run_spec

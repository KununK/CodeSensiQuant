#!/usr/bin/env bash

PROFILE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Reuse frozen 4data configurations; never resample or retrain for BigCodeBench.
source "${PROFILE_DIR}/../llama3_8b_instruct.sh"
BCB_BASELINE_SPECS=("${RUN_SPECS[@]}")
source "${PROFILE_DIR}/../llama3_8b_instruct_aqlm.sh"
BCB_BASELINE_SPECS+=("${RUN_SPECS[@]}")

source "${PROFILE_DIR}/llama3_8b_instruct_aqlm_pipeline_selector_aligned.sh"
BCB_SELECTOR_SPECS=()
for run_spec in "${RUN_SPECS[@]}"; do
  case "${run_spec%%|*}" in
    *-mlp_rank-target3.85) BCB_SELECTOR_SPECS+=("${run_spec}") ;;
  esac
done

source "${PROFILE_DIR}/llama3_8b_instruct_aqlm_random_modules.sh"
BCB_RANDOM_SPECS=()
for run_spec in "${RUN_SPECS[@]}"; do
  case "${run_spec%%|*}" in
    *-target3.85-baseline-random-modules-*) BCB_RANDOM_SPECS+=("${run_spec}") ;;
  esac
done

PROFILE_NAME="llama3_8b_instruct_aqlm_bigcodebench_generalization"
# Target 3.85 is the budget cap, not the actual loaded tensor BPW.
# Random trial 0/1/2 retain actual seeds 1/2/3 from the frozen source profile.
RUN_SPECS=("${BCB_BASELINE_SPECS[@]}" "${BCB_SELECTOR_SPECS[@]}" "${BCB_RANDOM_SPECS[@]}")

unset BCB_BASELINE_SPECS BCB_SELECTOR_SPECS BCB_RANDOM_SPECS PROFILE_DIR run_spec

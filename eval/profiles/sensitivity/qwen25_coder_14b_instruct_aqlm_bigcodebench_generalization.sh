#!/usr/bin/env bash

PROFILE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Reuse the exact allocations evaluated on the original four code datasets.
# This profile changes only the downstream benchmark to BigCodeBench.
source "${PROFILE_DIR}/qwen25_coder_14b_instruct_aqlm_calibration_selector.sh"
SELECTOR_SPECS=("${RUN_SPECS[@]}")

source "${PROFILE_DIR}/qwen25_coder_14b_instruct_aqlm_baseline_selectors.sh"
BASELINE_SPECS=("${RUN_SPECS[@]}")

PROFILE_NAME="qwen25_coder_14b_instruct_aqlm_bigcodebench_generalization"
RUN_SPECS=(
  "qwen25-coder-14b-instruct-aqlm-1bit-1x8-magicoder|quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf|auto|none"
  "qwen25-coder-14b-instruct-aqlm-2bit-1x16-magicoder|quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf|auto|none"
)

for run_spec in "${SELECTOR_SPECS[@]}"; do
  case "${run_spec}" in
    *-target3.2000-*|*-target3.4800-*) RUN_SPECS+=("${run_spec}") ;;
  esac
done

for run_spec in "${BASELINE_SPECS[@]}"; do
  case "${run_spec}" in
    *-target3.2000-baseline-random-modules-seed*|*-target3.4800-baseline-random-modules-seed*)
      RUN_SPECS+=("${run_spec}")
      ;;
  esac
done

unset BASELINE_SPECS PROFILE_DIR SELECTOR_SPECS run_spec

#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

timestamp() {
  date '+%Y-%m-%d %H:%M:%S %z'
}

run_step() {
  local label="$1"
  local script="$2"
  local start end elapsed status

  start="$(date +%s)"
  echo "===== START ${label}: $(timestamp) ====="
  set +e
  "${script}"
  status=$?
  set -e
  end="$(date +%s)"
  elapsed=$((end - start))
  if [[ "${status}" -eq 0 ]]; then
    echo "===== END ${label}: $(timestamp) | elapsed=${elapsed}s ====="
  else
    echo "===== FAIL ${label}: $(timestamp) | elapsed=${elapsed}s | exit=${status} ====="
  fi
  return "${status}"
}

run_step "HumanEval" "${SCRIPT_DIR}/run_humaneval.sh"
run_step "HumanEval+" "${SCRIPT_DIR}/run_humanevalplus.sh"
run_step "MBPP" "${SCRIPT_DIR}/run_mbpp.sh"
run_step "MBPP+" "${SCRIPT_DIR}/run_mbppplus.sh"
# run_step "MultiPL-E" "${SCRIPT_DIR}/run_multipl_e.sh"
# run_step "McEval" "${SCRIPT_DIR}/run_mceval.sh"
# run_step "BigCodeBench" "${SCRIPT_DIR}/run_bigcodebench.sh"

# Temporarily disabled: SWE-bench is much slower and usually run separately.
# run_step "SWE-bench Verified" "${SCRIPT_DIR}/run_swebench_verified.sh"
# run_step "SWE-bench Multilingual" "${SCRIPT_DIR}/run_swebench_multilingual.sh"

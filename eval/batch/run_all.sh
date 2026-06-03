#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

"${SCRIPT_DIR}/run_humaneval.sh"
"${SCRIPT_DIR}/run_humanevalplus.sh"
"${SCRIPT_DIR}/run_mbpp.sh"
"${SCRIPT_DIR}/run_mbppplus.sh"
"${SCRIPT_DIR}/run_multipl_e.sh"
"${SCRIPT_DIR}/run_mceval.sh"
"${SCRIPT_DIR}/run_bigcodebench.sh"

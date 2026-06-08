#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

"${SCRIPT_DIR}/smoke_humaneval.sh"
"${SCRIPT_DIR}/smoke_humanevalplus.sh"
"${SCRIPT_DIR}/smoke_mbpp.sh"
"${SCRIPT_DIR}/smoke_mbppplus.sh"
"${SCRIPT_DIR}/smoke_multipl_e.sh"
"${SCRIPT_DIR}/smoke_mceval.sh"
"${SCRIPT_DIR}/smoke_bigcodebench.sh"
"${SCRIPT_DIR}/smoke_swebench_verified.sh"
"${SCRIPT_DIR}/smoke_swebench_multilingual.sh"

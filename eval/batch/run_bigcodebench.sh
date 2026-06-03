#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

run_basic_matrix full "BigCodeBench-Instruct full" eval/utils/run_bigcodebench.py eval/utils/bigcodebench.yaml bigcodebench/instruct bigcodebench/instruct --bcb-split instruct

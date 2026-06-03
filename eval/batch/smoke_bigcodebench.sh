#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

run_basic_matrix smoke "BigCodeBench-Instruct smoke" eval/utils/run_bigcodebench.py eval/utils/bigcodebench.yaml bigcodebench/instruct bigcodebench/instruct --bcb-split instruct

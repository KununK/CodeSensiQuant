#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

run_swebench_matrix \
  full \
  "SWE-bench Multilingual full" \
  eval/utils/swebench_multilingual.yaml \
  multilingual \
  "SWE-bench/SWE-bench_Multilingual" \
  test

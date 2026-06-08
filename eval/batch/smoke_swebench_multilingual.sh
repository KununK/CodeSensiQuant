#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

run_swebench_matrix \
  smoke \
  "SWE-bench Multilingual smoke" \
  eval/utils/swebench_multilingual.yaml \
  multilingual \
  "SWE-bench/SWE-bench_Multilingual" \
  test

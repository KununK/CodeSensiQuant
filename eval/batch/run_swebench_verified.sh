#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

run_swebench_matrix \
  full \
  "SWE-bench Verified full" \
  eval/utils/swebench_verified.yaml \
  verified \
  "SWE-bench/SWE-bench_Verified" \
  test

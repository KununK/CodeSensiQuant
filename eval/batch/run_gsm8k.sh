#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

run_basic_matrix \
  full \
  "GSM8K Exact Match" \
  eval/utils/run_gsm8k.py \
  eval/utils/gsm8k.yaml \
  gsm8k \
  gsm8k

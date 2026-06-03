#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

run_basic_matrix smoke "MBPP smoke" eval/utils/run_mbpp.py eval/utils/mbpp.yaml mbpp mbpp

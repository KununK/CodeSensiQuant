#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

run_basic_matrix smoke "MBPP+ smoke" eval/utils/run_mbppplus.py eval/utils/mbppplus.yaml mbppplus mbppplus

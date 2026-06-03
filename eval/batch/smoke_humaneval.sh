#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

run_basic_matrix smoke "HumanEval smoke" eval/utils/run_humaneval.py eval/utils/humaneval.yaml humaneval humaneval

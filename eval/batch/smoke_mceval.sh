#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

subsets=()
get_mceval_subsets subsets
run_mceval_matrix smoke "${subsets[@]}"

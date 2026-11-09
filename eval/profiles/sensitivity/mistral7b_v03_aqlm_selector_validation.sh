#!/usr/bin/env bash

PROFILE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "${PROFILE_DIR}/../mistral7b_v03_aqlm.sh"
MISTRAL_VALIDATION_SPECS=("${RUN_SPECS[@]}")
source "${PROFILE_DIR}/mistral7b_v03_aqlm_pipeline_selector.sh"
MISTRAL_VALIDATION_SPECS+=("${RUN_SPECS[@]}")
source "${PROFILE_DIR}/mistral7b_v03_aqlm_random_modules.sh"
MISTRAL_VALIDATION_SPECS+=("${RUN_SPECS[@]}")

PROFILE_NAME="mistral7b_v03_aqlm_selector_validation"
# The same frozen specifications are used by 4data, BigCodeBench and size reports.
# Five MLP targets, six random controls (actual seeds 1/2/3), three baselines.
# Target BPW is a cap; actual allocated/loaded BPW is reported separately.
RUN_SPECS=("${MISTRAL_VALIDATION_SPECS[@]}")

unset MISTRAL_VALIDATION_SPECS PROFILE_DIR

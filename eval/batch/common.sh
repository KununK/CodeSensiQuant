#!/usr/bin/env bash
set -euo pipefail

BATCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CSQ_ROOT="$(cd "${BATCH_DIR}/../.." && pwd)"
EVAL_UTILS="${CSQ_ROOT}/eval/utils"
cd "${CSQ_ROOT}"

MODEL_PROFILE="${MODEL_PROFILE:-eval/profiles/qwen25_coder_7b_instruct.sh}"
if [[ "${MODEL_PROFILE}" != /* ]]; then
  MODEL_PROFILE="${CSQ_ROOT}/${MODEL_PROFILE}"
fi
if [[ ! -f "${MODEL_PROFILE}" ]]; then
  echo "MODEL_PROFILE not found: ${MODEL_PROFILE}" >&2
  exit 1
fi

# A profile must define:
#   PROFILE_NAME
#   RUN_SPECS=( "run_name|model|dtype|quantization" ... )
source "${MODEL_PROFILE}"

if [[ -z "${PROFILE_NAME:-}" ]]; then
  echo "Profile must define PROFILE_NAME" >&2
  exit 1
fi
if [[ "${#RUN_SPECS[@]}" -eq 0 ]]; then
  echo "Profile must define at least one RUN_SPECS item" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

PYTHON_BIN="${PYTHON_BIN:-python}"
FORCE_RERUN="${FORCE_RERUN:-0}"
RESUME_SMOKE="${RESUME_SMOKE:-0}"
SMOKE_LIMIT="${SMOKE_LIMIT:-5}"
RUN_FILTER="${RUN_FILTER:-}"
RUN_OFFICIAL_EVAL="${RUN_OFFICIAL_EVAL:-1}"
SKIP_EXISTING_OFFICIAL_EVAL="${SKIP_EXISTING_OFFICIAL_EVAL:-1}"

MCEVAL_CONTAINER_ENGINE="${MCEVAL_CONTAINER_ENGINE:-docker}"
MCEVAL_CONTAINER_IMAGE="${MCEVAL_CONTAINER_IMAGE:-mceval-csq}"
MULTIPLE_CONTAINER_ENGINE="${MULTIPLE_CONTAINER_ENGINE:-docker}"
MULTIPLE_CONTAINER_IMAGE="${MULTIPLE_CONTAINER_IMAGE:-multipl-e-eval}"
SWE_BENCH_REPO="${SWE_BENCH_REPO:-${CSQ_ROOT}/../SWE-bench}"
SWEBENCH_MAX_WORKERS="${SWEBENCH_MAX_WORKERS:-4}"
SWEBENCH_TIMEOUT="${SWEBENCH_TIMEOUT:-1800}"
SWEBENCH_CACHE_LEVEL="${SWEBENCH_CACHE_LEVEL:-env}"
SWEBENCH_CLEAN="${SWEBENCH_CLEAN:-false}"
# ghcr.io/nuprl/multipl-e-evaluation:latest currently lacks eval_adb.py and eval_dart.py.
# Clojure evaluation also requires Maven/Clojure deps that are not available under
# the default network-isolated non-root runner, so skip clj by default as well.
MULTIPL_E_SKIP_UNSUPPORTED_DATASETS="${MULTIPL_E_SKIP_UNSUPPORTED_DATASETS:-${MULTIPL_E_SKIP_OFFICIAL_UNSUPPORTED:-1}}"
MULTIPL_E_UNSUPPORTED_DATASETS="${MULTIPL_E_UNSUPPORTED_DATASETS:-${MULTIPL_E_OFFICIAL_UNSUPPORTED_DATASETS:-humaneval-adb humaneval-dart humaneval-clj mbpp-adb mbpp-clj}}"

MULTIPL_E_DATASETS_FULL=(
  humaneval-adb
  humaneval-clj
  humaneval-cpp
  humaneval-cs
  humaneval-d
  humaneval-dart
  humaneval-elixir
  humaneval-go
  humaneval-hs
  humaneval-java
  humaneval-jl
  humaneval-js
  humaneval-lua
  humaneval-ml
  humaneval-php
  humaneval-pl
  humaneval-r
  humaneval-rb
  humaneval-rkt
  humaneval-rs
  humaneval-scala
  humaneval-sh
  humaneval-swift
  humaneval-ts
  mbpp-adb
  mbpp-clj
  mbpp-cpp
  mbpp-cs
  mbpp-d
  mbpp-elixir
  mbpp-go
  mbpp-hs
  mbpp-java
  mbpp-jl
  mbpp-js
  mbpp-lua
  mbpp-ml
  mbpp-php
  mbpp-pl
  mbpp-r
  mbpp-rb
  mbpp-rkt
  mbpp-rs
  mbpp-scala
  mbpp-sh
  mbpp-swift
  mbpp-ts
)

run_name_for_mode() {
  local mode="$1"
  local base_name="$2"
  if [[ "${mode}" == "smoke" ]]; then
    printf 'smoke-%s' "${base_name}"
  else
    printf '%s' "${base_name}"
  fi
}

run_name_regex_for_mode() {
  local mode="$1"
  local names=()
  local run_spec base_run_name run_name escaped
  for run_spec in "${RUN_SPECS[@]}"; do
    IFS="|" read -r base_run_name _model _dtype _quantization <<< "${run_spec}"
    run_name="$(run_name_for_mode "${mode}" "${base_run_name}")"
    escaped="$(printf '%s' "${run_name}" | sed -e 's/[][(){}.^$+*?|\\]/\\&/g')"
    names+=("${escaped}")
  done
  local joined
  joined="$(IFS='|'; echo "${names[*]}")"
  printf '^(%s)$' "${joined}"
}

should_run_name() {
  local run_name="$1"
  if [[ -z "${RUN_FILTER}" ]]; then
    return 0
  fi
  [[ "${run_name}" == ${RUN_FILTER} ]]
}

is_official_only() {
  [[ "${RUN_FILTER}" == "__official_only__" ]]
}

set_resume_args() {
  local mode="$1"
  RESUME_ARGS=()
  if [[ "${FORCE_RERUN}" == "1" ]]; then
    RESUME_ARGS+=(--no-resume)
  elif [[ "${mode}" == "smoke" && "${RESUME_SMOKE}" != "1" ]]; then
    RESUME_ARGS+=(--no-resume)
  fi
}

set_limit_args() {
  local mode="$1"
  local limit_value="${LIMIT:-}"
  LIMIT_ARGS=()
  if [[ -z "${limit_value}" && "${mode}" == "smoke" ]]; then
    limit_value="${SMOKE_LIMIT}"
  fi
  if [[ -n "${limit_value}" ]]; then
    LIMIT_ARGS+=(--limit "${limit_value}")
  fi
}

run_basic_matrix() {
  local mode="$1"
  local label="$2"
  local runner="$3"
  local config="$4"
  local output_subdir="$5"
  local log_subdir="$6"
  shift 6
  local extra_args=("$@")

  if [[ "${DISABLE_THINKING:-0}" == "1" ]]; then
    case "$(basename "${runner}")" in
      run_mbpp.py|run_mbppplus.py|run_bigcodebench.py) extra_args+=(--disable-thinking) ;;
      run_humaneval.py|run_humanevalplus.py) ;; # These protocols use direct completion, not chat.
      *) echo "DISABLE_THINKING is not supported for runner: ${runner}" >&2; return 2 ;;
    esac
  fi

  mkdir -p "eval/outputs/${output_subdir}" "eval/logs/${log_subdir}"

  for run_spec in "${RUN_SPECS[@]}"; do
    IFS="|" read -r base_run_name model dtype quantization <<< "${run_spec}"
    local run_name
    run_name="$(run_name_for_mode "${mode}" "${base_run_name}")"
    if ! should_run_name "${run_name}"; then
      continue
    fi

    set_resume_args "${mode}"
    set_limit_args "${mode}"

    local output_dir="eval/outputs/${output_subdir}/${run_name}"
    local log_path="eval/logs/${log_subdir}/${run_name}.log"

    echo "===== ${PROFILE_NAME} / ${label}: ${run_name} ====="
    "${PYTHON_BIN}" "${runner}" \
      --config "${config}" \
      --model "${model}" \
      --dtype "${dtype}" \
      --quantization "${quantization}" \
      --output-dir "${output_dir}" \
      "${LIMIT_ARGS[@]}" \
      "${RESUME_ARGS[@]}" \
      "${extra_args[@]}" 2>&1 | tee "${log_path}"
  done
}

get_mceval_subsets() {
  local -n target_array="$1"
  read -r -a target_array <<< "${MCEVAL_SUBSETS:-generation}"
}

get_multipl_e_datasets() {
  local mode="$1"
  local -n target_array="$2"
  if [[ -n "${MULTIPL_E_DATASETS:-}" ]]; then
    read -r -a target_array <<< "${MULTIPL_E_DATASETS}"
  elif [[ "${mode}" == "smoke" ]]; then
    read -r -a target_array <<< "humaneval-cpp"
  else
    target_array=("${MULTIPL_E_DATASETS_FULL[@]}")
  fi
}

run_mceval_matrix() {
  local mode="$1"
  shift
  local subsets=("$@")

  for subset in "${subsets[@]}"; do
    run_basic_matrix \
      "${mode}" \
      "McEval ${subset} candidate generation" \
      "${EVAL_UTILS}/run_mceval.py" \
      "${EVAL_UTILS}/mceval.yaml" \
      "mceval/${subset}" \
      "mceval/${subset}" \
      --subset "${subset}"
  done

  if [[ "${RUN_OFFICIAL_EVAL}" == "1" ]]; then
    run_mceval_official_eval "${mode}" "${subsets[@]}"
  fi
}

run_swebench_matrix() {
  local mode="$1"
  local label="$2"
  local config="$3"
  local dataset_key="$4"
  local dataset_name="$5"
  local dataset_split="${6:-test}"

  run_basic_matrix \
    "${mode}" \
    "${label} prediction generation" \
    "${EVAL_UTILS}/run_swebench.py" \
    "${config}" \
    "swebench/${dataset_key}" \
    "swebench/${dataset_key}" \
    --dataset-split "${dataset_split}"

  if [[ "${RUN_OFFICIAL_EVAL}" == "1" ]]; then
    run_swebench_official_eval "${mode}" "${dataset_key}" "${dataset_name}" "${dataset_split}"
  fi
}

run_swebench_official_eval() {
  local mode="$1"
  local dataset_key="$2"
  local dataset_name="$3"
  local dataset_split="$4"
  local run_spec base_run_name model dtype quantization run_name predictions_path run_id report_dir official_log_path

  for run_spec in "${RUN_SPECS[@]}"; do
    IFS="|" read -r base_run_name model dtype quantization <<< "${run_spec}"
    run_name="$(run_name_for_mode "${mode}" "${base_run_name}")"
    if ! is_official_only && ! should_run_name "${run_name}"; then
      continue
    fi

    predictions_path="${CSQ_ROOT}/eval/outputs/swebench/${dataset_key}/${run_name}/predictions.jsonl"
    if [[ ! -f "${predictions_path}" ]]; then
      echo "Skipping SWE-bench official eval; predictions not found: ${predictions_path}" >&2
      continue
    fi

    run_id="${PROFILE_NAME}_${mode}_${dataset_key}_${run_name}"
    run_id="$(printf '%s' "${run_id}" | tr -c 'A-Za-z0-9_.-' '_')"
    report_dir="${CSQ_ROOT}/eval/outputs/swebench_official_results/${PROFILE_NAME}/${mode}/${dataset_key}/${run_name}"
    official_log_path="${CSQ_ROOT}/eval/logs/swebench/${dataset_key}/${run_name}.official.log"
    mkdir -p "$(dirname "${official_log_path}")" "${report_dir}"

    echo "===== ${PROFILE_NAME} / SWE-bench official evaluation: ${mode} / ${dataset_key} / ${run_name} ====="
    SWE_BENCH_REPO="${SWE_BENCH_REPO}" \
      DATASET_NAME="${dataset_name}" \
      DATASET_SPLIT="${dataset_split}" \
      PREDICTIONS_PATH="${predictions_path}" \
      RUN_ID="${run_id}" \
      REPORT_DIR="${report_dir}" \
      SWEBENCH_MAX_WORKERS="${SWEBENCH_MAX_WORKERS}" \
      SWEBENCH_TIMEOUT="${SWEBENCH_TIMEOUT}" \
      SWEBENCH_CACHE_LEVEL="${SWEBENCH_CACHE_LEVEL}" \
      SWEBENCH_CLEAN="${SWEBENCH_CLEAN}" \
      bash "${EVAL_UTILS}/run_swebench_official_eval.sh" 2>&1 | tee "${official_log_path}"
  done
}

run_mceval_official_eval() {
  local mode="$1"
  shift
  local subsets=("$@")
  local run_regex
  run_regex="$(run_name_regex_for_mode "${mode}")"

  for subset in "${subsets[@]}"; do
    local result_root summary_csv tmp_root official_log_path
    result_root="${CSQ_ROOT}/eval/outputs/mceval_official_results/${PROFILE_NAME}/${mode}/${subset}"
    summary_csv="${result_root}/summary.csv"
    tmp_root="${CSQ_ROOT}/eval/cache/mceval_official_tmp/${PROFILE_NAME}/${mode}/${subset}"
    official_log_path="${CSQ_ROOT}/eval/logs/mceval/${subset}/official_${PROFILE_NAME}_${mode}.log"
    mkdir -p "$(dirname "${official_log_path}")" "${result_root}" "${tmp_root}"

    echo "===== ${PROFILE_NAME} / McEval official Docker evaluation: ${mode} / ${subset} ====="
    CONTAINER_ENGINE="${MCEVAL_CONTAINER_ENGINE}" \
      CONTAINER_IMAGE="${MCEVAL_CONTAINER_IMAGE}" \
      INPUT_ROOT="${CSQ_ROOT}/eval/outputs/mceval/${subset}" \
      RESULT_ROOT="${result_root}" \
      SUMMARY_CSV="${summary_csv}" \
      TMP_ROOT="${tmp_root}" \
      RUN_NAME_REGEX="${run_regex}" \
      CLEAN_OFFICIAL="${CLEAN_OFFICIAL:-0}" \
      bash "${EVAL_UTILS}/run_mceval_official_eval.sh" 2>&1 | tee "${official_log_path}"
  done
}

run_multipl_e_matrix() {
  local mode="$1"
  local datasets=()
  local runnable_datasets=()
  get_multipl_e_datasets "${mode}" datasets

  for dataset_name in "${datasets[@]}"; do
    if should_skip_multipl_e_dataset "${dataset_name}"; then
      echo "===== ${PROFILE_NAME} / MultiPL-E skipped dataset: ${mode} / ${dataset_name} ====="
      echo "Skipping ${dataset_name}: current MultiPL-E evaluation setup does not support this subset by default."
      echo "Set MULTIPL_E_SKIP_UNSUPPORTED_DATASETS=0 if you have a compatible evaluator image."
      continue
    fi

    runnable_datasets+=("${dataset_name}")
    mkdir -p "eval/outputs/multipl_e/${dataset_name}" "eval/logs/multipl_e/${dataset_name}"

    for run_spec in "${RUN_SPECS[@]}"; do
      IFS="|" read -r base_run_name model dtype quantization <<< "${run_spec}"
      local run_name
      run_name="$(run_name_for_mode "${mode}" "${base_run_name}")"
      if ! should_run_name "${run_name}"; then
        continue
      fi

      set_resume_args "${mode}"
      set_limit_args "${mode}"

      local output_dir="eval/outputs/multipl_e/${dataset_name}/${run_name}"
      local log_path="eval/logs/multipl_e/${dataset_name}/${run_name}.log"

      echo "===== ${PROFILE_NAME} / MultiPL-E candidate generation: ${dataset_name} / ${run_name} ====="
      "${PYTHON_BIN}" "${EVAL_UTILS}/run_multipl_e.py" \
        --config "${EVAL_UTILS}/multipl_e.yaml" \
        --dataset-name "${dataset_name}" \
        --model "${model}" \
        --dtype "${dtype}" \
        --quantization "${quantization}" \
        --output-dir "${output_dir}" \
        "${LIMIT_ARGS[@]}" \
        "${RESUME_ARGS[@]}" \
        --skip-execution 2>&1 | tee "${log_path}"
    done
  done

  if [[ "${RUN_OFFICIAL_EVAL}" == "1" && "${#runnable_datasets[@]}" -gt 0 ]]; then
    run_multipl_e_official_eval "${mode}" "${runnable_datasets[@]}"
  fi
}

run_multipl_e_official_eval() {
  local mode="$1"
  shift
  local datasets=("$@")
  local run_regex
  run_regex="$(run_name_regex_for_mode "${mode}")"

  for dataset_name in "${datasets[@]}"; do
    if should_skip_multipl_e_dataset "${dataset_name}"; then
      echo "===== ${PROFILE_NAME} / MultiPL-E official Docker evaluation: ${mode} / ${dataset_name} ====="
      echo "Skipping ${dataset_name}: current MultiPL-E evaluation image does not support this subset by default."
      echo "Set MULTIPL_E_SKIP_UNSUPPORTED_DATASETS=0 if you have a compatible evaluator image."
      continue
    fi

    local result_root passk_csv summary_csv official_log_path
    result_root="${CSQ_ROOT}/eval/outputs/multipl_e_official_results/${PROFILE_NAME}/${mode}/${dataset_name}"
    passk_csv="${result_root}/passk.csv"
    summary_csv="${result_root}/summary.csv"
    official_log_path="${CSQ_ROOT}/eval/logs/multipl_e/${dataset_name}/official_${PROFILE_NAME}_${mode}.log"
    mkdir -p "$(dirname "${official_log_path}")" "${result_root}"

    if [[ "${SKIP_EXISTING_OFFICIAL_EVAL}" == "1" && "${FORCE_RERUN}" != "1" ]] \
      && multipl_e_official_results_complete "${mode}" "${passk_csv}" "${summary_csv}"; then
      echo "===== ${PROFILE_NAME} / MultiPL-E official Docker evaluation skipped: ${mode} / ${dataset_name} ====="
      echo "Existing official results found: ${result_root}"
      echo "Set FORCE_RERUN=1 or SKIP_EXISTING_OFFICIAL_EVAL=0 to rerun."
      continue
    fi

    echo "===== ${PROFILE_NAME} / MultiPL-E official Docker evaluation: ${mode} / ${dataset_name} ====="
    CONTAINER_ENGINE="${MULTIPLE_CONTAINER_ENGINE}" \
      CONTAINER_IMAGE="${MULTIPLE_CONTAINER_IMAGE}" \
      EXPORT_INPUT_ROOT="${CSQ_ROOT}/eval/outputs/multipl_e/${dataset_name}" \
      INPUT_ROOT="${CSQ_ROOT}/eval/outputs/multipl_e_official_inputs/${PROFILE_NAME}/${mode}/${dataset_name}" \
      RESULT_ROOT="${result_root}" \
      PASSK_CSV="${passk_csv}" \
      SUMMARY_CSV="${summary_csv}" \
      RUN_NAME_REGEX="${run_regex}" \
      CLEAN_OFFICIAL="${CLEAN_OFFICIAL:-1}" \
      bash "${EVAL_UTILS}/run_multipl_e_official_eval.sh" 2>&1 | tee "${official_log_path}"
  done
}

multipl_e_official_results_complete() {
  local mode="$1"
  local passk_csv="$2"
  local summary_csv="$3"
  local run_spec base_run_name run_name

  [[ -s "${passk_csv}" && -s "${summary_csv}" ]] || return 1

  for run_spec in "${RUN_SPECS[@]}"; do
    IFS="|" read -r base_run_name _model _dtype _quantization <<< "${run_spec}"
    run_name="$(run_name_for_mode "${mode}" "${base_run_name}")"
    if ! is_official_only && ! should_run_name "${run_name}"; then
      continue
    fi
    if ! awk -F, -v run_name="${run_name}" 'NR > 1 && $1 == run_name { found = 1 } END { exit !found }' "${passk_csv}"; then
      return 1
    fi
  done

  return 0
}

should_skip_multipl_e_dataset() {
  local dataset_name="$1"
  local unsupported
  if [[ "${MULTIPL_E_SKIP_UNSUPPORTED_DATASETS}" != "1" ]]; then
    return 1
  fi
  for unsupported in ${MULTIPL_E_UNSUPPORTED_DATASETS}; do
    if [[ "${dataset_name}" == "${unsupported}" ]]; then
      return 0
    fi
  done
  return 1
}

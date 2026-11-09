#!/usr/bin/env bash
set -euo pipefail

ROOT="${CSQ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
AQLM_ROOT="${AQLM_ROOT:-$(dirname "${ROOT}")/AQLM}"
PYTHON_BIN="${PYTHON_BIN:-${ROOT}/.venv/bin/python}"
MODEL="${MISTRAL_MODEL:-/data/vlm/.cache/huggingface/hub/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71}"
CALIBRATION="${CALIBRATION:-${ROOT}/quant/cache/aqlm/magicoder-mistral7b-instruct-v03-1024x4096.pth}"

case "${1:-}" in
  1) BITS=1; CODEBOOK_BITS=8 ;;
  2) BITS=2; CODEBOOK_BITS=16 ;;
  *) echo "Usage: bash $0 {1|2} [--resume]" >&2; exit 2 ;;
esac
shift
if (( $# > 1 )); then
  echo "Usage: bash $0 {1|2} [--resume]" >&2
  exit 2
fi
if (( $# == 1 )) && [[ "$1" != --resume ]]; then
  echo "Only --resume is accepted; formal algorithm settings cannot be overridden here." >&2
  exit 2
fi

NAME="mistral-7b-instruct-v0.3-aqlm-${BITS}bit-1x${CODEBOOK_BITS}-magicoder-formal"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/quant/outputs/aqlm/${NAME}}"
LOG_PATH="${LOG_PATH:-${ROOT}/quant/logs/aqlm/${NAME}.log}"
command=("${PYTHON_BIN}" "${AQLM_ROOT}/main.py" "${MODEL}" "${CALIBRATION}"
  --save "${OUTPUT_DIR}"
  --num_codebooks=1 --nbits_per_codebook="${CODEBOOK_BITS}" --in_group_size=8 --out_group_size=1
  --nsamples=1024 --val_size=128 --model_seqlen=4096
  --relative_mse_tolerance=0.01 --max_epochs=1000 --steps_per_epoch=100 --init_max_iter=100
  --lr=1e-4 --finetune_lr=1e-5
  --finetune_batch_size=32 --finetune_max_epochs=10 --finetune_early_stop=3 --finetune_keep_best
  --local_batch_size=1 --offload_activations --attn_implementation=eager
  --dtype=bfloat16 --seed=0 --skip_eval "$@")

printf 'Command:'
printf ' %q' "${command[@]}"
printf '\nLog: %s\n' "${LOG_PATH}"
if [[ "${DRY_RUN:-0}" == 1 ]]; then exit 0; fi

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export PYTHONUNBUFFERED=1
"${PYTHON_BIN}" "${ROOT}/quant/aqlm_compat/preflight_mistral.py" \
  --model "${MODEL}" --calibration "${CALIBRATION}" --output "${OUTPUT_DIR}" \
  --codebook-bits "${CODEBOOK_BITS}" --record-launch "$@"

mkdir -p "${OUTPUT_DIR}" "$(dirname "${LOG_PATH}")"
tee_args=()
if [[ "${1:-}" == --resume ]]; then tee_args=(-a); fi
cd "${AQLM_ROOT}"
"${command[@]}" 2>&1 | tee "${tee_args[@]}" "${LOG_PATH}"

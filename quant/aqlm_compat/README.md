# Qwen3 AQLM Compatibility

The local AQLM backend needs the accompanying `qwen3_transformers5.patch` before
quantizing Qwen3. This is an interface compatibility patch, not a change to AQ
codebook learning, XTX accumulation, beam search, or the optimization objective.
It preserves the native Qwen3 Q/K Norm and all other non-linear modules.

Tested environment: project `.venv`, PyTorch 2.11.0+cu126, Transformers 5.9.0.
The older `conda_envs/aqlm` has Transformers 4.40.1 and cannot load Qwen3.
The patch applies to the recorded local backend baseline, including pre-existing
`--skip_eval` and unquantized `lm_head` fixes; it is not a general upstream installer.
Do not overwrite another backend checkout without checking the diff.

## Validation

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
.venv/bin/python -m unittest discover -s quant/aqlm_compat/tests -v
```

The tests use tiny random models and CPU only: Qwen3/Qwen2/Llama full-model versus
layer replay, AQ statistics and a short optimizer step, batched fine-tuning,
layer serialization, and Transformers loading of packed 8/16-bit index checkpoints.
Synthetic export fixtures test packing/loading, not 14B quantization quality.
These checks do not replace a real-model CUDA smoke test.

## Prepare

Run on the quantization server. Download once if not cached. Calibration uses the
same Magicoder source, formatting, shuffle seed and sampling sizes as the formal
Qwen2.5 experiments, but must be tokenized again with the Qwen3 tokenizer.
Calibration contains teacher-forced instruction/response text, not generated CoT.

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source /data/vlm/jlk/switch-cuda.sh 12.6
source .venv/bin/activate
hf download Qwen/Qwen3-14B

python quant/make_aqlm_calibration.py \
  --config quant/aqlm_compat/qwen3_14b_magicoder.yaml \
  --output quant/cache/aqlm/magicoder-qwen3-14b-1024x4096.pth \
  --num-samples 1024 --model-seqlen 4096 --source-samples 8192 --seed 0
```

The calibration builder refuses to overwrite an existing cache unless explicitly
given `--overwrite`. Do not reuse Qwen2.5 token IDs.

On the .80 server, `qwen3_14b_magicoder.offline.yaml` instead points to the verified
local Qwen3 snapshot and the same Magicoder Parquet snapshot already copied from
the original cache. This avoids both tokenizer template Hub queries and dataset
downloads. With those local files present, use:

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python quant/make_aqlm_calibration.py \
  --config quant/aqlm_compat/qwen3_14b_magicoder.offline.yaml \
  --output quant/cache/aqlm/magicoder-qwen3-14b-1024x4096.pth \
  --num-samples 1024 --model-seqlen 4096 --source-samples 8192 --seed 0
```

This command also works with the older calibration builder on .80, which has no
`--model` override. Do not pass `--model` to that version: argparse interprets it
as an abbreviation of `--model-seqlen`. The offline config pins filesystem paths
and snapshot revisions; update them explicitly when moving to another server.

## Formal Quantization

The launcher prints the full underlying `AQLM/main.py` command and writes separate
logs under `quant/logs/aqlm`. It uses the project `.venv` Python explicitly.
Select available GPUs on the quantization server; these are examples, not reservations.

Terminal 1:

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source /data/vlm/jlk/switch-cuda.sh 12.6
export QWEN3_MODEL=/data/vlm/.cache/huggingface/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18
CUDA_VISIBLE_DEVICES=0 bash quant/aqlm_compat/quantize_qwen3_14b.sh 1
```

Terminal 2:

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source /data/vlm/jlk/switch-cuda.sh 12.6
export QWEN3_MODEL=/data/vlm/.cache/huggingface/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18
CUDA_VISIBLE_DEVICES=1 bash quant/aqlm_compat/quantize_qwen3_14b.sh 2
```

The formal settings match the original Qwen2.5 1/2-bit `args.pt`: 1024 total
sequences, 128 held out, sequence length 4096, relative MSE tolerance 0.01,
fine-tuning batch 32, up to 10 epochs, early stop 3, local batch 1, bfloat16,
seed 0, with activation offload. AQ has max_epochs=1000, steps_per_epoch=100,
init_max_iter=100, lr=1e-4 and block fine-tuning lr=1e-5.
The two runs differ only in codebook index width (8 or 16 bits), output and log paths.

No implicit resume or deletion is performed. To continue an interrupted run,
append `--resume`; this also appends rather than truncates its quantization log.
Without `--resume`, AQLM recomputes layers and overwrites same-named layer files.
`DRY_RUN=1` prints the command without loading a model or starting quantization.

## Convert After Completion

```bash
cd /data/vlm/jlk/Quant/AQLM
PYTHON=/data/vlm/jlk/Quant/CodeSensiQuant/.venv/bin/python
ROOT=/data/vlm/jlk/Quant/CodeSensiQuant
MODEL=/data/vlm/.cache/huggingface/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18
for layout in 1bit-1x8 2bit-1x16; do
  INPUT="${ROOT}/quant/outputs/aqlm/qwen-qwen3-14b-aqlm-${layout}-magicoder-formal"
  mkdir -p "${INPUT}-hf"
  HF_HUB_OFFLINE=1 "${PYTHON}" convert_to_hf.py "${MODEL}" "${INPUT}" "${INPUT}-hf" \
    --save_safetensors --save_tokenizer
done
```

For later evaluation, explicitly configure Qwen3 non-thinking mode for chat prompts
and use the same protocol for FP16, both quantized baselines, selector and random.
Do not silently change the completion-style benchmarks into a different prompt protocol.

## Small CUDA Generation Check

`smoke_qwen3_hf.py` uses four synthetic chat functions with thinking disabled and
two raw function-completion prompts. It records generated text, capped generation
length, restricted execution results and tensor memory. These six easy functions
are diagnostic cases, not a benchmark and not selector training feedback.

The same check compares cached token decoding with a full-sequence forward pass;
for quantized checkpoints, it also compares first-layer q_proj/down_proj CUDA
kernels with explicit dequantization for one-token and nine-token inputs.
Numerical comparisons require finite outputs and relative RMS error <= 0.02.
They exercise representative paths, not every possible input or kernel shape.

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source /data/vlm/jlk/switch-cuda.sh 12.6
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
.venv/bin/python quant/aqlm_compat/smoke_qwen3_hf.py \
  --model quant/outputs/aqlm/qwen-qwen3-14b-aqlm-1bit-1x8-magicoder-formal-hf \
  --output eval/outputs/aqlm_smoke/qwen3_14b/1bit-1x8.json
```

Repeat with the 2-bit checkpoint, or the local FP16 source snapshot as a control.
Choose a free GPU; FP16 source loading needs substantially more memory than the
quantized checkpoints. The reported peak includes numerical-check temporaries
and is not a standardized benchmark runtime-memory measurement.

## Llama 3.1 8B Instruct

The .80 launcher `quantize_llama31_8b.sh` uses the same formal algorithm settings
as the Qwen launcher, but pins the downloaded Llama-3.1 snapshot, a separate
tokenized calibration cache, output directories and logs. No older Llama-3 layers
or calibration token IDs are reused. The existing backend supports its `llama`
model type; the modern layer-output, RoPE and serialization fixes also apply.

Prepare calibration once, using the project `.venv` rather than the old AQLM conda:

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source .venv/bin/activate
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python quant/make_aqlm_calibration.py \
  --config quant/aqlm_compat/llama31_8b_magicoder.offline.yaml \
  --output quant/cache/aqlm/magicoder-llama31-8b-instruct-1024x4096.pth \
  --num-samples 1024 --model-seqlen 4096 --source-samples 8192 --seed 0
```

On separate terminals, select GPUs 0 and 1 as requested:

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source /data/vlm/jlk/switch-cuda.sh 12.6
CUDA_VISIBLE_DEVICES=0 bash quant/aqlm_compat/quantize_llama31_8b.sh 1
```

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source /data/vlm/jlk/switch-cuda.sh 12.6
CUDA_VISIBLE_DEVICES=1 bash quant/aqlm_compat/quantize_llama31_8b.sh 2
```

Outputs are `quant/outputs/aqlm/meta-llama-3.1-8b-instruct-aqlm-1bit-1x8-magicoder-formal`
and `...-2bit-1x16-magicoder-formal`. Logs have the same stems under
`quant/logs/aqlm/`. As with Qwen, first runs do not implicitly resume;
append `--resume` after interruption. `DRY_RUN=1` prints without loading a model.
No selector inference, drift collection or migration is part of these commands.

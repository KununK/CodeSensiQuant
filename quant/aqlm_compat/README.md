# Qwen3 AQLM Compatibility

## Mistral-7B-Instruct-v0.3 Formal Quantization

Mistral uses the existing external AQLM backend. No AQ algorithm changes or
selector-training changes are introduced by this launcher. Formal settings are
identical to the Qwen3/Llama3.1 launchers: 1024 sequences, 128 validation samples,
4096 tokens, AQ max_epochs=1000 / steps_per_epoch=100 / init_max_iter=100,
relative MSE tolerance 0.01, block fine-tuning batch 32 / max epochs 10 /
early stop 3 / keep best, local batch 1, BF16, eager attention and activation
offload. The only 1-bit/2-bit algorithm difference is index width 8/16.

The pinned source is the user-downloaded HF snapshot
`c170c708c41dac9275d15a8fff4eca08d52bab71`. HF loading uses the indexed
`model-0000*-of-00003.safetensors` shards, not the separate native-Mistral
`consolidated.safetensors` file. Do not sum both formats as one model.

Prepare the **Mistral-specific** token cache once, using the same pinned Magicoder
dataset and seed as earlier experiments:

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python quant/make_aqlm_calibration.py \
  --config quant/aqlm_compat/mistral7b_v03_magicoder.offline.yaml \
  --output quant/cache/aqlm/magicoder-mistral7b-instruct-v03-1024x4096.pth \
  --num-samples 1024 --model-seqlen 4096 --source-samples 8192 --seed 0
```

The v0.3 native chat template silently omits the initial system message in a
teacher-forced user/assistant pair. The YAML therefore places the same Python
programming instruction explicitly in the user text, with an empty system
message. The native template already inserts BOS/EOS; tokenization uses
`add_special_tokens=False` and this YAML disables additional inter-sample EOS.
Other model configs retain their previous EOS behavior by default. The builder
records formatting and EOS policy in the metadata; it does not generate answers.

Before formal quantization, source-model checks can run on one free GPU:

```bash
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
.venv/bin/python quant/aqlm_compat/smoke_mistral_source.py \
  --model /data/vlm/.cache/huggingface/hub/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71 \
  --calibration quant/cache/aqlm/magicoder-mistral7b-instruct-v03-1024x4096.pth \
  --output quant/logs/aqlm/mistral7b_v03_source_check.json
```

This uses BF16/eager, checks cached versus full logits, replays 32 blocks through
the actual AQLM activation-offload path on two short samples, and generates six
synthetic functions. It is not a full quantization run or a benchmark score.
Completion checks decode the input plus generated tokens together before taking
the suffix; decoding the suffix alone can lose a leading indentation space with
this tokenizer. Formal code runners now use this same Mistral-only boundary
handling through `eval/utils/generation_tokens.py`; Qwen/Llama calls are unchanged.

Start the two formal runs in separate terminals:

```bash
CUDA_VISIBLE_DEVICES=0 bash quant/aqlm_compat/quantize_mistral7b_v03.sh 1
CUDA_VISIBLE_DEVICES=1 bash quant/aqlm_compat/quantize_mistral7b_v03.sh 2
```

Outputs use `quant/outputs/aqlm/mistral-7b-instruct-v0.3-aqlm-{1bit-1x8,2bit-1x16}-magicoder-formal`;
logs use the matching basename under `quant/logs/aqlm/`. The launcher refuses
nonempty output directories unless explicit `--resume` is provided. It accepts
no algorithm overrides, so smoke settings cannot accidentally replace formal
settings. `DRY_RUN=1` prints the command without creating outputs or loading weights.
`MISTRAL_MODEL`, `CALIBRATION`, `AQLM_ROOT`, `OUTPUT_DIR`, and `LOG_PATH` can select
different filesystem locations; when using another server, sync the calibration
cache **and** its `.meta.json` and keep the model path consistent with metadata.

Interrupted runs append `--resume` to the same command. The preflight records a
`formal_launch.json` before starting, since upstream AQLM saves `args.pt` only at
the end; resume validates the original input hashes and formal settings. Existing
Qwen/Llama outputs and launchers are not changed.

After completion, convert with the same backend's `convert_to_hf.py`, using the
original Mistral snapshot as the config/tokenizer source. Outputs use the original
checkpoint name plus `-hf`. `convert_cpu.patch` adds `map_location="cpu"` to the
converter's layer/unquantized loads, because saved layers may retain CUDA storage
tags. It does not change codebooks or packing, and allows GPU-free conversion.
Apply only after checking the external backend diff; it is already applied here.

`check_mistral_hf.py` compares all 739 tensors against the original 32 layer
checkpoints and non-quantized weights: exact FP16 casts and signed int8/int16
packing, finite tensors, all 224 codebooks, formal args and complete layer logs.
Tokenizer comparison uses the loaded backend pipeline/template/special tokens,
not byte-identical JSON: Transformers updates serialization and saves the native
template in `chat_template.jinja` without changing its behavior.

Example verification after conversion (activate the project environment so ninja
is on PATH, and select a free GPU):

```bash
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
python -m quant.aqlm_compat.check_mistral_hf \
  --checkpoint quant/outputs/aqlm/mistral-7b-instruct-v0.3-aqlm-2bit-1x16-magicoder-formal \
  --model quant/outputs/aqlm/mistral-7b-instruct-v0.3-aqlm-2bit-1x16-magicoder-formal-hf \
  --output quant/logs/aqlm/mistral7b-v03-2bit-hf-check.json --cuda
```

The optional CUDA checks cover cached/full logits, official AQLM kernel versus
explicit dequantization, and six synthetic code tasks. Engineering correctness
and code-task quality are reported separately; failed tasks are not repaired.
The existing selector training pipeline accepts Mistral with
`analyse/selector_training_pipeline/configs/mistral7b_v03_code.json`.
The baseline profile is `eval/profiles/mistral7b_v03_aqlm.sh` (FP16, 1-bit, 2-bit).
Neither conversion nor verification launches full training automatically.
`model_size_report.py` prefers shards named by the HF weight index, so the
source snapshot's additional `consolidated.safetensors` is not counted twice.

## Qwen3 Compatibility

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

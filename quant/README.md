# Quantization Baselines

This directory keeps the reproducible baseline quantization workflow for
CodeSensiQuant.  The current SOTA-style baseline set is:

- GPTQ / GPTAQ: local GPTQModel-based PTQ.
- VPTQ: Microsoft VPTQ algorithm branch for quantization, main/release runtime for inference.
- AQLM: official AQLM quantization, converted to HF AQLM format for evaluation.
- AWQ: llm-awq search + real quantization, converted to a local HF AWQ directory.
- SpQR: official SpQR quantization, converted to a dense dequantized HF checkpoint for evaluation.
- QuIP: local Qwen2 adapter for QuIP LDLQ, saved as dense dequantized HF checkpoints for evaluation.
- AQLM mixed: runtime oracle layer/module mixing between local AQLM 1bit and
  2bit HF checkpoints for code-sensitive allocation experiments.

Unless noted otherwise, the main model is:

```bash
Qwen/Qwen2.5-Coder-14B-Instruct
```

Most code-task calibration uses Magicoder:

```text
ise-uiuc/Magicoder-OSS-Instruct-75K-Instruction-Response
```

The standard evaluation entry is:

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source /data/vlm/jlk/switch-cuda.sh 12.6
source .venv/bin/activate

CUDA_VISIBLE_DEVICES=2 \
MODEL_PROFILE=eval/profiles/<profile>.sh \
bash eval/batch/run_4data.sh 2>&1 | tee eval/logs/batch/<name>.log
```

For a quick load/generation check:

```bash
CUDA_VISIBLE_DEVICES=2 \
RUN_FILTER="*keyword*" \
MODEL_PROFILE=eval/profiles/<profile>.sh \
bash eval/batch/smoke_humaneval.sh 2>&1 | tee eval/logs/batch/smoke_<name>.log
```

## Directory Layout

Important local scripts:

```text
quant/run_gptq_quantize.py
quant/run_gptaq_quantize.py
quant/make_aqlm_calibration.py
quant/make_vptq_inv_hessian.py
quant/convert_vptq_algorithm_to_release.py
quant/convert_llm_awq_to_hf.py
quant/convert_spqr_legacy_to_dequantized_hf.py
```

Important output roots:

```text
quant/cache/    local calibration/Hessian caches; ignored by git
quant/logs/     local run logs; ignored by git
quant/outputs/  local quantized checkpoints; ignored by git
```

Do not commit generated tensors, quantized weights, Hessian caches, offload
directories, or evaluation logs.  The repository should track only scripts,
YAML/profile configs, converters, and documentation.

Important eval profiles:

```text
eval/profiles/qwen25_coder_14b_instruct.sh
eval/profiles/qwen25_coder_14b_instruct_gptaq_magicoder.sh
eval/profiles/qwen25_coder_14b_instruct_vptq.sh
eval/profiles/qwen25_coder_14b_instruct_aqlm.sh
eval/profiles/qwen25_coder_14b_instruct_awq.sh
eval/profiles/qwen25_coder_14b_instruct_spqr.sh
eval/profiles/qwen25_coder_14b_instruct_quip.sh
```

## BPW Accounting

Use `eval/utils/model_size_report.py` for real compressed HF checkpoints where
the runtime files actually contain compressed tensors, for example GPTQ, GPTAQ,
VPTQ release, AQLM HF, and AWQ HF:

```bash
CUDA_VISIBLE_DEVICES=2 python eval/utils/model_size_report.py \
  --profile eval/profiles/qwen25_coder_14b_instruct_vptq.sh \
  --output eval/outputs/model_size/qwen25_coder_14b_instruct_vptq.csv \
  --json-output eval/outputs/model_size/qwen25_coder_14b_instruct_vptq.json \
  --measure-runtime-load
```

Do not use dense checkpoint size for SpQR and QuIP dequantized evaluation
checkpoints.  Those checkpoints are intentionally saved as normal fp16
safetensors so that the existing evaluator can load them reliably.  Report
their algorithmic BPW instead.

AQLM mixed profiles are also special.  They are runtime oracle experiments that
load a 1bit base checkpoint and a 2bit donor checkpoint, then replace selected
layers or modules during evaluation.  `model_size_report.py` reports an
effective BPW estimate for the ideal mixed checkpoint; the value is suitable for
research comparison, but it is not yet a single packed artifact size.

Current Qwen2.5-Coder-14B-Instruct AQLM mixed representative points:

```text
AQLM 1bit baseline:                                      2.5853 BPW / 11.84 WT
AQLM 2bit baseline:                                      3.6699 BPW / 75.39 WT
near-1bit, L24-L32 v_proj -> 2bit:                       2.5937 BPW / 14.75 WT
mid-BPW, L20-L40 all-linear + L16-L19,L41-L44 MLP+V:     3.1959 BPW / 63.55 WT
high-mid, L20-L40 all-linear + L13-L19,L41-L47 MLP+V:    3.2978 BPW / 68.95 WT
near-2bit, L10-L47 all-linear + L0-L9 V+O:               3.4767 BPW / 75.08 WT
```

The near-2bit point is the current strongest tradeoff: it is within 3/963 tasks
of AQLM 2bit while reducing BPW from 3.6699 to 3.4767.

For current QuIP dense-dequantized checkpoints on Qwen2.5-Coder-14B-Instruct,
the effective full-model BPW is:

```text
QuIP 2bit LDLQ Magicoder: 3.477
QuIP 3bit LDLQ Magicoder: 4.371
QuIP 4bit LDLQ Magicoder: 5.266
```

This counts decoder linear layers at `wbits`, while embeddings, lm_head, norms,
and small unquantized tensors stay at fp16.  Do not report the 28 GiB dense
checkpoint size as compression size.

For current SpQR W3 g16 qq3 Magicoder, use the SpQR log's outlier share and the
SpQR accounting formula.  The completed run logged:

```text
global_ol_share: 1.767%
effective BPW: about 4.1904
```

Again, the dequantized HF directory is only for accuracy evaluation.

## GPTQ and GPTAQ

These use CodeSensiQuant's own scripts in the main `.venv`.

GPTQ:

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source /data/vlm/jlk/switch-cuda.sh 12.6
source .venv/bin/activate

CUDA_VISIBLE_DEVICES=2 python quant/run_gptq_quantize.py \
  --config quant/gptq_qwen25_coder_14b_instruct_magicoder.yaml \
  --bits 4 \
  --overwrite 2>&1 | tee quant/logs/gptq/qwen-qwen2.5-coder-14b-instruct-gptq-int4-magicoder.log
```

GPTAQ:

```bash
CUDA_VISIBLE_DEVICES=2 python quant/run_gptaq_quantize.py \
  --config quant/gptaq_qwen25_coder_14b_instruct_magicoder.yaml \
  --bits 4 \
  --overwrite 2>&1 | tee quant/logs/gptq/qwen-qwen2.5-coder-14b-instruct-gptaq-int4-magicoder-alpha025.log
```

Relevant eval profile:

```text
eval/profiles/qwen25_coder_14b_instruct_gptaq_magicoder.sh
```

Known reproducibility notes:

- `run_gptq_quantize.py` patches `optimum.gptq.quantizer.GPTQQuantizer.pack_model`
  when `model.hf_device_map` is missing.  Without this patch, some GPTQModel /
  Optimum combinations fail during packing.
- Keep GPTQ and GPTAQ in the CodeSensiQuant `.venv`; do not reuse the AQLM,
  AWQ, VPTQ algorithm, or QuIP conda envs for evaluation.

## VPTQ

VPTQ needs two environments:

- Quantization: `/data/vlm/jlk/conda_envs/vptq-algo`, used with the VPTQ
  `algorithm` branch.
- Inference/evaluation: CodeSensiQuant `.venv`, used with the VPTQ `main`
  branch release runtime.

### Quantization Environment

Use the fixed YAML instead of the upstream `algo-environment.yml` directly:

```bash
cd /data/vlm/jlk/Quant/VPTQ
source /data/vlm/jlk/switch-cuda.sh 12.6

conda env create \
  -p /data/vlm/jlk/conda_envs/vptq-algo \
  -f /data/vlm/jlk/Quant/tmp/vptq-algo-environment.fixed.yml

conda activate /data/vlm/jlk/conda_envs/vptq-algo

CUDA_HOME=/usr/local/cuda-12.6 \
TORCH_CUDA_ARCH_LIST=8.0 \
CMAKE_BUILD_PARALLEL_LEVEL=16 \
NVCC_THREADS=8 \
python -m pip install -e . --no-build-isolation
```

Known reproducibility notes:

- The upstream algorithm env can let pip upgrade RAPIDS dependencies to
  incompatible versions.  The fixed YAML pins RAPIDS-related packages:
  `cudf=23.12`, `cuml=23.12`, `cupy=12.*`, `pyarrow>=14,<15`,
  `protobuf>=4.21,<5`, and `cuda-python<12`.
- If `cudf` fails with `pyarrow.lib has no attribute PyExtensionType`, reinstall
  the fixed RAPIDS stack in the conda env.
- `flash_attn` is optional.  If it fails to build or download, use SDPA/eager
  attention rather than blocking VPTQ.

### Hessian and InvHessian

The upstream VPTQ/QuIP hessian path uses RedPajama by default.  For code
quantization, use the local Qwen/Magicoder hessian script in the modified
external repo:

```bash
cd /data/vlm/jlk/Quant/quip-sharp
conda activate /data/vlm/jlk/conda_envs/vptq-algo

CUDA_VISIBLE_DEVICES=1 python quantize_llama/hessian_offline_qwen.py \
  --base_model Qwen/Qwen2.5-Coder-14B-Instruct \
  --save_path /data/vlm/jlk/Quant/CodeSensiQuant/quant/cache/vptq_hessians/Hessians-Qwen2.5-Coder-14B-Instruct-magicoder-4096-4k \
  --devset_size 4096 \
  --ctx_size 4096 \
  --batch_size 4 \
  --chunk_size 16 \
  --sample_proc 1 \
  --save_activations \
  --act_save_rate 8 \
  2>&1 | tee /data/vlm/jlk/Quant/CodeSensiQuant/quant/cache/vptq_hessians/Hessians-Qwen2.5-Coder-14B-Instruct-magicoder-4096-4k.log
```

Then build inverse Hessian files:

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
conda activate /data/vlm/jlk/conda_envs/vptq-algo

CUDA_VISIBLE_DEVICES=1 python quant/make_vptq_inv_hessian.py \
  --hessian-path quant/cache/vptq_hessians/Hessians-Qwen2.5-Coder-14B-Instruct-magicoder-4096-4k \
  --output-path quant/cache/vptq_hessians/InvHessians-Qwen2.5-Coder-14B-Instruct-magicoder-4096-4k \
  --enable-perm \
  --overwrite \
  2>&1 | tee quant/cache/vptq_hessians/InvHessians-Qwen2.5-Coder-14B-Instruct-magicoder-4096-4k.log
```

Known reproducibility notes:

- If the hessian script crashes with `Cowardly refusing to serialize non-leaf
  tensor which requires_grad`, detach the activation tensor before putting it
  into the multiprocessing queue.  The local script has this patch.
- `devset_size=6144, ctx_size=4096` can be killed by system memory pressure
  during activation materialization.  The stable current setting is
  `devset_size=4096, ctx_size=4096, batch_size=4`.
- Low GPU memory during Hessian generation is not necessarily a bug.  Much of
  this stage is CPU/memory and inter-process transfer bound.

### VPTQ Quantization

Use the VPTQ `algorithm` branch and `vptq-algo` env.

2-ish bit, comparable to `v8-k65536-0`:

```bash
cd /data/vlm/jlk/Quant/VPTQ
conda activate /data/vlm/jlk/conda_envs/vptq-algo

CUDA_VISIBLE_DEVICES=1 python run_vptq.py \
  --model_name Qwen/Qwen2.5-Coder-14B-Instruct \
  --output_dir /data/vlm/jlk/Quant/CodeSensiQuant/quant/outputs/vptq/qwen-qwen2.5-coder-14b-instruct-vptq-v8-k65536-0-magicoder \
  --vector_lens -1 8 \
  --group_num 1 \
  --num_centroids -1 65536 \
  --num_res_centroids -1 -1 \
  --npercent 0 \
  --blocksize 128 \
  --seq_len 4096 \
  --kmeans_mode hessian \
  --num_gpus 1 \
  --enable_perm \
  --enable_norm \
  --save_packed_model \
  --hessian_path /data/vlm/jlk/Quant/CodeSensiQuant/quant/cache/vptq_hessians/Hessians-Qwen2.5-Coder-14B-Instruct-magicoder-4096-4k \
  --inv_hessian_path /data/vlm/jlk/Quant/CodeSensiQuant/quant/cache/vptq_hessians/InvHessians-Qwen2.5-Coder-14B-Instruct-magicoder-4096-4k \
  --ktol 1e-5 \
  --kiter 100 \
  2>&1 | tee /data/vlm/jlk/Quant/CodeSensiQuant/quant/logs/vptq/qwen-qwen2.5-coder-14b-instruct-vptq-v8-k65536-0-magicoder.log
```

1-ish bit:

```bash
CUDA_VISIBLE_DEVICES=1 python run_vptq.py \
  --model_name Qwen/Qwen2.5-Coder-14B-Instruct \
  --output_dir /data/vlm/jlk/Quant/CodeSensiQuant/quant/outputs/vptq/qwen-qwen2.5-coder-14b-instruct-vptq-v8-k256-0-magicoder \
  --vector_lens -1 8 \
  --group_num 1 \
  --num_centroids -1 256 \
  --num_res_centroids -1 -1 \
  --npercent 0 \
  --blocksize 128 \
  --seq_len 4096 \
  --kmeans_mode hessian \
  --num_gpus 1 \
  --enable_perm \
  --enable_norm \
  --save_packed_model \
  --hessian_path /data/vlm/jlk/Quant/CodeSensiQuant/quant/cache/vptq_hessians/Hessians-Qwen2.5-Coder-14B-Instruct-magicoder-4096-4k \
  --inv_hessian_path /data/vlm/jlk/Quant/CodeSensiQuant/quant/cache/vptq_hessians/InvHessians-Qwen2.5-Coder-14B-Instruct-magicoder-4096-4k \
  --ktol 1e-5 \
  --kiter 100 \
  2>&1 | tee /data/vlm/jlk/Quant/CodeSensiQuant/quant/logs/vptq/qwen-qwen2.5-coder-14b-instruct-vptq-v8-k256-0-magicoder.log
```

4-ish bit:

```bash
CUDA_VISIBLE_DEVICES=1 python run_vptq.py \
  --model_name Qwen/Qwen2.5-Coder-14B-Instruct \
  --output_dir /data/vlm/jlk/Quant/CodeSensiQuant/quant/outputs/vptq/qwen-qwen2.5-coder-14b-instruct-vptq-v4-k65536-0-magicoder \
  --vector_lens -1 4 \
  --group_num 1 \
  --num_centroids -1 65536 \
  --num_res_centroids -1 -1 \
  --npercent 0 \
  --blocksize 128 \
  --seq_len 4096 \
  --kmeans_mode hessian \
  --num_gpus 1 \
  --enable_perm \
  --enable_norm \
  --save_packed_model \
  --hessian_path /data/vlm/jlk/Quant/CodeSensiQuant/quant/cache/vptq_hessians/Hessians-Qwen2.5-Coder-14B-Instruct-magicoder-4096-4k \
  --inv_hessian_path /data/vlm/jlk/Quant/CodeSensiQuant/quant/cache/vptq_hessians/InvHessians-Qwen2.5-Coder-14B-Instruct-magicoder-4096-4k \
  --ktol 1e-5 \
  --kiter 100 \
  2>&1 | tee /data/vlm/jlk/Quant/CodeSensiQuant/quant/logs/vptq/qwen-qwen2.5-coder-14b-instruct-vptq-v4-k65536-0-magicoder.log
```

Known reproducibility notes:

- `run_vptq.py` may end with `NameError: name 'datasets' is not defined` after
  `save packed model to .../packed_model/`.  The packed model is already written;
  conversion can proceed.
- Do not evaluate the algorithm-branch packed model directly in CodeSensiQuant.
  Its config contains algorithm-only fields and the dequant path can fall back
  to slow Python/dequant behavior.

### Convert to Release Runtime

Switch VPTQ back to the `main` branch, install the release runtime into
CodeSensiQuant `.venv`, then sanitize the algorithm output:

```bash
cd /data/vlm/jlk/Quant/VPTQ
git checkout main
source /data/vlm/jlk/switch-cuda.sh 12.6

TORCH_CUDA_ARCH_LIST=8.0 \
CMAKE_BUILD_PARALLEL_LEVEL=16 \
NVCC_THREADS=8 \
uv pip install \
  --python /data/vlm/jlk/Quant/CodeSensiQuant/.venv/bin/python \
  --no-build-isolation \
  .
```

Example conversion:

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source .venv/bin/activate

python quant/convert_vptq_algorithm_to_release.py \
  --input quant/outputs/vptq/qwen-qwen2.5-coder-14b-instruct-vptq-v8-k65536-0-magicoder/2026-07-16-20-43-41/packed_model \
  --output quant/outputs/vptq/qwen-qwen2.5-coder-14b-instruct-vptq-v8-k65536-0-magicoder-release/packed_model \
  --overwrite
```

Relevant eval profile:

```text
eval/profiles/qwen25_coder_14b_instruct_vptq.sh
```

Known reproducibility notes:

- PyPI VPTQ can load with `undefined symbol` against the local torch/CUDA build.
  Build VPTQ from source for the target environment.
- VPTQ main/release with Transformers 5 needs the local `no_init_weights`
  compatibility patch in `vptq/layers/model_base.py`; without it, loading fails
  with `transformers.modeling_utils has no attribute no_init_weights`.
- Algorithm config keys such as `enable_proxy_error` and `norm_dim` are not
  accepted by the release loader.  `convert_vptq_algorithm_to_release.py`
  removes those keys and sets missing `indices_as_float=false`.

## AQLM

Use an isolated conda env:

```bash
cd /data/vlm/jlk/Quant/AQLM
source /data/vlm/jlk/switch-cuda.sh 12.6
conda activate /data/vlm/jlk/conda_envs/aqlm
```

Build Magicoder calibration once:

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source .venv/bin/activate

python quant/make_aqlm_calibration.py \
  --config quant/gptq_qwen25_coder_14b_instruct_magicoder.yaml \
  --output quant/cache/aqlm/magicoder-qwen25-coder-14b-1024x4096.pth \
  --num-samples 1024 \
  --model-seqlen 4096 \
  --source-samples 8192 \
  --seed 0 \
  --overwrite
```

AQLM 1bit:

```bash
cd /data/vlm/jlk/Quant/AQLM
conda activate /data/vlm/jlk/conda_envs/aqlm

CUDA_VISIBLE_DEVICES=1 python main.py \
  Qwen/Qwen2.5-Coder-14B-Instruct \
  /data/vlm/jlk/Quant/CodeSensiQuant/quant/cache/aqlm/magicoder-qwen25-coder-14b-1024x4096.pth \
  --nsamples=1024 \
  --val_size=0 \
  --model_seqlen=4096 \
  --num_codebooks=1 \
  --nbits_per_codebook=8 \
  --in_group_size=8 \
  --relative_mse_tolerance=0.05 \
  --finetune_batch_size=4 \
  --finetune_max_epochs=1 \
  --finetune_early_stop=1 \
  --finetune_keep_best \
  --local_batch_size=1 \
  --offload_activations \
  --attn_implementation eager \
  --dtype bfloat16 \
  --resume \
  --skip_eval \
  --save /data/vlm/jlk/Quant/CodeSensiQuant/quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder \
  2>&1 | tee /data/vlm/jlk/Quant/CodeSensiQuant/quant/logs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder.log
```

AQLM 2bit uses:

```text
--num_codebooks=1 --nbits_per_codebook=16 --in_group_size=8
```

AQLM 4bit uses:

```text
--num_codebooks=2 --nbits_per_codebook=16 --in_group_size=8
```

After quantization, convert with AQLM's HF conversion script and evaluate the
`*-hf` output directories:

```text
eval/profiles/qwen25_coder_14b_instruct_aqlm.sh
```

Known reproducibility notes:

- Do not let pip pull an arbitrary newest torch for AQLM.  We observed invalid
  combinations such as `torch 2.13.0+cu130` on a CUDA 12.6 machine.  Keep the
  AQLM env pinned to the local CUDA/PyTorch choice.
- AQLM upstream `get_loaders` did not accept the Magicoder `.pth` path until the
  local data loader patch.  Without it, it raises
  `Failed to load data from ... use one of [c4, wikitext2, ptb, pajama, none]`.
- `layer_device_original=device(type='cpu')` is expected with offloading; it is
  not evidence that quantization is CPU-only.
- The per-layer epoch loop is AQLM's codebook optimization loop.  It can print
  many epochs for layer 0 before moving on.
- Always pass `--skip_eval` for the baseline run.  Otherwise AQLM starts a
  Wikitext2 perplexity evaluation and may download extra data after quantizing.

## AWQ

Use the isolated AWQ env:

```bash
cd /data/vlm/jlk/Quant/llm-awq
source /data/vlm/jlk/switch-cuda.sh 12.6
conda activate /data/vlm/jlk/conda_envs/awq
```

Build kernels:

```bash
cd /data/vlm/jlk/Quant/llm-awq/awq/kernels

CUDA_HOME=/usr/local/cuda-12.6 \
TORCH_CUDA_ARCH_LIST=8.0 \
CMAKE_BUILD_PARALLEL_LEVEL=16 \
python setup.py install

export LD_LIBRARY_PATH=/data/vlm/jlk/conda_envs/awq/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
```

AWQ search:

```bash
cd /data/vlm/jlk/Quant/llm-awq
MODEL_PATH=/data/vlm/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-14B-Instruct/snapshots/aedcc2d42b622764e023cf882b6652e646b95671

CUDA_VISIBLE_DEVICES=2 /data/vlm/jlk/conda_envs/awq/bin/python -m awq.entry \
  --model_path "$MODEL_PATH" \
  --dtype bfloat16 \
  --w_bit 4 \
  --q_group_size 128 \
  --calib_data magicoder \
  --calib_samples 128 \
  --calib_seqlen 512 \
  --run_awq \
  --dump_awq /data/vlm/jlk/Quant/CodeSensiQuant/quant/cache/awq/qwen-qwen2.5-coder-14b-instruct-w4-g128-magicoder.pt \
  2>&1 | tee /data/vlm/jlk/Quant/CodeSensiQuant/quant/logs/awq/qwen-qwen2.5-coder-14b-instruct-w4-g128-magicoder.search.log
```

Real quantization:

```bash
CUDA_VISIBLE_DEVICES=2 /data/vlm/jlk/conda_envs/awq/bin/python -m awq.entry \
  --model_path "$MODEL_PATH" \
  --dtype bfloat16 \
  --w_bit 4 \
  --q_group_size 128 \
  --calib_data magicoder \
  --load_awq /data/vlm/jlk/Quant/CodeSensiQuant/quant/cache/awq/qwen-qwen2.5-coder-14b-instruct-w4-g128-magicoder.pt \
  --q_backend real \
  --dump_quant /data/vlm/jlk/Quant/CodeSensiQuant/quant/outputs/awq/qwen-qwen2.5-coder-14b-instruct-awq-w4-g128-magicoder.pt \
  2>&1 | tee /data/vlm/jlk/Quant/CodeSensiQuant/quant/logs/awq/qwen-qwen2.5-coder-14b-instruct-awq-w4-g128-magicoder.quant.log
```

Convert to a local HF AWQ directory:

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source .venv/bin/activate

python quant/convert_llm_awq_to_hf.py \
  --model-path "$MODEL_PATH" \
  --quantized-model-path quant/outputs/awq/qwen-qwen2.5-coder-14b-instruct-awq-w4-g128-magicoder-v2.pt \
  --output-dir quant/outputs/awq/qwen-qwen2.5-coder-14b-instruct-awq-w4-g128-magicoder-hf \
  --w-bit 4 \
  --q-group-size 128 \
  --overwrite
```

Relevant eval profile:

```text
eval/profiles/qwen25_coder_14b_instruct_awq.sh
```

Known reproducibility notes:

- CUDA 12.6 can build extensions against a PyTorch wheel built for cu121, but
  PyTorch will warn about a minor CUDA version mismatch.  This was acceptable
  for the AWQ env used here.
- If `import awq_inference_engine` fails with `libc10.so: cannot open shared
  object file`, export `LD_LIBRARY_PATH` to the torch lib directory as shown
  above.
- `VILA is not installed` is a multimodal warning from llm-awq and can be
  ignored for text-only Qwen2.5-Coder.
- llm-awq can rename the quantized output to `*-v2.pt`; use the actual emitted
  filename when converting.
- Magicoder calibration support is a local patch to llm-awq.  A fresh clone
  without that patch only supports its original calibration choices.

## SpQR

SpQR quantization currently uses CodeSensiQuant `.venv` with the SpQR inference
library installed:

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source .venv/bin/activate
uv pip freeze > /data/vlm/jlk/Quant/tmp/codesensiquant-before-spqr.txt

cd /data/vlm/jlk/Quant/SpQR/inference_lib
TORCH_CUDA_ARCH_LIST=8.0 \
CMAKE_BUILD_PARALLEL_LEVEL=16 \
MAX_JOBS=16 \
uv pip install \
  --python /data/vlm/jlk/Quant/CodeSensiQuant/.venv/bin/python \
  --no-build-isolation \
  .
```

Build Magicoder calibration:

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source .venv/bin/activate

python quant/make_aqlm_calibration.py \
  --config quant/gptq_qwen25_coder_14b_instruct_magicoder.yaml \
  --output quant/cache/spqr/magicoder-qwen25-coder-14b-1024x2048.pth \
  --num-samples 1024 \
  --model-seqlen 2048 \
  --source-samples 8192 \
  --seed 0 \
  --overwrite
```

Quantize:

```bash
cd /data/vlm/jlk/Quant/SpQR
source /data/vlm/jlk/switch-cuda.sh 12.6
source /data/vlm/jlk/Quant/CodeSensiQuant/.venv/bin/activate

MODEL_PATH=/data/vlm/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-14B-Instruct/snapshots/aedcc2d42b622764e023cf882b6652e646b95671
CALIB=/data/vlm/jlk/Quant/CodeSensiQuant/quant/cache/spqr/magicoder-qwen25-coder-14b-1024x2048.pth

CUDA_VISIBLE_DEVICES=2 python main.py "$MODEL_PATH" "$CALIB" \
  --wbits 3 \
  --groupsize 16 \
  --perchannel \
  --qq_scale_bits 3 \
  --qq_zero_bits 3 \
  --qq_groupsize 16 \
  --outlier_threshold 0.2 \
  --permutation_order act_order \
  --percdamp 1e0 \
  --nsamples 128 \
  --model_seqlen 2048 \
  --true-sequential \
  --offload_activations \
  --dtype auto \
  --skip_out_loss \
  --skip_eval \
  --save /data/vlm/jlk/Quant/CodeSensiQuant/quant/outputs/spqr/qwen-qwen2.5-coder-14b-instruct-spqr-w3-g16-qq3-magicoder-auto \
  2>&1 | tee /data/vlm/jlk/Quant/CodeSensiQuant/quant/logs/spqr/qwen-qwen2.5-coder-14b-instruct-spqr-w3-g16-qq3-magicoder-auto.quant.log
```

Convert to dense dequantized HF for evaluation:

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source .venv/bin/activate

python quant/convert_spqr_legacy_to_dequantized_hf.py \
  --model "$MODEL_PATH" \
  --legacy-path quant/outputs/spqr/qwen-qwen2.5-coder-14b-instruct-spqr-w3-g16-qq3-magicoder-auto \
  --output-dir quant/outputs/spqr/qwen-qwen2.5-coder-14b-instruct-spqr-w3-g16-qq3-magicoder-dequantized-hf \
  --save-tokenizer \
  --overwrite \
  2>&1 | tee quant/logs/spqr/qwen-qwen2.5-coder-14b-instruct-spqr-w3-g16-qq3-magicoder.convert_dequantized_hf.log
```

Relevant eval profile:

```text
eval/profiles/qwen25_coder_14b_instruct_spqr.sh
```

Known reproducibility notes:

- A fresh SpQR clone does not handle Transformers' newer Qwen2
  `position_embeddings` calling convention.  Without the local patch,
  quantization fails with `TypeError: cannot unpack non-iterable NoneType object`.
- The upstream out-loss calculation expects a scalar in some paths.  For Qwen2
  it can fail with `a Tensor with 2048 elements cannot be converted to Scalar`.
  Use the local `--skip_out_loss` path.
- Official compressed SpQR runtime was not stable enough for our Qwen2 setup.
  We evaluate the dense dequantized HF checkpoint and report algorithmic BPW,
  not dense checkpoint size.

## QuIP

QuIP uses an isolated conda env and a local Qwen2 adapter:

```bash
cd /data/vlm/jlk/Quant/QuIP
source /data/vlm/jlk/switch-cuda.sh 12.6
conda activate /data/vlm/jlk/conda_envs/quip
```

The Qwen2 adapter is:

```text
/data/vlm/jlk/Quant/QuIP/qwen.py
```

Run 2bit, 3bit, and 4bit:

```bash
CUDA_VISIBLE_DEVICES=2 /data/vlm/jlk/conda_envs/quip/bin/python qwen.py \
  Qwen/Qwen2.5-Coder-14B-Instruct \
  magicoder \
  --wbits 2 \
  --quant ldlq \
  --incoh_processing \
  --nsamples 128 \
  --source_samples 8192 \
  --seqlen 2048 \
  --save /data/vlm/jlk/Quant/CodeSensiQuant/quant/outputs/quip/qwen-qwen2.5-coder-14b-instruct-quip-2bit-ldlq-magicoder-dequantized-hf \
  --save_tokenizer \
  2>&1 | tee /data/vlm/jlk/Quant/CodeSensiQuant/quant/logs/quip/qwen-qwen2.5-coder-14b-instruct-quip-2bit-ldlq-magicoder.log
```

Change `--wbits` and output/log names for 3bit and 4bit:

```text
qwen-qwen2.5-coder-14b-instruct-quip-3bit-ldlq-magicoder-dequantized-hf
qwen-qwen2.5-coder-14b-instruct-quip-4bit-ldlq-magicoder-dequantized-hf
```

Relevant eval profile:

```text
eval/profiles/qwen25_coder_14b_instruct_quip.sh
```

Known reproducibility notes:

- The original QuIP repo does not include a Qwen2.5-Coder path.  Use the local
  `qwen.py` adapter.
- The CUDA extension is optional for the current LDLQ path.  Logs may print
  `CUDA extension not installed`; this does not block the current baseline.
- Fresh Qwen2 loading can fail with a CPU/CUDA mismatch in rotary embeddings:
  `Expected all tensors to be on the same device`.  The local adapter moves
  `model.model.rotary_emb` to the active device during capture and restores it.
- QuIP outputs here are dense dequantized HF checkpoints.  This is deliberate:
  it gives a stable apples-to-apples accuracy evaluation path, but disk size and
  runtime memory are fp16-like.  Report effective BPW using the accounting above.

## Baseline Status and Next Method Step

The current Qwen2.5-Coder-14B-Instruct baseline summary is:

```text
/data/vlm/jlk/Quant/report/7_29/qwen25_coder_14b_instruct_quant_baselines_summary.md
```

The baseline phase is now considered complete enough for method development.
The key observations are:

- 4bit / roughly 5 BPW methods are near FP16: AWQ, GPTAQ, VPTQ, AQLM, and GPTQ
  are all usable.
- AQLM-2 and VPTQ-2 are the strongest usable low-bit baselines near 3.7 BPW.
- Direct 1bit or weak 2bit methods collapse on code generation: AQLM-1,
  VPTQ v8-k256, GPTQ-2, GPTAQ-2, and QuIP-2 are all far below FP16.
- SpQR W3 is a strong 4.19 BPW reference point, but current evaluation uses a
  dense dequantized checkpoint and formula BPW.

The baseline phase should now stay closed unless a missing reviewer-critical
method appears.  The active method-development path is AQLM mixed quantization:

- AQLM 1bit collapses directly at `2.5853 BPW / 11.84%`.
- AQLM 2bit is the strongest low-bit baseline at `3.6699 BPW / 75.39%`.
- Layer-level mixed AQLM recovers substantially: restoring the `16-44` window
  from 1bit to 2bit reaches `3.2406 BPW / 62.31%`.
- Module-level mixed AQLM is better than whole-window restore.  The current best
  Qwen2.5-Coder-14B-Instruct setting is:

```text
1bit base
20-40 all-linear -> 2bit
16-19,41-44 MLP+v_proj -> 2bit
BPW 3.1958 / Weighted Total 63.55%
```

The latest summaries are:

```text
/data/vlm/jlk/Quant/report/8_01
/data/vlm/jlk/Quant/report/8_03
```

The two same-BPW placement controls in the 8_03 module combo report fall to
`31.88%` and `24.61%`, so the gain is not explained by 2bit budget alone.  The
next quantization work should move from whole-module replacement to
group/channel-level selection inside the sensitive layer/module region.  Start
with an oracle prototype using the existing AQLM 1bit base and 2bit donor, then
turn it into a real PTQ method only if the fine-grained oracle improves the
`BPW < 3.2` frontier.

## Fine-Grained AQLM Prototype

The `fine-grained-mixed` branch adds a first oracle prototype for output-channel
group selection.  It does not retrain AQLM codebooks and does not yet define a
compressed storage format.  At evaluation time it loads the AQLM 1bit base and
uses selected output-channel groups from the AQLM 2bit donor.

Score candidate groups on Magicoder calibration activations:

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source /data/vlm/jlk/switch-cuda.sh 12.6
source .venv/bin/activate

CUDA_VISIBLE_DEVICES=2 python quant/aqlm_group_mixed/score_groups.py \
  --base quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --calibration quant/cache/aqlm/magicoder-qwen25-coder-14b-1024x4096.pth \
  --output quant/cache/aqlm_group_scores/qwen25-coder-14b-module-frontier-g128-s4-t512.json \
  --preset module_frontier \
  --group-size 128 \
  --num-samples 4 \
  --tokens-per-sample 512
```

Build top-score, random, or low-score plans:

```bash
python quant/aqlm_group_mixed/make_plan.py \
  --scores quant/cache/aqlm_group_scores/qwen25-coder-14b-module-frontier-g128-s4-t512.json \
  --output quant/cache/aqlm_group_plans/qwen25-coder-14b-module-frontier-g128-top512.json \
  --strategy top \
  --num-groups 512

python quant/aqlm_group_mixed/make_plan.py \
  --scores quant/cache/aqlm_group_scores/qwen25-coder-14b-module-frontier-g128-s4-t512.json \
  --output quant/cache/aqlm_group_plans/qwen25-coder-14b-module-frontier-g128-random512.json \
  --strategy random \
  --num-groups 512 \
  --seed 0
```

The default `global` selection spends the whole budget on the highest scoring
groups across all modules.  If this over-concentrates the selected groups, use
coverage-aware per-module selection.  It keeps the same total group budget but
allocates quotas proportionally to each module before selecting top or random
groups within that module:

```bash
python quant/aqlm_group_mixed/make_plan.py \
  --scores quant/cache/aqlm_group_scores/qwen25-coder-14b-module-frontier-g128-s32-t1024.json \
  --output quant/cache/aqlm_group_plans/qwen25-coder-14b-module-frontier-per-module-top-g128-n8192.json \
  --strategy top \
  --selection-scope per-module \
  --num-groups 8192

python quant/aqlm_group_mixed/make_plan.py \
  --scores quant/cache/aqlm_group_scores/qwen25-coder-14b-module-frontier-g128-s32-t1024.json \
  --output quant/cache/aqlm_group_plans/qwen25-coder-14b-module-frontier-per-module-random-g128-n8192.json \
  --strategy random \
  --selection-scope per-module \
  --num-groups 8192 \
  --seed 0
```

Use the plan in an eval profile with `mixed-aqlm-group:`:

```text
mixed-aqlm-group:base=<1bit_hf>;donor=<2bit_hf>;plan=<plan_json>;tokenizer=<1bit_hf>
```

The profile can be generated from one or more plans:

```bash
python quant/aqlm_group_mixed/make_profile.py \
  --base-dir quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor-dir quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --profile-name qwen25_coder_14b_instruct_aqlm_group_mixed \
  --run-prefix qwen25-coder-14b-instruct-aqlm-group-mixed \
  --plan quant/cache/aqlm_group_plans/qwen25-coder-14b-module-frontier-g128-top512.json \
  --plan quant/cache/aqlm_group_plans/qwen25-coder-14b-module-frontier-g128-random512.json \
  --output eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_group_mixed.sh
```

This path is deliberately an oracle/proxy.  Runtime memory can be higher than
the final intended BPW because selected donor modules are kept alive for group
replacement.  The scientific question is whether score-selected groups beat
same-budget random/low-score controls before implementing a real packed mixed
storage format.

The first `donor_output - base_output` group score is an exploration tool, not
the final code-sensitivity criterion.  In the 2026-08-08 Qwen2.5-Coder-14B run,
global top selection over-concentrated groups, coverage-aware per-module
selection improved stability, and high-budget random could match or exceed top.
This indicates that raw quantization/output-delta importance does not reliably
predict downstream code sensitivity.  The useful direction is to start from a
stronger high-BPW mixed configuration and use finer-grained selection to reduce
BPW while preserving accuracy, then replace this oracle with a task/code-aware
scorer or classifier.

## Evaluation Commands

Run all currently configured local Qwen2.5-Coder-14B baselines:

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source /data/vlm/jlk/switch-cuda.sh 12.6
source .venv/bin/activate

CUDA_VISIBLE_DEVICES=2 \
MODEL_PROFILE=eval/profiles/qwen25_coder_14b_instruct_gptaq_magicoder.sh \
bash eval/batch/run_4data.sh 2>&1 | tee eval/logs/batch/qwen25_coder_14b_instruct_gptaq_magicoder.log

CUDA_VISIBLE_DEVICES=2 \
MODEL_PROFILE=eval/profiles/qwen25_coder_14b_instruct_vptq.sh \
bash eval/batch/run_4data.sh 2>&1 | tee eval/logs/batch/qwen25_coder_14b_instruct_vptq.log

CUDA_VISIBLE_DEVICES=2 \
MODEL_PROFILE=eval/profiles/qwen25_coder_14b_instruct_aqlm.sh \
bash eval/batch/run_4data.sh 2>&1 | tee eval/logs/batch/qwen25_coder_14b_instruct_aqlm.log

CUDA_VISIBLE_DEVICES=2 \
MODEL_PROFILE=eval/profiles/qwen25_coder_14b_instruct_awq.sh \
bash eval/batch/run_4data.sh 2>&1 | tee eval/logs/batch/qwen25_coder_14b_instruct_awq.log

CUDA_VISIBLE_DEVICES=2 \
MODEL_PROFILE=eval/profiles/qwen25_coder_14b_instruct_spqr.sh \
bash eval/batch/run_4data.sh 2>&1 | tee eval/logs/batch/qwen25_coder_14b_instruct_spqr.log

CUDA_VISIBLE_DEVICES=2 \
MODEL_PROFILE=eval/profiles/qwen25_coder_14b_instruct_quip.sh \
bash eval/batch/run_4data.sh 2>&1 | tee eval/logs/batch/qwen25_coder_14b_instruct_quip.log
```

For smoke tests, add `RUN_FILTER` and use `eval/batch/smoke_humaneval.sh`.

## Common Environment Pitfalls

- Do not mix quantization environments.  Use CodeSensiQuant `.venv` for
  evaluation and local GPTQ/GPTAQ; use separate conda envs for VPTQ algorithm,
  AQLM, AWQ, and QuIP.
- CUDA 12.6 can run PyTorch wheels built for cu121 in these envs, but extension
  builds may print minor-version warnings.  Treat warnings as acceptable only
  after import and smoke evaluation pass.
- Hugging Face requests may still issue HEAD/metadata calls even when model
  shards are cached.  If a dead proxy like `127.0.0.1:7891` is exported, unset
  proxy variables before running offline-ish jobs.
- If `Fetching files` appears while files are cached, it is often checking HF
  metadata, not necessarily downloading large tensors.  Use a valid
  `HF_ENDPOINT`/`HF_HOME` and avoid broken proxy env vars.

# Causal Calibration Selector

This selector adapts to a target model without HumanEval, MBPP, or other task-correctness labels.
It estimates whether moving each base module toward its donor output reduces divergence from the
original high-precision teacher:

```text
gain(module) = - <d KL(teacher || base) / d module_output,
                  donor_output - base_output>
rank(sample, module) = percentile_rank(gain(sample, module))
score(module) = mean_sample(rank(sample, module))
utility(module) = score(module) / module_cost
```

The per-sample rank makes every calibration prompt contribute equal weight even when a collapsed
low-bit trajectory creates extreme gradient scales. Raw gains remain in the artifact for diagnosis
and ablation. The calibration corpus conditions the signal on code, while the teacher KL keeps the
procedure label-free with respect to downstream task execution.

## 1. Collect target-model causal scores

Start with a small smoke collection before the formal run:

```bash
CUDA_VISIBLE_DEVICES=0 python -m analyse.causal_calibration_selector.collect \
  --teacher /data/vlm/.cache/huggingface/hub/models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/8afb486c1db24fe5011ec46dfbe5b5dccdb575c2 \
  --base quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --calibration quant/cache/aqlm/magicoder-llama3-8b-instruct-1024x4096.pth \
  --num-samples 1 \
  --tokens-per-sample 64 \
  --dtype auto \
  --output analyse/causal_calibration_selector/cache/llama3-8b-magicoder-smoke-s1-t64.json \
  --overwrite
```

After the smoke run succeeds, use `--num-samples 16 --tokens-per-sample 256` for the first formal
experiment. The output records per-module gain standard deviation, standard error, and positive
fraction across samples. Increase sample count only if the ranking is dominated by high-variance
modules or many selected modules have a positive fraction near 0.5. `--sample-offset` can collect
an independent calibration slice when a second stability check is needed.

The collector uses per-sample dynamic backward loss scaling. It starts at `1.0`, retries only
overflowing samples at progressively smaller scales, and rescales every directional derivative
before aggregation. This prevents FP16 overflow without forcing normal samples into underflow and
does not change the theoretical module gain or ranking.

```bash
mkdir -p analyse/causal_calibration_selector/{cache,logs,reports,plans}

CUDA_VISIBLE_DEVICES=0 python -m analyse.causal_calibration_selector.collect \
  --teacher /data/vlm/.cache/huggingface/hub/models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/8afb486c1db24fe5011ec46dfbe5b5dccdb575c2 \
  --base quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --calibration quant/cache/aqlm/magicoder-llama3-8b-instruct-1024x4096.pth \
  --num-samples 16 \
  --tokens-per-sample 256 \
  --dtype auto \
  --output analyse/causal_calibration_selector/cache/llama3-8b-magicoder-s16-t256.json \
  --overwrite \
  2>&1 | tee analyse/causal_calibration_selector/logs/llama3-8b-magicoder-s16-t256.log
```

Inspect ranking stability before generating the evaluation profile:

```bash
python -m analyse.causal_calibration_selector.report \
  --scores analyse/causal_calibration_selector/cache/llama3-8b-magicoder-s16-t256.json \
  --table analyse/calibration_selector/tables/llama3_8b_instruct_aqlm_calibration_selector_inference.jsonl \
  --cost-power 1.0 \
  --output analyse/causal_calibration_selector/reports/llama3-8b-magicoder-s16-t256.md
```

The report uses `causal_rank_score` by default and includes independent split-half Spearman and
Top-K overlap. Do not generate a formal profile when split-half stability is poor. Use
`--score-field predicted_kl_gain` only for the raw-mean ablation.

## 2. Generate the fixed-budget profile

```bash
python -m analyse.causal_calibration_selector.select \
  --table analyse/calibration_selector/tables/llama3_8b_instruct_aqlm_calibration_selector_inference.jsonl \
  --scores analyse/causal_calibration_selector/cache/llama3-8b-magicoder-s16-t256.json \
  --base-dir quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor-dir quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --target-bpw 3.8760542572500283 \
  --cost-power 1.0 \
  --score-field causal_rank_score \
  --profile-name llama3_8b_instruct_aqlm_causal_calibration_selector \
  --run-prefix llama3-8b-instruct-aqlm-causal-calibration-selector \
  --output-profile eval/profiles/sensitivity/llama3_8b_instruct_aqlm_causal_calibration_selector.sh \
  --output-plan analyse/causal_calibration_selector/plans/llama3_8b_instruct_aqlm_causal_calibration_selector.json
```


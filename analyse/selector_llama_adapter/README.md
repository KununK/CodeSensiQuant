# Selector Llama Adapter

This adapter tests cross-model selector transfer without using Llama task labels.

Training labels come only from the existing Qwen2.5-Coder-14B table. The adapter removes fixed
Qwen core/edge buckets and converts calibration signals to model-relative global and module-role
percentiles/robust z-scores. Llama contributes only its unlabeled 1-bit/2-bit module drift table.

## Train

```bash
python -m analyse.selector_llama_adapter.train \
  --table analyse/calibration_selector/tables/qwen25_coder_14b_instruct_aqlm_calibration_selector_ablation_train_s32_t1024.jsonl \
  --output analyse/selector_llama_adapter/models/selector_llama_adapter_logreg_v1.json \
  --report analyse/selector_llama_adapter/reports/selector_llama_adapter_logreg_v1.md
```

## Generate the Llama profile

```bash
python -m analyse.selector_llama_adapter.select \
  --table analyse/calibration_selector/tables/llama3_8b_instruct_aqlm_calibration_selector_inference.jsonl \
  --model analyse/selector_llama_adapter/models/selector_llama_adapter_logreg_v1.json \
  --base-dir quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor-dir quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --target-bpw 3.5915080283971195 \
  --target-bpw 3.8760542572500283 \
  --profile-name llama3_8b_instruct_aqlm_selector_llama_adapter \
  --run-prefix llama3-8b-instruct-aqlm-selector-llama-adapter \
  --output-profile eval/profiles/sensitivity/llama3_8b_instruct_aqlm_selector_llama_adapter.sh \
  --output-plan analyse/selector_llama_adapter/plans/llama3_8b_instruct_aqlm_selector_llama_adapter.json
```

## Pairwise ranker v2

Ranker v2 converts the nested Qwen budget labels into an ordinal module priority and trains with
a pairwise ranking loss. It emits raw rank scores, so inference does not pass scores through a
saturating sigmoid or divide by module cost a second time. Llama still contributes only unlabeled
drift features.

```bash
python -m analyse.selector_llama_adapter.train_ranker_v2 \
  --table analyse/calibration_selector/tables/qwen25_coder_14b_instruct_aqlm_calibration_selector_ablation_train_s32_t1024.jsonl \
  --output analyse/selector_llama_adapter/models/selector_llama_adapter_ranker_v2.json \
  --report analyse/selector_llama_adapter/reports/selector_llama_adapter_ranker_v2.md

python -m analyse.selector_llama_adapter.select_ranker_v2 \
  --table analyse/calibration_selector/tables/llama3_8b_instruct_aqlm_calibration_selector_inference.jsonl \
  --model analyse/selector_llama_adapter/models/selector_llama_adapter_ranker_v2.json \
  --base-dir quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor-dir quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --target-bpw 3.8760542572500283 \
  --profile-name llama3_8b_instruct_aqlm_selector_llama_adapter_ranker_v2 \
  --run-prefix llama3-8b-instruct-aqlm-selector-llama-adapter-ranker-v2 \
  --output-profile eval/profiles/sensitivity/llama3_8b_instruct_aqlm_selector_llama_adapter_ranker_v2.sh \
  --output-plan analyse/selector_llama_adapter/plans/llama3_8b_instruct_aqlm_selector_llama_adapter_ranker_v2.json
```


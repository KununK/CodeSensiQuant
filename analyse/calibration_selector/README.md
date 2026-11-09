# Calibration Selector

这个目录用于把 selector 从“复刻已发现的结构/ranker 规则”推进到“用少量未标注代码校准样本预测模块敏感性”。

当前实现是一个 module-level 原型：

- 用 AQLM 1bit 作为 base，AQLM 2bit 作为 donor；
- 对 Magicoder calibration tokens 前向，hook 每个 Qwen linear module；
- 记录 activation statistics 和 base-vs-donor module output drift；
- 把这些 `calib_*` 特征拼到现有 oracle module 标签上；
- 继续复用 `learnable_selector` 的 logistic selector 和 profile 生成脚本。

这不是最终量化格式，也不是 group/channel selector；它的作用是快速验证“低成本 calibration signal 是否能替代手工/ranker 规则”。

## 特征定义

正式的 `calibration` feature group 只包含行为特征，不包含 bookkeeping：

- `calib_input_*`：模块输入激活的幅值、RMS、max、outlier 比例；
- `calib_base_output_*`：1bit base 模块输出统计；
- `calib_donor_output_*`：2bit donor 模块输出统计；
- `calib_delta_*`：donor 输出和 base 输出之间的差异，包括绝对差、RMS、MSE、相对 MSE、cosine。

`calib_calls`、`calib_elem_count`、`calib_token_count` 只记录 hook 调用次数和统计规模，属于 bookkeeping/meta feature。主方法默认排除它们；如果需要验证它们是否影响结果，使用 `calibration_with_meta` 做 sanity 对照。

## 1. 收集模块校准特征

先用较小样本 smoke，确认链路正常：

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source /data/vlm/jlk/switch-cuda.sh 12.6
source .venv/bin/activate
mkdir -p analyse/calibration_selector/cache analyse/calibration_selector/logs

CUDA_VISIBLE_DEVICES=2 python analyse/calibration_selector/collect_module_features.py \
  --base quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --calibration quant/cache/aqlm/magicoder-qwen25-coder-14b-1024x4096.pth \
  --output analyse/calibration_selector/cache/qwen25-coder-14b-aqlm1-to-aqlm2-magicoder-s4-t256.json \
  --num-samples 4 \
  --tokens-per-sample 256 \
  --dtype auto \
  --overwrite
```

正式版本使用 `s32-t1024`：32 条 calibration sequence，每条取 1024 tokens，总计约 32768 tokens。这个规模只影响特征收集阶段，不会增加后续训练、生成 profile 或评测耗时。

```bash
mkdir -p analyse/calibration_selector/cache analyse/calibration_selector/logs

CUDA_VISIBLE_DEVICES=2 python analyse/calibration_selector/collect_module_features.py \
  --base quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --calibration quant/cache/aqlm/magicoder-qwen25-coder-14b-1024x4096.pth \
  --output analyse/calibration_selector/cache/qwen25-coder-14b-aqlm1-to-aqlm2-magicoder-s32-t1024.json \
  --num-samples 32 \
  --tokens-per-sample 1024 \
  --dtype auto \
  --overwrite \
  2>&1 | tee analyse/calibration_selector/logs/qwen25-coder-14b-aqlm1-to-aqlm2-magicoder-s32-t1024.log
```

## 2. 生成训练表

```bash
python analyse/calibration_selector/build_training_table.py \
  --oracle-plan analyse/sensitivity_selector/plans/qwen25_coder_14b_instruct_aqlm_selector.json \
  --calibration-features analyse/calibration_selector/cache/qwen25-coder-14b-aqlm1-to-aqlm2-magicoder-s32-t1024.json \
  --output analyse/calibration_selector/tables/qwen25_coder_14b_instruct_aqlm_calibration_selector_train_s32_t1024.jsonl \
  --overwrite
```

每一行仍是 `(target_bpw, layer, module)`。标签来自现有 code-sensitive oracle selector 是否把该模块从 1bit 恢复到 2bit；特征由结构/预算特征和 `calib_*` 校准特征组成。

## 3. 训练 calibration selector

```bash
python analyse/learnable_selector/train_learnable_selector.py \
  --table analyse/calibration_selector/tables/qwen25_coder_14b_instruct_aqlm_calibration_selector_train_s32_t1024.jsonl \
  --output analyse/calibration_selector/models/qwen25_coder_14b_instruct_aqlm_calibration_selector_s32_t1024_logreg.json \
  --report analyse/calibration_selector/reports/qwen25_coder_14b_instruct_aqlm_calibration_selector_s32_t1024_logreg.md \
  --feature-group budget_cost \
  --feature-group structure \
  --feature-group calibration \
  --epochs 1000 \
  --lr 0.05
```

## 4. 生成 profile

```bash
python analyse/learnable_selector/select_aqlm_learnable.py \
  --table analyse/calibration_selector/tables/qwen25_coder_14b_instruct_aqlm_calibration_selector_train_s32_t1024.jsonl \
  --model analyse/calibration_selector/models/qwen25_coder_14b_instruct_aqlm_calibration_selector_s32_t1024_logreg.json \
  --base-dir quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor-dir quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --target-bpw 2.60 \
  --target-bpw 3.20 \
  --target-bpw 3.30 \
  --target-bpw 3.48 \
  --profile-name qwen25_coder_14b_instruct_aqlm_calibration_selector \
  --run-prefix qwen25-coder-14b-instruct-aqlm-calibration-selector \
  --output-profile eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_calibration_selector.sh \
  --output-plan analyse/calibration_selector/plans/qwen25_coder_14b_instruct_aqlm_calibration_selector_s32_t1024.json
```

## 5. 评测和 BPW

```bash
CUDA_VISIBLE_DEVICES=2 \
MODEL_PROFILE=eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_calibration_selector.sh \
bash eval/batch/run_4data.sh 2>&1 | tee eval/logs/batch/qwen25_coder_14b_instruct_aqlm_calibration_selector.log
```

```bash
CUDA_VISIBLE_DEVICES=1 python eval/utils/model_size_report.py \
  --profile eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_calibration_selector.sh \
  --output eval/outputs/model_size/qwen25_coder_14b_instruct_aqlm_calibration_selector.csv \
  --json-output eval/outputs/model_size/qwen25_coder_14b_instruct_aqlm_calibration_selector.json \
  --measure-runtime-load
```

## 当前判断标准

优先看它是否能接近 `structure_ranker` / hand oracle：

- target 3.20：目标接近 63.5 WT；
- target 3.30：目标接近 69.5 WT；
- target 3.48：目标接近 75 WT。

如果 calibration selector 接近这些结果，就说明少量代码校准样本足以预测模块级代码敏感分配；下一步再考虑把粒度下探到 group/channel，或接入自己的 residual/VQ 量化方法。

已完成的 `s32-t1024` 4-data 结果：

| 目标档位 | BPW | Weighted Total | 判断 |
|---|---:|---:|---|
| target 2.60 | 2.5997 | 16.20 | 明显强于 AQLM 1bit 的 11.84 |
| target 3.20 | 3.1993 | 62.82 | 低于 hand oracle 63.55，但高于简单 baseline |
| target 3.30 | 3.2997 | 68.85 | 基本接近 hand oracle 68.95 |
| target 3.48 | 3.4796 | 74.97 | 几乎追平 hand oracle 75.08 和 AQLM 2bit 75.39，同时 BPW 更低 |

因此 calibration selector 的当前定位是：用少量未标注代码 calibration prompts 预测 module-level code-sensitive allocation，而不是继续依赖完整 HumanEval/MBPP 测试来手工挑组合。

## 6. Calibration Feature Ablation

这组实验用于回答 calibration signal 是否真的提供信息，以及 bookkeeping/meta feature 是否污染结果。先生成一份包含 oracle、ranker、baseline、probe 和 calibration 的完整训练表：

```bash
python analyse/learnable_selector/build_training_table.py \
  --oracle-plan analyse/sensitivity_selector/plans/qwen25_coder_14b_instruct_aqlm_selector.json \
  --ranker-plan analyse/sensitivity_selector/plans/qwen25_coder_14b_instruct_aqlm_ranker.json \
  --baseline-plan analyse/sensitivity_selector/plans/qwen25_coder_14b_instruct_aqlm_baseline_selectors.json \
  --probe-metrics 'analyse/code_probe/reports/*metrics.json' \
  --calibration-features analyse/calibration_selector/cache/qwen25-coder-14b-aqlm1-to-aqlm2-magicoder-s32-t1024.json \
  --output analyse/calibration_selector/tables/qwen25_coder_14b_instruct_aqlm_calibration_selector_ablation_train_s32_t1024.jsonl \
  --overwrite
```

生成 ablation profile：

```bash
python analyse/learnable_selector/run_feature_ablation.py \
  --table analyse/calibration_selector/tables/qwen25_coder_14b_instruct_aqlm_calibration_selector_ablation_train_s32_t1024.jsonl \
  --base-dir quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor-dir quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --target-bpw 2.60 \
  --target-bpw 3.20 \
  --target-bpw 3.30 \
  --target-bpw 3.48 \
  --variant structure_only \
  --variant calibration_only \
  --variant structure_calibration \
  --variant structure_calib_activation \
  --variant structure_calib_delta \
  --variant structure_ranker_calibration \
  --variant structure_calibration_with_meta \
  --profile-name qwen25_coder_14b_instruct_aqlm_calibration_selector_ablation \
  --run-prefix qwen25-coder-14b-instruct-aqlm-calibration-selector-ablation \
  --output-profile eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_calibration_selector_ablation.sh \
  --output-plan analyse/calibration_selector/plans/qwen25_coder_14b_instruct_aqlm_calibration_selector_ablation_s32_t1024.json \
  --model-dir analyse/calibration_selector/models/feature_ablation \
  --report-dir analyse/calibration_selector/reports/feature_ablation \
  --summary analyse/calibration_selector/reports/qwen25_coder_14b_instruct_aqlm_calibration_selector_ablation_s32_t1024.md \
  --epochs 300 \
  --lr 0.05 \
  --skip-heldout \
  --torch-threads 1
```

生成的 profile 共 28 个 run：7 个 feature variant x 4 个 target BPW。

```bash
CUDA_VISIBLE_DEVICES=2 \
MODEL_PROFILE=eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_calibration_selector_ablation.sh \
bash eval/batch/run_4data.sh 2>&1 | tee eval/logs/batch/qwen25_coder_14b_instruct_aqlm_calibration_selector_ablation.log
```

```bash
CUDA_VISIBLE_DEVICES=1 python eval/utils/model_size_report.py \
  --profile eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_calibration_selector_ablation.sh \
  --output eval/outputs/model_size/qwen25_coder_14b_instruct_aqlm_calibration_selector_ablation.csv \
  --json-output eval/outputs/model_size/qwen25_coder_14b_instruct_aqlm_calibration_selector_ablation.json \
  --measure-runtime-load
```

主要比较：

- `structure_only` vs `structure_calibration`：校准行为特征是否带来增益；
- `calibration_only`：不依赖手工 core/edge 结构时，校准信号本身是否可用；
- `structure_calib_activation` vs `structure_calib_delta`：activation magnitude 和 1bit/2bit drift 哪个更有用；
- `structure_calibration` vs `structure_calibration_with_meta`：`calib_calls/elem_count/token_count` 是否影响结果；
- `structure_ranker_calibration`：校准信号是否能补强已有连续预算 ranker。

已完成的 4-data ablation 结果：

| Target BPW | 最好 variant | BPW | Weighted Total | 结论 |
|---|---|---:|---:|---|
| 2.60 | `structure_calib_delta` / `structure_only` | 2.5997 | 16.20 | 极低预算下主要仍由结构先验决定 |
| 3.20 | `structure_calibration` | 3.1997 | 63.97 | calibration 相比 `structure_only` 提升 2.60 WT |
| 3.30 | `structure_ranker_calibration` | 3.2997 | 69.57 | ranker 和 calibration 组合最强 |
| 3.48 | `structure_ranker_calibration` | 3.4794 | 74.87 | 接近 AQLM 2bit，同时 BPW 低约 0.19 |

核心结论：

- clean calibration feature 是有效的，尤其在 3.20 和 3.48 档明显优于 `structure_only`；
- `calibration_only` 在 3.48 档达到 74.77 WT，说明校准行为特征本身有强信号，不只是复刻 core/edge 结构；
- `structure_calibration_with_meta` 和 `structure_calibration` 大多相同，只有 3.30 档高 0.62 WT；正式方法仍应排除 `calib_calls/elem_count/token_count` 这类 bookkeeping feature；
- activation-only 和 delta-only 都不稳定，正式方法优先使用 clean `calibration` 全量行为特征；
- Qwen14B 上已经不建议继续堆 selector ablation，下一步应做跨模型验证。

## 7. 无 oracle label 的 inference table

训练阶段的 table 需要 `selected` 标签，标签来自现有 oracle selector，用来训练 logistic selector。

跨模型推理阶段不应该需要 oracle label。目标模型只需要：

- base checkpoint，例如 AQLM 1bit；
- donor checkpoint，例如 AQLM 2bit；
- 少量未标注 code calibration prompts；
- 目标 BPW。

所谓“无 oracle label 的 calibration selector inference table”，就是为目标模型生成同样 schema 的 `(target_bpw, layer, module)` 表，但 `selected` 只放占位值，不再来自 hand oracle。它保留 selector 推理需要的字段：

- layer/module 结构特征；
- module cost / delta bytes；
- `calib_*` 行为特征；
- target BPW / budget 特征。

随后直接加载已经训练好的 selector model，对每个 layer/module 打分，再按目标 BPW 贪心选择需要从 base 恢复到 donor 的模块。这样跨模型时只需要一次低成本 calibration feature collection，不需要先跑完整 4-data 搜索 oracle 组合。

## 8. Llama 3 8B 跨模型验证

跨模型验证固定使用不含 bookkeeping feature 的 selector：

```text
analyse/calibration_selector/models/feature_ablation/structure_calibration.json
```

该模型只使用归一化结构特征、预算/成本特征和 calibration behavior。32 层 Llama 的结构位置会映射到训练时的 48 层参考坐标；selector 的 BPW 条件也按 1-bit 到 2-bit 的预算比例映射，因此不会把 Qwen 14B 的绝对模型尺寸直接作为 Llama 输入。

### 8.1 FP16 smoke test

```bash
CUDA_VISIBLE_DEVICES=0 \
LIMIT=16 \
FORCE_RERUN=1 \
MODEL_PROFILE=eval/profiles/llama3_8b_instruct.sh \
bash eval/batch/run_4data.sh \
  2>&1 | tee eval/logs/batch/llama3_8b_instruct_fp16_smoke.log
```

### 8.2 生成 Llama calibration tokens

```bash
LLAMA3_MODEL=/data/vlm/.cache/huggingface/hub/models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/8afb486c1db24fe5011ec46dfbe5b5dccdb575c2

python quant/make_aqlm_calibration.py \
  --config quant/gptq_llama3_8b_instruct_magicoder.yaml \
  --model "${LLAMA3_MODEL}" \
  --output quant/cache/aqlm/magicoder-llama3-8b-instruct-1024x4096.pth \
  --num-samples 1024 \
  --model-seqlen 4096 \
  --source-samples 8192 \
  --seed 0 \
  --overwrite
```

### 8.3 标准 1-bit 与 2-bit checkpoint

以下命令在 AQLM 量化环境运行，超参数与 Qwen 主实验保持一致，只替换 source model 和 calibration tokens：

```bash
cd /data/vlm/jlk/Quant/AQLM
source /data/vlm/jlk/switch-cuda.sh 12.6
conda activate /data/vlm/jlk/conda_envs/aqlm

LLAMA3_MODEL=/data/vlm/.cache/huggingface/hub/models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/8afb486c1db24fe5011ec46dfbe5b5dccdb575c2
CALIBRATION=/data/vlm/jlk/Quant/CodeSensiQuant/quant/cache/aqlm/magicoder-llama3-8b-instruct-1024x4096.pth
OUTPUT_ROOT=/data/vlm/jlk/Quant/CodeSensiQuant/quant/outputs/aqlm

CUDA_VISIBLE_DEVICES=0 python main.py "${LLAMA3_MODEL}" "${CALIBRATION}" \
  --save "${OUTPUT_ROOT}/meta-llama-3-8b-instruct-aqlm-1bit-1x8-magicoder" \
  --num_codebooks=1 \
  --nbits_per_codebook=8 \
  --in_group_size=8 \
  --nsamples=1024 \
  --val_size=0 \
  --model_seqlen=4096 \
  --relative_mse_tolerance=.05 \
  --finetune_batch_size=4 \
  --finetune_max_epochs=1 \
  --finetune_early_stop=1 \
  --finetune_keep_best \
  --local_batch_size=1 \
  --offload_activations \
  --attn_implementation=eager \
  --dtype=bfloat16 \
  --resume \
  --skip_eval

CUDA_VISIBLE_DEVICES=1 python main.py "${LLAMA3_MODEL}" "${CALIBRATION}" \
  --save "${OUTPUT_ROOT}/meta-llama-3-8b-instruct-aqlm-2bit-1x16-magicoder" \
  --num_codebooks=1 \
  --nbits_per_codebook=16 \
  --in_group_size=8 \
  --nsamples=1024 \
  --val_size=0 \
  --model_seqlen=4096 \
  --relative_mse_tolerance=.05 \
  --finetune_batch_size=4 \
  --finetune_max_epochs=1 \
  --finetune_early_stop=1 \
  --finetune_keep_best \
  --local_batch_size=1 \
  --offload_activations \
  --attn_implementation=eager \
  --dtype=bfloat16 \
  --resume \
  --skip_eval
```

转换为 Transformers/AQLM 推理 checkpoint：

```bash
python convert_to_hf.py \
  "${LLAMA3_MODEL}" \
  "${OUTPUT_ROOT}/meta-llama-3-8b-instruct-aqlm-1bit-1x8-magicoder" \
  "${OUTPUT_ROOT}/meta-llama-3-8b-instruct-aqlm-1bit-1x8-magicoder-hf" \
  --save_safetensors \
  --save_tokenizer

python convert_to_hf.py \
  "${LLAMA3_MODEL}" \
  "${OUTPUT_ROOT}/meta-llama-3-8b-instruct-aqlm-2bit-1x16-magicoder" \
  "${OUTPUT_ROOT}/meta-llama-3-8b-instruct-aqlm-2bit-1x16-magicoder-hf" \
  --save_safetensors \
  --save_tokenizer
```

### 8.4 收集 drift 并执行 frozen selector

回到 CodeSensiQuant 环境：

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source /data/vlm/jlk/switch-cuda.sh 12.6
source .venv/bin/activate

CUDA_VISIBLE_DEVICES=0 python analyse/calibration_selector/collect_module_features.py \
  --base quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --calibration quant/cache/aqlm/magicoder-llama3-8b-instruct-1024x4096.pth \
  --output analyse/calibration_selector/cache/llama3-8b-aqlm1-to-aqlm2-magicoder-s32-t1024.json \
  --num-samples 32 \
  --tokens-per-sample 1024 \
  --dtype auto \
  --overwrite \
  2>&1 | tee analyse/calibration_selector/logs/llama3-8b-aqlm1-to-aqlm2-magicoder-s32-t1024.log

python analyse/calibration_selector/build_inference_table.py \
  --base-dir quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor-dir quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --calibration-features analyse/calibration_selector/cache/llama3-8b-aqlm1-to-aqlm2-magicoder-s32-t1024.json \
  --selector-target-bpw 3.20 \
  --selector-target-bpw 3.48 \
  --model-name Meta-Llama-3-8B-Instruct \
  --output analyse/calibration_selector/tables/llama3_8b_instruct_aqlm_calibration_selector_inference.jsonl \
  --overwrite

python analyse/learnable_selector/select_aqlm_learnable.py \
  --table analyse/calibration_selector/tables/llama3_8b_instruct_aqlm_calibration_selector_inference.jsonl \
  --model analyse/calibration_selector/models/feature_ablation/structure_calibration.json \
  --base-dir quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor-dir quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --profile-name llama3_8b_instruct_aqlm_calibration_selector_zero_shot \
  --run-prefix llama3-8b-instruct-aqlm-calibration-selector-zero-shot \
  --output-profile eval/profiles/sensitivity/llama3_8b_instruct_aqlm_calibration_selector_zero_shot.sh \
  --output-plan analyse/calibration_selector/plans/llama3_8b_instruct_aqlm_calibration_selector_zero_shot.json
```

这里没有 oracle label，也没有在 Llama 上重新训练 selector。`3.20/3.48` 是 Qwen selector 的预算条件锚点；脚本会按相同 1-bit 到 2-bit 预算比例自动换算为 Llama 的实际 target BPW。

### 8.5 随机对照与完整评测

随机对照直接读取 selector plan 中的 Llama 实际 BPW，确保预算一致：

```bash
python analyse/sensitivity_selector/select_aqlm_baselines.py \
  --base-dir quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor-dir quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --target-plan analyse/calibration_selector/plans/llama3_8b_instruct_aqlm_calibration_selector_zero_shot.json \
  --strategy random_modules \
  --random-seed 0 \
  --random-seed 1 \
  --random-seed 2 \
  --profile-name llama3_8b_instruct_aqlm_random_modules \
  --run-prefix llama3-8b-instruct-aqlm-random-modules \
  --output-profile eval/profiles/sensitivity/llama3_8b_instruct_aqlm_random_modules.sh \
  --output-plan analyse/calibration_selector/plans/llama3_8b_instruct_aqlm_random_modules.json

CUDA_VISIBLE_DEVICES=0 \
MODEL_PROFILE=eval/profiles/sensitivity/llama3_8b_instruct_aqlm_calibration_selector_zero_shot.sh \
bash eval/batch/run_4data.sh \
  2>&1 | tee eval/logs/batch/llama3_8b_instruct_aqlm_calibration_selector_zero_shot.log

CUDA_VISIBLE_DEVICES=1 \
MODEL_PROFILE=eval/profiles/sensitivity/llama3_8b_instruct_aqlm_random_modules.sh \
bash eval/batch/run_4data.sh \
  2>&1 | tee eval/logs/batch/llama3_8b_instruct_aqlm_random_modules.log
```

实际 BPW 统计：

```bash
CUDA_VISIBLE_DEVICES=0 python eval/utils/model_size_report.py \
  --profile eval/profiles/sensitivity/llama3_8b_instruct_aqlm_calibration_selector_zero_shot.sh \
  --output eval/outputs/model_size/llama3_8b_instruct_aqlm_calibration_selector_zero_shot.csv \
  --json-output eval/outputs/model_size/llama3_8b_instruct_aqlm_calibration_selector_zero_shot.json \
  --measure-runtime-load

CUDA_VISIBLE_DEVICES=1 python eval/utils/model_size_report.py \
  --profile eval/profiles/sensitivity/llama3_8b_instruct_aqlm_random_modules.sh \
  --output eval/outputs/model_size/llama3_8b_instruct_aqlm_random_modules.csv \
  --json-output eval/outputs/model_size/llama3_8b_instruct_aqlm_random_modules.json \
  --measure-runtime-load
```

## 9. Llama 3.1 Frozen Selector Transfer

`configs/llama31_8b_frozen_transfer.json` freezes the existing Llama-3 aligned
`logreg_rank` and `mlp_rank` artifacts. It uses only Llama-3.1 calibration drift,
not target-model 4data labels or retraining. Source budget anchors are 3.60 and
3.85; deployment budgets are mapped through the source/target checkpoint costs
and rounded to two decimals. Random controls use actual seeds 1, 2, and 3.

The source FP16 model is read from the user-downloaded HF snapshot. Quantized
HF checkpoints and the separately tokenized 1024x4096 calibration cache are
copied from the quantization server. Original per-layer quantization files stay
on that server. No source-model copy under `quant/outputs/source` is required.

```bash
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
python -m analyse.calibration_selector.collect_module_features \
  --base quant/outputs/aqlm/meta-llama-3.1-8b-instruct-aqlm-1bit-1x8-magicoder-formal-hf \
  --donor quant/outputs/aqlm/meta-llama-3.1-8b-instruct-aqlm-2bit-1x16-magicoder-formal-hf \
  --calibration quant/cache/aqlm/magicoder-llama31-8b-instruct-1024x4096.pth \
  --num-samples 32 --tokens-per-sample 1024 --dtype auto --device cuda:0 \
  --output analyse/calibration_selector/cache/llama31-8b-aqlm1-to-aqlm2-magicoder-s32-t1024.json

python -m analyse.calibration_selector.export_frozen \
  --config analyse/calibration_selector/configs/llama31_8b_frozen_transfer.json
```

Both commands refuse to overwrite existing outputs without an explicit
`--overwrite`. The generated profile includes FP16, 1-bit, 2-bit, four frozen
selector allocations, and six random allocations (13 configurations). It keeps
the existing Llama evaluation prompt protocol; no Qwen thinking option is passed.

```bash
export MODEL_PROFILE=eval/profiles/sensitivity/llama31_8b_instruct_aqlm_selector_transfer.sh
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 FORCE_RERUN=0 \
  bash eval/batch/run_4data.sh
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 FORCE_RERUN=0 \
  bash eval/batch/run_bigcodebench.sh
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 python eval/utils/model_size_report.py \
  --profile "${MODEL_PROFILE}" \
  --output eval/outputs/model_size/llama31_8b_instruct_aqlm_selector_transfer.csv \
  --json-output eval/outputs/model_size/llama31_8b_instruct_aqlm_selector_transfer.json \
  --local-files-only --measure-runtime-load
```

## 10. GPTQ Frozen Selector Transfer

`configs/qwen25_coder_14b_gptq_frozen_transfer.json` reuses the existing
Qwen2.5-Coder-14B Magicoder GPTQ INT2/INT4 checkpoints. Both source Qwen
selectors (legacy logistic and pipeline MLP+ranking loss) remain frozen.
Only same-input GPTQ module drift is newly collected; no task labels,
selector fitting, or GPTQ requantization is performed.

Deployment targets are **4.60 and 5.10 physical BPW**. The INT2/INT4 packed
tensor endpoints are 3.60717508/5.41018747 BPW. Equivalent upgrade fractions
condition the frozen selector at source-domain BPW 3.18270831/3.48349051.
Module costs remain native GPTQ costs in both feature inputs and allocation;
this is a frozen cross-quantizer test, not an assertion of identical features.
The allocator is the existing `score/sqrt(cost)` policy.

Costs include `qweight`, `qzeros`, `scales`, `g_idx`, biases and all remaining
model tensors, but exclude safetensors headers. The physical parameter-count
denominator is the exact dense architecture count, including attention biases.
Historical source-domain budget conditioning retains its original denominator.
Generated Triton/rotary buffers add roughly 12-22 KiB; the engineering audit
checks loaded tensor BPW, including these buffers, against the target.

`mixed-gptq:` now accepts the same grouped layer/module replacement fields
as `mixed-aqlm:`. All seven selected linears replace a complete block;
partial selections replace only the selected linears. Existing whole-layer
GPTQ specs retain their replacement behavior. A base-only spec
(`mixed-gptq:base=CHECKPOINT;backend=triton`) loads a uniform baseline without
loading any donor, so INT2, INT4 and every mixed run share the Triton backend.

Rebuild inputs and profiles, only when needed:

```bash
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
python -m analyse.calibration_selector.collect_module_features \
  --backend gptq --gptq-backend triton \
  --base quant/outputs/gptq/qwen-qwen2.5-coder-14b-instruct-gptq-int2-magicoder \
  --donor quant/outputs/gptq/qwen-qwen2.5-coder-14b-instruct-gptq-int4-magicoder \
  --calibration quant/cache/aqlm/magicoder-qwen25-coder-14b-1024x4096.pth \
  --num-samples 32 --tokens-per-sample 1024 --dtype auto --device cuda:0 \
  --output analyse/calibration_selector/cache/qwen25-coder-14b-gptq2-to-gptq4-magicoder-s32-t1024.json

python -m analyse.calibration_selector.export_gptq

CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
python -m analyse.calibration_selector.check_gptq_transfer
```

Collection and export refuse to overwrite without explicit `--overwrite`.
The engineering audit verifies all ten mixed bit maps and tensor costs,
all nonquantized base/donor tensors, explicit 2/4-bit dequantization, cached
decoding, and the public grouped-donor loader. It does not run task benchmarks.

The generated profile contains **13 configurations**: FP16, INT2, INT4,
two frozen selectors at two budgets, and random seeds 1/2/3 at both budgets.
Random sampling keeps the existing `random.Random(f"{seed}:{target:.6f}")`
rule and module enumeration order. No seeds are selected using test results.

Formal evaluations, launched manually:

```bash
export MODEL_PROFILE=eval/profiles/sensitivity/qwen25_coder_14b_instruct_gptq_selector_transfer.sh
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
FORCE_RERUN=0 LIMIT= RUN_FILTER= bash eval/batch/run_4data.sh \
  2>&1 | tee eval/logs/batch/qwen25_coder_14b_instruct_gptq_selector_transfer_4data.log

CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
FORCE_RERUN=0 LIMIT= RUN_FILTER= bash eval/batch/run_bigcodebench.sh \
  2>&1 | tee eval/logs/batch/qwen25_coder_14b_instruct_gptq_selector_transfer_bigcodebench.log

CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 python eval/utils/model_size_report.py \
  --profile "${MODEL_PROFILE}" \
  --output eval/outputs/model_size/qwen25_coder_14b_instruct_gptq_selector_transfer.csv \
  --json-output eval/outputs/model_size/qwen25_coder_14b_instruct_gptq_selector_transfer.json \
  --local-files-only --measure-runtime-load
```

`checkpoint_effective_bpw` measures packed checkpoint tensor bytes;
`runtime_loaded_tensor_storage_bpw` additionally measures registered runtime
buffers. Neither includes activations, KV cache or CUDA allocator reservations.

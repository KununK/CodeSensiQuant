# Learnable Selector

该目录把当前的手工 oracle selector、连续预算 ranker、baseline selector 和 hidden-state probe score 合并成第一版可学习 selector。

目标不是直接证明最终方法已经完成，而是把“代码敏感层/模块”从手工规则推进到可训练、可解释、可指定 BPW 的分配器。

## 文件

- `build_training_table.py`：生成统一 layer/module 级训练表。
- `train_learnable_selector.py`：训练第一版 logistic ranker。
- `select_aqlm_learnable.py`：给定目标 BPW，按模型分数生成 mixed-AQLM profile。
- `run_feature_ablation.py`：训练多组特征消融 selector，并生成统一 ablation profile。

## 1. 生成训练表

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source /data/vlm/jlk/switch-cuda.sh 12.6
source .venv/bin/activate

python analyse/learnable_selector/build_training_table.py \
  --oracle-plan analyse/sensitivity_selector/plans/qwen25_coder_14b_instruct_aqlm_selector.json \
  --ranker-plan analyse/sensitivity_selector/plans/qwen25_coder_14b_instruct_aqlm_ranker.json \
  --baseline-plan analyse/sensitivity_selector/plans/qwen25_coder_14b_instruct_aqlm_baseline_selectors.json \
  --probe-metrics 'analyse/code_probe/reports/qwen25-coder-14b-*-evalprompt-*.metrics.json' \
  --output analyse/learnable_selector/tables/qwen25_coder_14b_instruct_aqlm_learnable_selector_train.jsonl \
  --overwrite
```

每一行是一条 `(target_bpw, layer, module)` 样本，标签是当前 oracle selector 是否把该模块从 AQLM 1bit 恢复到 AQLM 2bit。

主要特征来源：

- layer/module 结构特征：层位置、core/edge、模块类型、参数量；
- ranker 特征：是否被连续预算 ranker 选中、ranker priority；
- baseline 特征：tail/window/MLP-first/random baseline 是否选中；
- probe 特征：hidden-state layer probe 的 low-bit / mid-bit AUC。
- calibration 特征：由 `analyse/calibration_selector/collect_module_features.py` 收集的 module-level activation statistics 和 base-vs-donor drift。普通 learnable selector 不默认使用它；需要使用 `calibration_selector/` 流程生成带 `calib_*` 字段的训练表。

## 2. 训练第一版 learnable selector

```bash
python analyse/learnable_selector/train_learnable_selector.py \
  --table analyse/learnable_selector/tables/qwen25_coder_14b_instruct_aqlm_learnable_selector_train.jsonl \
  --output analyse/learnable_selector/models/qwen25_coder_14b_instruct_aqlm_learnable_selector_logreg.json \
  --report analyse/learnable_selector/reports/qwen25_coder_14b_instruct_aqlm_learnable_selector_logreg.md \
  --epochs 1000 \
  --lr 0.05
```

第一版模型是线性 logistic ranker。它足够简单，方便判断特征是否真的有用；不要一开始就用复杂 MLP 掩盖信号问题。

## 3. 生成可评测 profile

```bash
python analyse/learnable_selector/select_aqlm_learnable.py \
  --table analyse/learnable_selector/tables/qwen25_coder_14b_instruct_aqlm_learnable_selector_train.jsonl \
  --model analyse/learnable_selector/models/qwen25_coder_14b_instruct_aqlm_learnable_selector_logreg.json \
  --base-dir quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor-dir quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --target-bpw 2.60 \
  --target-bpw 3.20 \
  --target-bpw 3.30 \
  --target-bpw 3.48 \
  --profile-name qwen25_coder_14b_instruct_aqlm_learnable_selector \
  --run-prefix qwen25-coder-14b-instruct-aqlm-learnable-selector \
  --output-profile eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_learnable_selector.sh \
  --output-plan analyse/learnable_selector/plans/qwen25_coder_14b_instruct_aqlm_learnable_selector.json
```

评测：

```bash
CUDA_VISIBLE_DEVICES=2 \
MODEL_PROFILE=eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_learnable_selector.sh \
bash eval/batch/run_4data.sh 2>&1 | tee eval/logs/batch/qwen25_coder_14b_instruct_aqlm_learnable_selector.log
```

计算 BPW：

```bash
CUDA_VISIBLE_DEVICES=2 python eval/utils/model_size_report.py \
  --profile eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_learnable_selector.sh \
  --output eval/outputs/model_size/qwen25_coder_14b_instruct_aqlm_learnable_selector.csv \
  --json-output eval/outputs/model_size/qwen25_coder_14b_instruct_aqlm_learnable_selector.json \
  --measure-runtime-load
```

## 4. Feature Ablation

feature ablation 用来回答一个关键问题：当前 learnable selector 的效果到底来自 layer/module 结构先验、连续预算 ranker、baseline 对照，还是 hidden-state probe 分数。

默认生成 6 组：

- `structure_only`：预算/成本 + layer/module 结构；
- `structure_baseline`：结构 + baseline selector 特征；
- `structure_ranker`：结构 + 连续预算 ranker 特征；
- `structure_probe`：结构 + hidden-state probe 特征；
- `structure_ranker_probe`：结构 + ranker + probe；
- `all_features`：全部特征。

重新生成 ablation 模型、plan 和 profile：

```bash
python analyse/learnable_selector/run_feature_ablation.py \
  --table analyse/learnable_selector/tables/qwen25_coder_14b_instruct_aqlm_learnable_selector_train.jsonl \
  --base-dir quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor-dir quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --target-bpw 2.60 \
  --target-bpw 3.20 \
  --target-bpw 3.30 \
  --target-bpw 3.48 \
  --profile-name qwen25_coder_14b_instruct_aqlm_learnable_selector_ablation \
  --run-prefix qwen25-coder-14b-instruct-aqlm-learnable-selector-ablation \
  --output-profile eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_learnable_selector_ablation.sh \
  --output-plan analyse/learnable_selector/plans/qwen25_coder_14b_instruct_aqlm_learnable_selector_ablation.json \
  --model-dir analyse/learnable_selector/models/feature_ablation \
  --report-dir analyse/learnable_selector/reports/feature_ablation \
  --summary analyse/learnable_selector/reports/qwen25_coder_14b_instruct_aqlm_learnable_selector_ablation.md \
  --epochs 1000 \
  --lr 0.05
```

当前生成的 summary：

```text
analyse/learnable_selector/reports/qwen25_coder_14b_instruct_aqlm_learnable_selector_ablation.md
```

评测 profile：

```bash
CUDA_VISIBLE_DEVICES=2 \
MODEL_PROFILE=eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_learnable_selector_ablation.sh \
bash eval/batch/run_4data.sh 2>&1 | tee eval/logs/batch/qwen25_coder_14b_instruct_aqlm_learnable_selector_ablation.log
```

这个 profile 默认有 24 条 run specs。探索阶段建议先用 `RUN_FILTER` 跑单组或单档位，例如：

```bash
CUDA_VISIBLE_DEVICES=2 \
RUN_FILTER="*structure_ranker-target3.3000*" \
MODEL_PROFILE=eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_learnable_selector_ablation.sh \
bash eval/batch/run_mbpp.sh 2>&1 | tee eval/logs/batch/smoke_aqlm_learnable_selector_ablation_structure_ranker_t3300_mbpp.log
```

计算 BPW：

```bash
CUDA_VISIBLE_DEVICES=2 python eval/utils/model_size_report.py \
  --profile eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_learnable_selector_ablation.sh \
  --output eval/outputs/model_size/qwen25_coder_14b_instruct_aqlm_learnable_selector_ablation.csv \
  --json-output eval/outputs/model_size/qwen25_coder_14b_instruct_aqlm_learnable_selector_ablation.json \
  --measure-runtime-load
```

## 当前限制

- 训练标签仍来自 Qwen2.5-Coder-14B 的 oracle selector，尚未证明跨模型泛化。
- hidden-state probe 只是辅助特征，不是因果层定位。
- 第一版按 layer/module 贪心选择，还没有做 group/channel 级选择。
- `calib_*` 特征是可选动态特征；只有训练表里包含这些字段，并在训练时传入 `--feature-group calibration`，才会进入模型。
- `calibration` feature group 默认排除 `calib_calls`、`calib_elem_count`、`calib_token_count` 这类 bookkeeping/meta feature；如需 sanity check，使用 `calibration_with_meta`。

## 已完成的 4-data 结果

完整结果记录在：

```text
/data/vlm/jlk/Quant/report/8_11/qwen25_coder_14b_instruct_aqlm_learnable_selector_results.md
```

当前 learnable selector 的作用是把 oracle/ranker/baseline/probe 信号合并成可训练的 module-level selector。它不是最终跨模型分类器，但已经能在 Qwen2.5-Coder-14B-Instruct 上复现主要 BPW 档位。

| 目标档位 | Learnable selector | Oracle / hand-searched 对照 | 结论 |
|---|---:|---:|---|
| near-1bit 约 2.60 BPW | 2.5992 / 15.68 WT | 2.5937 / 14.75 WT | learnable 小幅更好 |
| mid-BPW 约 3.20 BPW | 3.1995 / 63.45 WT | 3.1959 / 63.55 WT | 基本复现 oracle |
| high-mid 约 3.30 BPW | 3.2997 / 69.57 WT | 3.2978 / 68.95 WT | learnable 小幅更好 |
| near-2bit 约 3.48 BPW | 3.4794 / 74.66 WT | 3.4767 / 75.08 WT | 接近 oracle |

与简单 baseline selector 对比：

| 目标档位 | Learnable selector | 最强简单 baseline |
|---|---:|---:|
| near-1bit 约 2.60 BPW | 2.5992 / 15.68 WT | naive 2.5998 / 13.71 WT |
| mid-BPW 约 3.20 BPW | 3.1995 / 63.45 WT | tail 3.1955 / 60.44 WT |
| high-mid 约 3.30 BPW | 3.2997 / 69.57 WT | tail 3.2859 / 63.76 WT |
| near-2bit 约 3.48 BPW | 3.4794 / 74.66 WT | tail 3.4666 / 73.83 WT |

这说明同样 BPW 下，learnable code-sensitive selector 明显优于 tail/window/MLP-first/random 等简单预算规则。

## Feature Ablation 结果

完整结果记录在：

```text
/data/vlm/jlk/Quant/report/8_11/qwen25_coder_14b_instruct_aqlm_learnable_selector_ablation_results.md
```

这组实验不是 6 个新方法，而是同一个 learnable selector 的内部特征消融：固定训练表和预算生成流程，只改变输入特征组，观察 selector 最终生成的 mixed-AQLM allocation 是否稳定。

| 档位 | 最好 ablation | BPW | WT | 结论 |
|---|---|---:|---:|---|
| near-1bit | `structure_only` | 2.5997 | 16.10 | 结构先验在极低 BPW 下已经强于手工 near-1bit 和 simple baseline |
| mid-BPW | `structure_ranker` / `all_features` | 3.1995 | 63.45 | 基本复现 hand oracle 63.55，明显强于 tail baseline 60.44 |
| high-mid | `all_features` | 3.2997 | 69.57 | 略高于 hand oracle 68.95 |
| near-2bit | `structure_ranker` | 3.4794 | 74.97 | 接近 hand oracle 75.08 和 AQLM 2bit 75.39，但 BPW 明显更低 |

主要判断：

- `structure_ranker` 是当前最稳的特征组合，说明连续预算 ranker 把已发现的代码敏感分配规律蒸馏得比较好；
- `structure_only` 已经很强，说明 layer/module 结构本身包含明显代码敏感先验；
- 当前 `probe` 特征没有稳定增益，`structure_probe` 和 `structure_ranker_probe` 都没有稳定超过不带 probe 的版本；
- `all_features` 并非稳定最优，说明简单堆叠更多特征会引入噪声或过拟合。

因此当前 learnable selector 的准确定位是：把 Qwen2.5-Coder-14B 上通过 mixed-precision causal probing 发现的 code-sensitive allocation prior 蒸馏成一个可复现、可指定 BPW 的 module-level budgeted selector。它还不是最终的跨模型热插拔 selector。

## Calibration Feature Ablation 结果

calibration selector 的完整流程和命令见：

```text
analyse/calibration_selector/README.md
```

这组实验仍然属于同一个 learnable selector 框架：训练表仍是 `(target_bpw, layer, module)`，选择器仍是 logistic ranker，只是把少量未标注 code calibration prompts 收集到的 `calib_*` 行为特征加入或剥离。

已完成 4-data 结果：

| Target BPW | 最好 variant | BPW | Weighted Total | 结论 |
|---|---|---:|---:|---|
| 2.60 | `structure_calib_delta` / `structure_only` | 2.5997 | 16.20 | 极低预算下主要仍由结构先验决定 |
| 3.20 | `structure_calibration` | 3.1997 | 63.97 | clean calibration 相比纯结构有明显增益 |
| 3.30 | `structure_ranker_calibration` | 3.2997 | 69.57 | ranker prior 和 calibration 组合最强 |
| 3.48 | `structure_ranker_calibration` | 3.4794 | 74.87 | 接近 AQLM 2bit，同时 BPW 更低 |

关键判断：

- calibration feature 有效，尤其在 3.20 和 3.48 档明显优于 `structure_only`；
- `calibration_only` 在 3.48 档达到 74.77 WT，说明校准行为特征本身包含模块敏感信号；
- bookkeeping/meta feature 没有稳定贡献，正式方法默认排除；
- Qwen14B 内部 selector ablation 已经足够，下一步应转向无 oracle label 的跨模型 calibration selector。

## 下一步

下一阶段不建议继续在 Qwen14B 上手工搜索更多组合，也不建议把当前 hidden-state probe 当主方法。更合理的方向是做跨模型 calibration selector：

- 用少量未标注 code calibration prompts 收集 layer/module 级特征；
- 当前已验证 activation statistics 和 base/donor output drift 有效；
- 下一步为新模型生成无 oracle label 的 inference table，直接加载 Qwen14B 上训练好的 selector 打分；
- 优先迁移到 Qwen2.5-Coder-7B 验证跨模型泛化。

这个阶段的目标是把 selector 从“蒸馏已发现规则”推进到“低成本 calibration 可预测规则”。稳定后再接自己的 code-sensitive quantization method，例如 code-sensitive AQLM allocation、1bit base + selected 2bit residual、code-sensitive VQ/codebook allocation。

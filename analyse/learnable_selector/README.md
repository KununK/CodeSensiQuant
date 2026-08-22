# Learnable Selector

该目录把当前的手工 oracle selector、连续预算 ranker、baseline selector 和 hidden-state probe score 合并成第一版可学习 selector。

目标不是直接证明最终方法已经完成，而是把“代码敏感层/模块”从手工规则推进到可训练、可解释、可指定 BPW 的分配器。

## 文件

- `build_training_table.py`：生成统一 layer/module 级训练表。
- `train_learnable_selector.py`：训练第一版 logistic ranker。
- `select_aqlm_learnable.py`：给定目标 BPW，按模型分数生成 mixed-AQLM profile。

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

## 当前限制

- 训练标签仍来自 Qwen2.5-Coder-14B 的 oracle selector，尚未证明跨模型泛化。
- hidden-state probe 只是辅助特征，不是因果层定位。
- 第一版按 layer/module 贪心选择，还没有做 group/channel 级选择。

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

## 下一步

下一步优先做 feature ablation，而不是继续在 Qwen14B 上手工搜索更多组合：

- `structure_only`
- `structure + baseline`
- `structure + ranker`
- `structure + probe`
- `structure + ranker + probe`
- `all_features`

目标是确认到底是结构先验、ranker priority、baseline 对照还是 hidden-state probe 分数贡献最大。feature ablation 稳定后，再做跨模型验证和自己的 code-sensitive quantization method。

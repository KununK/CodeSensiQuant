# 敏感性选择器

该目录包含第一版代码敏感 AQLM mixed-bit 分配选择器。

这个 selector 的作用是把当前已经手工验证过的层/模块敏感性结论转成可复现策略。它不是最终的可学习分类器，而是从 oracle 实验走向分类器/新量化方法之间的中间步骤。

它提供：

- 给定目标 BPW 后，确定性地选择一组 mixed-bit 分配；
- 输出机器可读的 plan，后续可以作为分类器的 oracle label；
- 输出可直接评测的 profile，复用现有 `mixed-aqlm:` runtime。
- 生成同 BPW 下的简单 baseline selector 对照，用来证明代码敏感规则不是随机或普通启发式就能得到。

当前策略：

```text
code_sensitive_v1
```

它编码了目前 Qwen2.5-Coder-14B-Instruct 上的 AQLM mixed 实验结论：

- near-1bit：在中间层少量恢复 `v_proj`；
- mid-BPW：L20-L40 恢复 all-linear，边缘层恢复 MLP+V；
- high-mid：扩大边缘 MLP+V 范围；
- near-2bit：L10-L47 完整恢复，并在早期层补充 V/O 模块。

baseline selector 对照：

```text
baseline_selectors_v1
```

它包含：

- `contiguous_from_tail`：只从模型尾部开始向前恢复完整层；
- `uniform_window`：只选择预算内最长的连续完整层窗口，窗口位置尽量靠近模型中部；
- `module_naive_mlp_first`：固定 MLP-first 模块优先级，不使用代码敏感结论。
- `random_modules`：在所有 layer/module 单元中随机选择，默认使用 seed 0/1/2，作为附录或 sanity 对照。

这三类对照分别回答：只恢复后层是否足够、只做连续窗口是否足够、只靠通用 MLP 经验是否足够。
`random_modules` 不作为主 baseline 叙事，只用于确认结果不是随机模块选择就能稳定得到。

## 已完成的 Baseline Selector 对照

完整结果记录在：

```text
/data/vlm/jlk/Quant/report/8_11/qwen25_coder_14b_instruct_aqlm_baseline_selectors_results.md
```

四个目标 BPW 档位下，当前 code-sensitive selector 与最强简单 baseline 的对比如下：

| 目标档位 | Code-sensitive selector | 最强简单 baseline | 结论 |
|---|---:|---:|---|
| near-1bit 约 2.60 BPW | 2.5937 / 14.75 WT | naive 2.5998 / 13.71 WT | 小幅领先 |
| mid-BPW 约 3.20 BPW | 3.1959 / 63.55 WT | tail 3.1955 / 60.44 WT | 同 BPW 提升 3.11 WT |
| high-mid 约 3.30 BPW | 3.2978 / 68.95 WT | tail 3.2859 / 63.76 WT | 同 BPW 提升 5.19 WT |
| near-2bit 约 3.48 BPW | 3.4767 / 75.08 WT | tail 3.4666 / 73.83 WT | 接近 2bit 效果，且优于简单后层恢复 |

这些结果说明，恢复后部层是强 baseline，但不能完全解释当前 mixed-bit Pareto 点。有效策略需要同时考虑核心层完整恢复和边缘层模块选择。`random_modules` 结果波动较大，也说明固定 BPW 下随机恢复不能稳定替代代码敏感选择。

后续 `analyse/learnable_selector/` 使用这里生成的 oracle selector plan、ranker plan、baseline selector plan，以及 `analyse/code_probe/` 产出的 probe metrics，训练第一版可学习 module-level selector。当前 learnable selector 已在 Qwen2.5-Coder-14B-Instruct 上完成 4-data 验证：2.5992 BPW / 15.68 WT、3.1995 BPW / 63.45 WT、3.2997 BPW / 69.57 WT、3.4794 BPW / 74.66 WT，整体接近 oracle selector 并优于简单 baseline selector。

生成 selector profile 和 plan：

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source /data/vlm/jlk/switch-cuda.sh 12.6
source .venv/bin/activate

python analyse/sensitivity_selector/select_aqlm_mixed.py \
  --base-dir quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor-dir quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --target-bpw 2.60 \
  --target-bpw 3.20 \
  --target-bpw 3.30 \
  --target-bpw 3.48 \
  --profile-name qwen25_coder_14b_instruct_aqlm_selector \
  --run-prefix qwen25-coder-14b-instruct-aqlm-selector \
  --output-profile eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_selector.sh \
  --output-plan analyse/sensitivity_selector/plans/qwen25_coder_14b_instruct_aqlm_selector.json
```

评测生成的 profile：

```bash
CUDA_VISIBLE_DEVICES=2 \
MODEL_PROFILE=eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_selector.sh \
bash eval/batch/run_4data.sh 2>&1 | tee eval/logs/batch/qwen25_coder_14b_instruct_aqlm_selector.log
```

计算 BPW：

```bash
CUDA_VISIBLE_DEVICES=2 python eval/utils/model_size_report.py \
  --profile eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_selector.sh \
  --output eval/outputs/model_size/qwen25_coder_14b_instruct_aqlm_selector.csv \
  --json-output eval/outputs/model_size/qwen25_coder_14b_instruct_aqlm_selector.json \
  --measure-runtime-load
```

生成 baseline selector 对照 profile：

```bash
python analyse/sensitivity_selector/select_aqlm_baselines.py \
  --base-dir quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor-dir quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --target-bpw 2.60 \
  --target-bpw 3.20 \
  --target-bpw 3.30 \
  --target-bpw 3.48 \
  --random-seed 0 \
  --random-seed 1 \
  --random-seed 2 \
  --profile-name qwen25_coder_14b_instruct_aqlm_baseline_selectors \
  --run-prefix qwen25-coder-14b-instruct-aqlm-baseline-selector \
  --output-profile eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_baseline_selectors.sh \
  --output-plan analyse/sensitivity_selector/plans/qwen25_coder_14b_instruct_aqlm_baseline_selectors.json
```

评测 baseline selector：

```bash
CUDA_VISIBLE_DEVICES=2 \
MODEL_PROFILE=eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_baseline_selectors.sh \
bash eval/batch/run_4data.sh 2>&1 | tee eval/logs/batch/qwen25_coder_14b_instruct_aqlm_baseline_selectors.log
```

计算 baseline selector BPW：

```bash
CUDA_VISIBLE_DEVICES=2 python eval/utils/model_size_report.py \
  --profile eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_baseline_selectors.sh \
  --output eval/outputs/model_size/qwen25_coder_14b_instruct_aqlm_baseline_selectors.csv \
  --json-output eval/outputs/model_size/qwen25_coder_14b_instruct_aqlm_baseline_selectors.json \
  --measure-runtime-load
```

导出 layer/module 级 oracle labels：

```bash
python analyse/sensitivity_selector/export_labels.py \
  --plan analyse/sensitivity_selector/plans/qwen25_coder_14b_instruct_aqlm_selector.json \
  --output analyse/sensitivity_selector/labels/qwen25_coder_14b_instruct_aqlm_selector_labels.jsonl \
  --overwrite
```

每一行是一条 `(target_bpw, layer, module)` 样本，包含：

- `selected`：该层/模块在当前目标 BPW 下是否从 1bit base 恢复到 2bit donor；
- `bit`：当前 oracle 分配的 bit；
- `family` / `source_candidate`：对应 near-1bit、mid-BPW、high-mid、near-2bit 中的哪一档；
- `features`：结构特征，例如层位置、core/edge 标记、module 类型和参数量。

这些 labels 是后续训练 code-sensitive classifier 的第一版监督信号。

当前默认 plan 会导出 4 个目标 BPW 档位，每档覆盖 48 层 x 7 个 Linear 模块，共 1344 条样本。每档选中的模块数分别是：

- target 2.60：9 个模块；
- target 3.20：179 个模块；
- target 3.30：203 个模块；
- target 3.48：286 个模块。

注意：生成的 profile 是 runtime oracle mixed-AQLM profile。评测时会同时加载 1bit base 和 2bit donor，并按 selector plan 替换指定层/模块；它还不是已经打包好的单一压缩 checkpoint。

## 连续预算 Ranker Selector

`code_sensitive_v1` 是 anchor selector：它在已经验证过的几个 BPW 档位中选择最优候选。为了支持“滑动显存预算”，新增了连续预算 ranker：

```text
code_sensitive_priority_ranker_v1
```

它把当前经验写成 priority list，并按单位成本逐步填充：

- L24-L32 `v_proj`；
- L20-L40 all-linear；
- L16-L19,L41-L44 MLP+V；
- L13-L15,L45-L47 MLP+V；
- L10-L47 full-layer；
- L0-L9 V/O。

给定任意 `target_bpw`，ranker 会按优先级和成本生成不超过预算的 mixed-AQLM allocation。

示例：

```bash
python analyse/sensitivity_selector/select_aqlm_ranker.py \
  --base-dir quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor-dir quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --target-bpw 2.60 \
  --target-bpw 2.80 \
  --target-bpw 3.00 \
  --target-bpw 3.20 \
  --target-bpw 3.30 \
  --target-bpw 3.48 \
  --target-bpw 3.55 \
  --profile-name qwen25_coder_14b_instruct_aqlm_ranker \
  --run-prefix qwen25-coder-14b-instruct-aqlm-ranker \
  --output-profile eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_ranker.sh \
  --output-plan analyse/sensitivity_selector/plans/qwen25_coder_14b_instruct_aqlm_ranker.json
```

检查 BPW：

```bash
CUDA_VISIBLE_DEVICES=2 python eval/utils/model_size_report.py \
  --profile eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_ranker.sh \
  --output eval/outputs/model_size/qwen25_coder_14b_instruct_aqlm_ranker.csv \
  --json-output eval/outputs/model_size/qwen25_coder_14b_instruct_aqlm_ranker.json
```

探索阶段不建议直接全量 4-data。先挑目标 BPW 附近的少数组合跑 HumanEval+ 或 MBPP，确认是否值得进入完整评测。

## Multibit 随机对照

`select_aqlm_multibit_random.py` 为 1/2/4-bit selector 实验生成固定预算随机对照。每个 seed 从
2-bit base 中随机选择 32 个模块升到 4-bit，再随机选择不重叠的模块降到 1-bit，直到实际
checkpoint 大小不超过 3.70 BPW。不同 seed 的降级模块数可能不同，因为各模块的实际存储成本不同。

```bash
python analyse/sensitivity_selector/select_aqlm_multibit_random.py \
  --base1-dir quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --base2-dir quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --donor4-dir quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-4bit-2x16-magicoder-hf \
  --target-bpw 3.70 \
  --high-count 32 \
  --random-seed 0 \
  --random-seed 1 \
  --random-seed 2 \
  --profile-name qwen25_coder_14b_instruct_aqlm_multibit_random \
  --run-prefix qwen25-coder-14b-instruct-aqlm-multibit \
  --output-profile eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_multibit_random.sh \
  --output-plan analyse/sensitivity_selector/plans/qwen25_coder_14b_instruct_aqlm_multibit_random.json
```

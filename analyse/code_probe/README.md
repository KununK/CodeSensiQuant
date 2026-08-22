# Hidden-state Code Probe

本目录用于验证一个更谨慎的假设：

> 代码任务的量化脆弱性是否能从每层 hidden state 中被线性 probe 出来。

这里的 probe 不是最终分类器，也不是严格的因果层定位。它做的是 prompt-level 判别：给定某个 prompt 在高精度参考模型中本来能通过，低 bit 量化后是否更容易失败。然后对每一层 pooled hidden state 单独训练一个线性二分类器，观察哪些层包含更强的量化脆弱性信号。

## 文件

- `collect_hidden_states.py`：使用 `eval/utils` 的真实 prompt builder，收集每层 pooled hidden state。
- `build_probe_labels.py`：从已有 `eval/outputs/*/<run_name>/results.jsonl` 构造带 reference 约束的 probe 标签。
- `train_linear_probe.py`：每层训练一个 `torch.nn.Linear(feature_dim, 1)` probe。
- `report_probe.py`：把单个 metrics JSON 写成 Markdown 报告。
- `summarize_probe_results.py`：汇总多个 probe metrics JSON。

生成物说明：

- `cache/`：hidden state `.pt`，体积较大，不提交。
- `logs/`：收集日志，不提交。
- `reports/*.pt`：probe 权重，不提交。
- `labels/*.jsonl`、`reports/*.metrics.json`、`reports/*.md` 可以保留用于复现实验结论。

## 标签定义

不要直接使用 `1bit 错 && 2bit 对` 作为最终证据，因为 1bit 本身很弱，容易把“题目难度”误当成“代码敏感性”。

当前建议使用带 BF16/FP16 reference 的 hard label：

### Low-bit Recoverable Degradation

```text
positive = BF16/FP16 通过 && AQLM 1bit 失败 && AQLM 2bit 通过
negative = BF16/FP16 通过 && AQLM 1bit 通过
```

这个标签表示：高精度模型会做，1bit 破坏了结果，但 2bit 能恢复。

### Mid-bit Quantization Degradation

```text
positive = BF16/FP16 通过 && AQLM 2bit 失败
negative = BF16/FP16 通过 && AQLM 2bit 通过
```

这个标签更难，正样本更少，用来检查 2bit 附近是否还有可学习的量化脆弱性信号。

## 1. 构造 Labels

Low-bit 标签：

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source /data/vlm/jlk/switch-cuda.sh 12.6
source .venv/bin/activate

python analyse/code_probe/build_probe_labels.py \
  --result ref:humaneval:eval/outputs/humaneval/qwen25-coder-14b-instruct-bf16 \
  --result low:humaneval:eval/outputs/humaneval/qwen25-coder-14b-instruct-aqlm-1bit-1x8-magicoder \
  --result high:humaneval:eval/outputs/humaneval/qwen25-coder-14b-instruct-aqlm-2bit-1x16-magicoder \
  --result ref:mbpp:eval/outputs/mbpp/qwen25-coder-14b-instruct-bf16 \
  --result low:mbpp:eval/outputs/mbpp/qwen25-coder-14b-instruct-aqlm-1bit-1x8-magicoder \
  --result high:mbpp:eval/outputs/mbpp/qwen25-coder-14b-instruct-aqlm-2bit-1x16-magicoder \
  --reference ref \
  --low low \
  --high high \
  --mode recoverable_degradation \
  --label-name bf16_ref_aqlm1_fail_aqlm2_pass \
  --output analyse/code_probe/labels/qwen25-coder-14b-bf16ref-aqlm1-low-aqlm2-high-humaneval-mbpp.jsonl \
  --overwrite
```

Mid-bit 标签：

```bash
python analyse/code_probe/build_probe_labels.py \
  --result ref:humaneval:eval/outputs/humaneval/qwen25-coder-14b-instruct-bf16 \
  --result low:humaneval:eval/outputs/humaneval/qwen25-coder-14b-instruct-aqlm-2bit-1x16-magicoder \
  --result ref:mbpp:eval/outputs/mbpp/qwen25-coder-14b-instruct-bf16 \
  --result low:mbpp:eval/outputs/mbpp/qwen25-coder-14b-instruct-aqlm-2bit-1x16-magicoder \
  --reference ref \
  --low low \
  --mode quant_degradation \
  --label-name bf16_ref_aqlm2_fail \
  --output analyse/code_probe/labels/qwen25-coder-14b-bf16ref-aqlm2-low-humaneval-mbpp.jsonl \
  --overwrite
```

当前 Qwen2.5-Coder-14B 的标签规模：

| Label | Rows | Positive | Negative | 说明 |
|---|---:|---:|---:|---|
| BF16 ref + AQLM1 fail + AQLM2 pass | 311 | 264 | 47 | 正样本偏多，主要用于验证 low-bit 脆弱性信号 |
| BF16 ref + AQLM2 fail | 359 | 49 | 310 | 正样本少，更适合检验 mid-bit 下是否还有弱信号 |

## 2. 收集 Hidden States

默认使用真实评测 prompt；只有复现旧实验时才加 `--legacy-simple-prompt`。

AQLM 1bit：

```bash
CUDA_VISIBLE_DEVICES=2 python analyse/code_probe/collect_hidden_states.py \
  --model quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --dataset humaneval \
  --max-samples 164 \
  --max-length 1024 \
  --dtype auto \
  --pool last \
  --output analyse/code_probe/cache/qwen25-coder-14b-aqlm1-humaneval-evalprompt-last.pt

CUDA_VISIBLE_DEVICES=3 python analyse/code_probe/collect_hidden_states.py \
  --model quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --dataset mbpp \
  --max-samples 257 \
  --max-length 1024 \
  --dtype auto \
  --pool last \
  --output analyse/code_probe/cache/qwen25-coder-14b-aqlm1-mbpp-evalprompt-last.pt
```

AQLM 2bit：

```bash
CUDA_VISIBLE_DEVICES=6 python analyse/code_probe/collect_hidden_states.py \
  --model quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --dataset humaneval \
  --max-samples 164 \
  --max-length 1024 \
  --dtype auto \
  --pool last \
  --output analyse/code_probe/cache/qwen25-coder-14b-aqlm2-humaneval-evalprompt-last.pt

CUDA_VISIBLE_DEVICES=7 python analyse/code_probe/collect_hidden_states.py \
  --model quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --dataset mbpp \
  --max-samples 257 \
  --max-length 1024 \
  --dtype auto \
  --pool last \
  --output analyse/code_probe/cache/qwen25-coder-14b-aqlm2-mbpp-evalprompt-last.pt
```

BF16 reference：

```bash
MODEL_PATH=/data/vlm/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-14B-Instruct/snapshots/aedcc2d42b622764e023cf882b6652e646b95671

CUDA_VISIBLE_DEVICES=2 python analyse/code_probe/collect_hidden_states.py \
  --model "$MODEL_PATH" \
  --dataset humaneval \
  --max-samples 164 \
  --max-length 1024 \
  --dtype bfloat16 \
  --pool last \
  --output analyse/code_probe/cache/qwen25-coder-14b-bf16-humaneval-evalprompt-last.pt

CUDA_VISIBLE_DEVICES=3 python analyse/code_probe/collect_hidden_states.py \
  --model "$MODEL_PATH" \
  --dataset mbpp \
  --max-samples 257 \
  --max-length 1024 \
  --dtype bfloat16 \
  --pool last \
  --output analyse/code_probe/cache/qwen25-coder-14b-bf16-mbpp-evalprompt-last.pt
```

## 3. 训练 Probe

支持三种主要 feature：

- `single`：只用量化模型 hidden state。
- `delta`：使用 `hidden_quant - hidden_ref`。
- `concat_delta`：拼接 `hidden_quant` 和 `hidden_quant - hidden_ref`。

Low-bit，HumanEval 训练、MBPP 测试：

```bash
python analyse/code_probe/train_linear_probe.py \
  --quant-activations analyse/code_probe/cache/qwen25-coder-14b-aqlm1-humaneval-evalprompt-last.pt \
  --quant-activations analyse/code_probe/cache/qwen25-coder-14b-aqlm1-mbpp-evalprompt-last.pt \
  --reference-activations analyse/code_probe/cache/qwen25-coder-14b-bf16-humaneval-evalprompt-last.pt \
  --reference-activations analyse/code_probe/cache/qwen25-coder-14b-bf16-mbpp-evalprompt-last.pt \
  --labels analyse/code_probe/labels/qwen25-coder-14b-bf16ref-aqlm1-low-aqlm2-high-humaneval-mbpp.jsonl \
  --feature-mode concat_delta \
  --train-dataset humaneval \
  --test-dataset mbpp \
  --output analyse/code_probe/reports/qwen25-coder-14b-aqlm1-bf16-evalprompt-concat-delta-lowbit-he-to-mbpp.metrics.json \
  --model-output analyse/code_probe/reports/qwen25-coder-14b-aqlm1-bf16-evalprompt-concat-delta-lowbit-he-to-mbpp.pt \
  --epochs 100 \
  --lr 0.05
```

生成单个报告：

```bash
python analyse/code_probe/report_probe.py \
  --metrics analyse/code_probe/reports/qwen25-coder-14b-aqlm1-bf16-evalprompt-concat-delta-lowbit-he-to-mbpp.metrics.json \
  --output analyse/code_probe/reports/qwen25-coder-14b-aqlm1-bf16-evalprompt-concat-delta-lowbit-he-to-mbpp.md
```

汇总多个实验：

```bash
python analyse/code_probe/summarize_probe_results.py \
  --metrics 'analyse/code_probe/reports/qwen25-coder-14b-*-evalprompt-*.metrics.json' \
  --output analyse/code_probe/reports/qwen25-coder-14b-evalprompt-probe-summary.md
```

## 当前实验观察

已完成的 Qwen2.5-Coder-14B 初步结果：

| 设置 | 方向 | Best Layer | Test AUC | 备注 |
|---|---|---:|---:|---|
| AQLM1 single, low-bit label | HumanEval -> MBPP | 32 | 0.7066 | 有可学习信号 |
| AQLM1 single, low-bit label | MBPP -> HumanEval | 36 | 0.8390 | 信号更强，但正样本比例很高 |
| AQLM1/BF16 delta, low-bit label | HumanEval -> MBPP | 35 | 0.6637 | 弱到中等 |
| AQLM1/BF16 concat_delta, low-bit label | MBPP -> HumanEval | 41 | 0.8310 | 和后中层窗口有一定重合 |
| AQLM2/BF16 delta, mid-bit label | HumanEval -> MBPP | 47 | 0.5728 | mid-bit 信号弱 |
| AQLM2/BF16 concat_delta, mid-bit label | MBPP -> HumanEval | 42 | 0.7381 | 有方向性，仍需更多数据验证 |

解释时优先看 AUC，而不是 accuracy。当前标签不平衡严重，例如 low-bit HumanEval 测试集 positive rate 约 0.93，accuracy 很容易被 majority baseline 误导。

## 如何接入 Selector

短期不要直接让 probe 替代 mixed-AQLM selector。更稳的用法是把 probe 作为辅助分数：

```text
priority(layer, module) = rule_priority(layer, module) + alpha * normalized_probe_auc(layer)
```

如果跨数据集、跨模型后高 AUC 层仍稳定落在 L20-L40、L10-L47 或重要 edge 附近，再考虑把 hidden-state probe 升级为真正的 code-sensitive selector/classifier。

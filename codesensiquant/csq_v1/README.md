# CSQ v1

`csq_v1` 是第一版完整 CodeSensiQuant 量化流程。它包含三种正式量化模式，并明确区分“新模型支持准备”和“普通用户直接量化”。

## 三种模式

- `standard-1bit`：对全部目标线性模块执行标准 1bit CSQ 量化。
- `standard-2bit`：对全部目标线性模块执行标准 2bit CSQ 量化。
- `code-sensitive`：读取已发布的 raw drift 和 selector 权重，按指定 BPW 选择敏感模块，然后从 source model 直接执行一次混合位宽量化。这是主方法。

`code-sensitive` 不会在 drift 缺失时自动量化 1bit/2bit 模型。缺少 `--drift`、`--selector-model` 或 `--target-bpw` 时会直接报错，避免把三阶段流程隐藏在一次命令中。

当前实际支持 Qwen2/Qwen2.5 架构；其他架构通过 adapter 接口后续扩展。

## 已支持模型的直接量化

Qwen2.5-Coder-14B 已有 drift 和 selector，可以直接运行主方法：

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant

CUDA_VISIBLE_DEVICES=2 python -m codesensiquant.csq_v1 quantize \
  --mode code-sensitive \
  --model Qwen/Qwen2.5-Coder-14B-Instruct \
  --calibration quant/cache/aqlm/magicoder-qwen25-coder-14b-1024x4096.pth \
  --drift analyse/calibration_selector/cache/qwen25-coder-14b-aqlm1-to-aqlm2-magicoder-s32-t1024.json \
  --selector-model analyse/calibration_selector/models/qwen25_coder_14b_instruct_aqlm_calibration_selector_s32_t1024_logreg.json \
  --target-bpw 3.20 \
  --output-dir quant/outputs/codesensiquant/csq-v1/qwen25-coder-14b-target3.2000 \
  --dtype auto \
  --overwrite
```

默认 `--lambda1 0 --lambda2 0`，即已经验证过的 bit-allocation 原型。敏感度加权扩展使用：

```bash
  --lambda1 0.1 --lambda2 0.1
```

其目标为：

```text
block reconstruction loss
+ lambda1 * normalized_selector_score * sensitive module output loss
+ lambda2 * normalized_selector_score * sensitive module anchor loss
```

位宽分配使用已验证 mixed selector 的 `logistic_score / sqrt(module_delta_bytes)` 排序；辅助损失只对已选敏感模块生效，并把它们的排序归一化到 `[0.5, 1.0]`。两个系数均为 0 时，不创建 source/anchor layer 副本，也没有额外 hook 和缓存。

## 转换为 HF 推理格式

量化命令输出逐层训练 checkpoint。完成后显式转换：

```bash
python -m codesensiquant.csq_v1 convert-to-hf \
  --model Qwen/Qwen2.5-Coder-14B-Instruct \
  --checkpoint quant/outputs/codesensiquant/csq-v1/qwen25-coder-14b-target3.2000 \
  --output-dir quant/outputs/codesensiquant/csq-v1/qwen25-coder-14b-target3.2000-hf \
  --save-tokenizer \
  --overwrite
```

转换后的目录是独立推理 checkpoint：

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "quant/outputs/codesensiquant/csq-v1/qwen25-coder-14b-target3.2000-hf",
    trust_remote_code=True,
    device_map="auto",
)
```

推理时只需安装 `codesensiquant`，不再需要 source model、drift、selector、标准 1bit/2bit checkpoint 或外部量化源码。

## 新模型的显式三阶段流程

### 1. 标准 1bit

```bash
python -m codesensiquant.csq_v1 quantize \
  --mode standard-1bit \
  --model MODEL \
  --calibration CALIBRATION.pth \
  --output-dir OUTPUT/standard-1bit \
  --overwrite

python -m codesensiquant.csq_v1 convert-to-hf \
  --model MODEL \
  --checkpoint OUTPUT/standard-1bit \
  --output-dir OUTPUT/standard-1bit-hf \
  --save-tokenizer \
  --overwrite
```

### 2. 标准 2bit

```bash
python -m codesensiquant.csq_v1 quantize \
  --mode standard-2bit \
  --model MODEL \
  --calibration CALIBRATION.pth \
  --output-dir OUTPUT/standard-2bit \
  --overwrite

python -m codesensiquant.csq_v1 convert-to-hf \
  --model MODEL \
  --checkpoint OUTPUT/standard-2bit \
  --output-dir OUTPUT/standard-2bit-hf \
  --save-tokenizer \
  --overwrite
```

### 3. 收集 drift 后执行代码敏感量化

```bash
python -m codesensiquant.csq_v1 collect-drift \
  --standard-1bit OUTPUT/standard-1bit-hf \
  --standard-2bit OUTPUT/standard-2bit-hf \
  --calibration CALIBRATION.pth \
  --num-samples 32 \
  --tokens-per-sample 1024 \
  --output OUTPUT/module-drift-s32-t1024.json \
  --overwrite

python -m codesensiquant.csq_v1 quantize \
  --mode code-sensitive \
  --model MODEL \
  --calibration CALIBRATION.pth \
  --drift OUTPUT/module-drift-s32-t1024.json \
  --selector-model SELECTOR.json \
  --target-bpw 3.20 \
  --output-dir OUTPUT/code-sensitive-target3.2000 \
  --overwrite
```

## 恢复与检查

### 2026-09-05 训练正确性修复

- 每层量化前计算原始 block 的验证输出，供微调早停和最佳参数选择使用；修复旧版误用零值/旧缓存作为验证目标的问题。
- 兼容 decoder 返回 Tensor 或 tuple，保留完整 batch 维度。
- `metadata.json` 增加实际 dtype、PyTorch/Transformers/CUDA 版本及 GPU 信息，便于跨机器复现检查。
- 旧版本产生的层不能通过重新转换 HF 修复。修复后实验使用新的输出目录，不要从旧层 `--resume`。
- 小规模数值对照通过不代表完整 14B 性能已经恢复；先重跑 target 3.48，完整 4data 后再决定其他预算。

回归测试（包含两层 Qwen 实际量化、微调、保存和从原模型恢复）：

```bash
python -m unittest -q codesensiquant.csq_v1.tests.test_core
```

- 中断后增加 `--resume`，已有逐层文件会被加载并跳过。
- `allocation.json` 记录每个模块的 raw score、`score / sqrt(cost)` priority、归一化 loss weight、位宽和成本。
- 可用 `--output-allocation PATH` 指定分配记录位置。
- 可用 `--dry-run` 只完成模型结构检查、selector 推理和预算分配，不执行量化。

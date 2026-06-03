# CodeSensiQuant

CodeSensiQuant 是一个面向代码大模型的量化研究项目。核心想法是把安全领域里“hidden state 是否危险/安全”的分类思想迁移到代码模型量化中，判断不同 hidden state、layer 或连续层段是否会显著影响代码生成质量，并据此实现代码任务专用的低损耗混合精度量化。

当前项目还处在基线评测和 GPTQ 量化基础设施建设阶段，重点是先建立稳定、可复现、不过分后处理的代码评测 pipeline，再进入 layer sensitivity 分析和混合精度量化。

## 研究目标

当前研究假设：

- 代码模型中可能存在对代码生成质量更敏感的层或层段。
- 对不敏感层使用更低 bit 量化，对敏感层保留 fp16/bf16，可能比统一 4bit/8bit 量化损失更低。
- 通过代码评测任务构造层敏感性标签后，可以训练二分类器或打分器，预测 layer / hidden state 对代码生成质量的影响。
- 后续可结合 KV cache 改进方法，例如 TubQuant 思路，进一步优化代码任务推理。

## 当前目录

```text
.
├── analyse/                 # 后续做 hidden state / layer 敏感性分析
├── eval/                    # 代码评测 pipeline
│   ├── batch/               # 按模型 profile 批量跑 smoke / full eval
│   ├── profiles/            # 模型 profile，例如 Qwen2.5-Coder-7B-Instruct
│   ├── utils/               # 各数据集评测脚本、yaml、官方评测桥接脚本
│   ├── postprocess/         # 旧版带较强后处理的 HumanEval 实验备份
│   └── run_eval.md          # 评测命令说明
├── quant/                   # GPTQ 量化 pipeline
│   ├── run_gptq_quantize.py
│   ├── gptq_qwen25_coder_7b_instruct_magicoder.yaml
│   ├── gptq_qwen25_coder_7b_instruct_c4.yaml
│   └── run.txt
├── pyproject.toml           # uv 环境配置
└── uv.lock
```

以下目录不会进入 Git：

- `.venv/`
- `.uv-cache/`
- `eval/logs/`
- `eval/outputs/`
- `quant/logs/`
- `quant/outputs/`
- 模型权重文件，例如 `*.safetensors`、`*.bin`、`*.pt`

## 环境状态

当前环境面向 CUDA 12.6：

- Python: `>=3.12,<3.13`
- PyTorch: `2.11.0`，使用 `cu126` wheel
- Transformers: `>=5.4.0,<6`
- GPTQ: `gptqmodel>=5.7.0` + `optimum>=2.1.0`
- 量化/加载支持：`bitsandbytes`、GPTQModel、Transformers quantization

安装建议：

```bash
cd CodeSensiQuant

export UV_CACHE_DIR="$PWD/.uv-cache"
uv sync --python 3.12
```

如果需要复用已有虚拟环境，确保当前 shell 已激活项目环境后再运行评测或量化脚本。

## 评测进展

`eval/` 已经支持 7 个代码评测集：

- HumanEval: `openai/openai_humaneval`
- HumanEval+: `evalplus/humanevalplus`
- MBPP: `google-research-datasets/mbpp`
- MBPP+: `evalplus/mbppplus`
- MultiPL-E: `nuprl/MultiPL-E`
- McEval: `Multilingual-Multimodal-NLP/McEval`
- BigCodeBench: `bigcode/bigcodebench`

当前评测策略：

- HumanEval / HumanEval+ 使用 completion-style prompt，并只做基础后处理。
- MBPP / MBPP+ 尽量保持与 Google MBPP 官方使用方式一致，prompt 中包含测试断言。
- MultiPL-E 只在本项目中生成候选代码，执行和统计交给官方 Docker。
- McEval 只在本项目中生成官方输入格式，执行和统计交给官方 Docker。
- BigCodeBench 当前默认测试 `instruct` split，本地执行并生成可接官方工具的 `samples.jsonl`。

详细单数据集命令、Docker 配置和批量复现方式见：

```text
eval/run_eval.md
```

常用批量 smoke 命令：

```bash
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh \
  bash eval/batch/smoke_all.sh 2>&1 | tee eval/smoke_qwen25_coder_7b_instruct.log
```

只跑某一类配置，例如只跑 fp16：

```bash
RUN_FILTER="*fp16" \
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh \
  bash eval/batch/smoke_all.sh 2>&1 | tee eval/smoke_qwen25_coder_7b_instruct_fp16.log
```

切换 GPU：

```bash
CUDA_VISIBLE_DEVICES=1 \
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh \
  bash eval/batch/smoke_all.sh
```

## 已验证的模型配置

当前主要围绕以下模型建立基线：

- `Qwen/Qwen2.5-Coder-7B-Instruct`
- `Qwen/Qwen2.5-Coder-7B`
- `Qwen/Qwen2.5-Coder-14B-Instruct`
- `Qwen/Qwen2.5-Coder-7B-Instruct-GPTQ-Int8`
- `Qwen/Qwen2.5-Coder-7B-Instruct-GPTQ-Int4`
- 本项目自量化 GPTQ Int8 / Int4，校准数据包括 Magicoder 和 C4

profile 文件位于：

```text
eval/profiles/
```

新增模型时，推荐复制一个 profile 并修改：

- `PROFILE_NAME`
- `MODEL_*`
- `RUN_SPECS`
- 自量化模型路径，如有

然后通过：

```bash
MODEL_PROFILE=eval/profiles/<your_profile>.sh bash eval/batch/smoke_all.sh
```

进行 smoke 验证。

## GPTQ 量化进展

`quant/` 已实现对 `Qwen/Qwen2.5-Coder-7B-Instruct` 的 GPTQ 4bit / 8bit 自量化。

当前有两套校准配置：

- `quant/gptq_qwen25_coder_7b_instruct_magicoder.yaml`
  - 使用 `ise-uiuc/Magicoder-OSS-Instruct-75K-Instruction-Response`
  - 作为代码指令数据校准集
- `quant/gptq_qwen25_coder_7b_instruct_c4.yaml`
  - 使用 `allenai/c4`
  - 作为通用文本校准集

量化命令参考：

```text
quant/run.txt
```

示例：

```bash
CUDA_VISIBLE_DEVICES=0 python quant/run_gptq_quantize.py \
  --config quant/gptq_qwen25_coder_7b_instruct_magicoder.yaml \
  --bits 4 \
  --overwrite 2>&1 | tee quant/logs/gptq/qwen-qwen2.5-coder-7b-instruct-gptq-int4-magicoder.log
```

输出模型默认写入：

```text
quant/outputs/gptq/
```

该目录被 `.gitignore` 排除，不会上传到 GitHub。

## GPTQ 日志说明

评测 GPTQ 模型时常见以下日志：

```text
WARN Python GIL is enabled...
WARN Feature `utils/Perplexity` ...
```

目前判断：

- 这两条来自 GPTQModel 初始化，不影响当前代码评测正确性。
- `Python GIL is enabled` 主要影响多 GPU 量化加速、MoE 量化和 CPU packing，不影响已量化模型的普通评测。
- `utils/Perplexity` 是 GPTQModel 的可选工具，本项目评测脚本没有调用。

另外，不同 GPTQ 模型可能选择不同推理 kernel：

- 官方 Qwen GPTQ Int8 / Int4 通常选择 `MarlinQuantLinear`
- 自量化 Int4 可能选择 `ExllamaV2QuantLinear`
- 自量化 Int8 可能选择 `TritonV2QuantLinear`

因此后续比较速度时需要记录 kernel backend；只比较 pass@1 时影响较小。

## 当前结论

截至目前，项目完成了以下工作：

- 搭建了 CUDA 12.6 下可用的 uv 环境。
- 完成 HumanEval、HumanEval+、MBPP、MBPP+、MultiPL-E、McEval、BigCodeBench 的 smoke 评测 pipeline。
- 重构了 eval 脚本布局，支持通过 model profile 批量测试不同模型和不同量化配置。
- 完成 Qwen2.5-Coder-7B-Instruct 的 GPTQ 4bit / 8bit 自量化脚本。
- 建立了 Magicoder 和 C4 两种校准数据配置。
- 初步验证官方 GPTQ、自量化 GPTQ、bnb int8/nf4、fp16/bf16/fp32 在 smoke 集上的运行链路。

当前 smoke 结果只能说明 pipeline 正常，不足以支持科研结论。后续需要跑完整集，并统一汇总 pass@1、编译成功率、运行错误率、平均生成耗时、官方 Docker 结果和 GPTQ kernel backend。

## 下一步计划

建议后续按以下顺序推进：

1. 完整跑通 Qwen2.5-Coder-7B-Instruct 的 fp16、bf16、bnb、官方 GPTQ、自量化 GPTQ 基线。
2. 对比 Magicoder 校准和 C4 校准对代码评测结果的影响。
3. 扩展到 base / instruct / coder 不同类型模型，以及 7B / 14B / 更大模型。
4. 在 `analyse/` 中实现 hidden state 和 layer 输出记录。
5. 设计 layer ablation 或 layer perturbation 实验，构造代码敏感性标签。
6. 训练二分类器或连续敏感性打分器。
7. 在 `quant/` 中实现按敏感性结果自动配置混合精度量化。
8. 评估连续层量化和非连续层量化的差异。
9. 进一步考虑 KV cache 量化或 TubQuant 风格改进。

## 注意事项

- 不要直接把 `eval/outputs/`、`quant/outputs/`、模型权重或日志提交到 Git。
- 需要 Docker 的评测集建议按 `eval/run_eval.md` 配置官方容器。
- McEval 和 MultiPL-E 的官方评测结果应优先看官方汇总 CSV。
- BigCodeBench 本地执行可能受当前 Python 环境依赖影响，出现缺依赖时不应直接归因于模型失败。
- 目前 `analyse/` 还没有正式实现，是下一阶段重点。

# 分析工具

该目录用于存放代码敏感性分析工具。这里的脚本和 `quant/` 下的量化后端、`eval/` 下的评测 runner 分开维护。

当前工具：

- `sensitivity_selector/`：把目前手工验证过的 AQLM 层/模块敏感性结论，转成可复现、可指定目标 BPW 的 mixed-bit 分配 profile。
- `code_probe/`：收集代码 prompt 的 hidden states，并训练 layer-level 线性 probe，用来验证代码敏感层是否能从 hidden state 中被识别。
- `learnable_selector/`：把 oracle/ranker/baseline/probe 信号合并成 layer/module 训练表，并训练第一版可学习 mixed-AQLM selector。
- `calibration_selector/`：用少量未标注代码校准样本收集 module-level activation/drift 特征，并接入 learnable selector 训练低成本 code-sensitive selector。
- `hessian_sensitivity/`：在相同 FP 激活上测量 GPTQ INT2/INT4 的完整局部 Hessian 重构收益，并与既有代码执行层敏感度排名比较。

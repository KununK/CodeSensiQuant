# 分析工具

该目录用于存放代码敏感性分析工具。这里的脚本和 `quant/` 下的量化后端、`eval/` 下的评测 runner 分开维护。

当前工具：

- `sensitivity_selector/`：把目前手工验证过的 AQLM 层/模块敏感性结论，转成可复现、可指定目标 BPW 的 mixed-bit 分配 profile。

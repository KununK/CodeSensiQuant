# Hessian 敏感度对照

该实验用于比较两种层敏感度排序：

- Hessian proxy：GPTQ INT2 升到 INT4 后，局部线性模块重构误差下降多少；
- 代码执行：既有 GPTQ INT2 单层恢复 INT4 后，HumanEval/HumanEval+ 提升多少。

实验固定使用同一模型、同一组 Magicoder GPTQ INT2/INT4 checkpoint。量化 checkpoint 的
`config.json` 已保存实际使用的 256 条校准文本，脚本直接读取这些文本，避免重新抽样造成口径变化。

## 指标

对 FP 模型某个模块的输入激活 `X`、FP 权重 `W`、INT2/INT4 等效权重 `W2/W4`，局部误差为：

```text
E_b = ||(W - W_b) X||_F^2
    = Tr((W - W_b) (X X^T) (W - W_b)^T)
```

因此脚本直接在相同 FP 激活上计算模块输出误差，数学上等价于使用完整激活 Hessian 二次型，
但不需要显式构造数百 MB 的 Hessian 矩阵，也没有 diagonal-Hessian 近似。主排序分数为：

```text
relative_hessian_upgrade_gain = (E_int2 - E_int4) / ||W X||_F^2
```

分数越大，表示 Hessian 局部重构目标越倾向于把该模块从 INT2 升到 INT4。

## 1. 收集 Hessian 分数

单卡运行。Qwen2.5-Coder-14B 会同时加载 FP、GPTQ INT2 和 GPTQ INT4，建议使用 A100 80GB。
正式口径先使用 32 条、每条最多 1024 tokens，与 selector 的 `s32-t1024` 规模一致：

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source /data/vlm/jlk/switch-cuda.sh 12.6
source .venv/bin/activate

mkdir -p analyse/hessian_sensitivity/cache analyse/hessian_sensitivity/logs

CUDA_VISIBLE_DEVICES=2 python analyse/hessian_sensitivity/collect_hessian_scores.py \
  --source-model Qwen/Qwen2.5-Coder-14B-Instruct \
  --int2-model quant/outputs/gptq/qwen-qwen2.5-coder-14b-instruct-gptq-int2-magicoder \
  --int4-model quant/outputs/gptq/qwen-qwen2.5-coder-14b-instruct-gptq-int4-magicoder \
  --num-samples 32 \
  --tokens-per-sample 1024 \
  --dtype auto \
  --gptq-backend triton \
  --output analyse/hessian_sensitivity/cache/qwen25-coder-14b-gptq-int2-to-int4-magicoder-s32-t1024.json \
  --overwrite \
  2>&1 | tee analyse/hessian_sensitivity/logs/qwen25-coder-14b-gptq-int2-to-int4-magicoder-s32-t1024.log
```

同时生成：

- `*.json`：完整元数据、336 个 module 分数和 48 个 layer 聚合分数；
- `*.modules.csv`：module-level 排名；
- `*.layers.csv`：layer-level 排名。

这一步不是生成代码，也不是再跑 48 组模型测评。一次 FP 前向过程中，每个模块在相同输入上额外执行
INT2 和 INT4 线性计算，即可得到全部层的 Hessian proxy。

## 2. 与代码任务排名比较

```bash
/usr/bin/python3 analyse/hessian_sensitivity/compare_with_code.py \
  --hessian-scores analyse/hessian_sensitivity/cache/qwen25-coder-14b-gptq-int2-to-int4-magicoder-s32-t1024.json \
  --code-report /data/vlm/jlk/Quant/report/7_07/mixed_2bit_4bit_layer_results.md \
  --output-dir /data/vlm/jlk/Quant/report/9_05
```

输出包括完整对照表、Spearman、Kendall tau-b、Top-5/10/15 overlap，以及排名曲线、热力图和散点图。
主要判断 Hessian 局部重构排序与代码执行排序是否一致；它不是新的量化方法性能消融。

系统 Python 用于调用服务器已有的 `matplotlib`。使用当前 `.venv` 也可以生成 JSON/CSV/Markdown 数值报告；
如果环境中没有 `matplotlib`，脚本会跳过图片并正常结束。

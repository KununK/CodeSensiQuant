# Unified Ranking Analysis

本目录统一实现 Hessian、Activation、Fisher、PPL 和 Task-Aware layer ranking。所有
结果采用同一干预方向：以 GPTQ INT4 为 baseline，只把一个 Transformer layer 替换为
INT2；分数越大表示该层降级造成的损伤越大。

早期以 INT2 为 baseline、单层恢复 INT4 的缓存、日志和对照脚本已统一归档到
`legacy_int2_to_int4/`。其局部 proxy 的误差差值与当前方向数值等价，但旧 PPL 和
Task-Aware 结果属于恢复实验，不能和当前降级实验混在同一张排名表中。

| Domain | Hessian / Activation / Fisher | PPL | Task-Aware |
| --- | --- | --- | --- |
| Code | Magicoder calibration（32） | Magicoder held-out（224） | 4data pass@1 |
| Math | GSM8K train calibration（32） | GSM8K train held-out（256） | GSM8K test Exact Match |
| General | 暂不做 proxy | WikiText-2 raw test | 暂不做；LAMBADA 后续决定 |

两个 manifest 已固定 calibration/held-out 原始索引和 SHA256，集合间无重叠。Math 文本
为 `Question + full chain-of-thought answer`；Fisher 使用 source model next-token LM loss。

## Prepare manifests

正式 manifest 已生成；仅在需要重建时运行：

```bash
python analyse/ranking_analysis/prepare_texts.py --domain code \
  --calibration-samples 32 --ppl-samples 224 \
  --output analyse/ranking_analysis/manifests/code_magicoder.json --overwrite

python analyse/ranking_analysis/prepare_texts.py --domain math \
  --calibration-samples 32 --ppl-samples 256 --seed 0 \
  --output analyse/ranking_analysis/manifests/math_gsm8k_train.json --overwrite
```

## Code proxies

```bash
CUDA_VISIBLE_DEVICES=1 python analyse/ranking_analysis/collect_hessian.py \
  --text-manifest analyse/ranking_analysis/manifests/code_magicoder.json \
  --num-samples 32 --tokens-per-sample 1024 \
  --output analyse/ranking_analysis/outputs/code/hessian-int4-to-int2-s32-t1024.json \
  --overwrite 2>&1 | tee analyse/ranking_analysis/outputs/code/hessian-int4-to-int2-s32-t1024.log

CUDA_VISIBLE_DEVICES=1 python analyse/ranking_analysis/collect_activation_fisher.py \
  --text-manifest analyse/ranking_analysis/manifests/code_magicoder.json \
  --num-samples 32 --tokens-per-sample 1024 \
  --output analyse/ranking_analysis/outputs/code/activation-fisher-int4-to-int2-s32-t1024.json \
  --overwrite 2>&1 | tee analyse/ranking_analysis/outputs/code/activation-fisher-int4-to-int2-s32-t1024.log
```

## Math proxies

```bash
CUDA_VISIBLE_DEVICES=1 python analyse/ranking_analysis/collect_hessian.py \
  --text-manifest analyse/ranking_analysis/manifests/math_gsm8k_train.json \
  --num-samples 32 --tokens-per-sample 1024 \
  --output analyse/ranking_analysis/outputs/math/hessian-int4-to-int2-s32-t1024.json \
  --overwrite 2>&1 | tee analyse/ranking_analysis/outputs/math/hessian-int4-to-int2-s32-t1024.log

CUDA_VISIBLE_DEVICES=1 python analyse/ranking_analysis/collect_activation_fisher.py \
  --text-manifest analyse/ranking_analysis/manifests/math_gsm8k_train.json \
  --num-samples 32 --tokens-per-sample 1024 \
  --output analyse/ranking_analysis/outputs/math/activation-fisher-int4-to-int2-s32-t1024.json \
  --overwrite 2>&1 | tee analyse/ranking_analysis/outputs/math/activation-fisher-int4-to-int2-s32-t1024.log
```

Hessian 主分数是 `(||(W-W2)X||^2-||(W-W4)X||^2)/||WX||^2`。Activation 和
factorized diagonal-Fisher 同样计算 `INT2 error - INT4 error`，并按 layer 参数量归一化。

## PPL rankings

Code-PPL：

```bash
CUDA_VISIBLE_DEVICES=1 \
MODEL_PROFILE=eval/profiles/sensitivity/qwen25_coder_14b_instruct_int4_magicoder_degrade_int2_code_ppl.sh \
PPL_CONFIG=eval/utils/code_magicoder_ppl.yaml PPL_DATASET_KEY=code_magicoder \
PPL_BASE_RUN=qwen25-coder-14b-instruct-gptq-int4-magicoder PPL_TITLE=Code-PPL \
bash eval/batch/run_ranking_ppl.sh \
2>&1 | tee eval/logs/batch/qwen25_coder_14b_instruct_int4_degrade_int2_code_ppl.log
```

Math-PPL：

```bash
CUDA_VISIBLE_DEVICES=1 \
MODEL_PROFILE=eval/profiles/sensitivity/qwen25_coder_14b_instruct_int4_magicoder_degrade_int2_math_ppl.sh \
PPL_CONFIG=eval/utils/gsm8k_train_ppl.yaml PPL_DATASET_KEY=gsm8k_train \
PPL_BASE_RUN=qwen25-coder-14b-instruct-gptq-int4-magicoder PPL_TITLE=Math-PPL \
bash eval/batch/run_ranking_ppl.sh \
2>&1 | tee eval/logs/batch/qwen25_coder_14b_instruct_int4_degrade_int2_math_ppl.log
```

General WikiText-2 PPL：

```bash
CUDA_VISIBLE_DEVICES=1 \
MODEL_PROFILE=eval/profiles/sensitivity/qwen25_coder_14b_instruct_int4_c4_degrade_int2_wikitext2_ppl.sh \
PPL_CONFIG=eval/utils/wikitext2_ppl.yaml PPL_DATASET_KEY=wikitext2 \
PPL_BASE_RUN=qwen25-coder-14b-instruct-gptq-int4-c4 PPL_TITLE=WikiText-2-PPL \
bash eval/batch/run_ranking_ppl.sh \
2>&1 | tee eval/logs/batch/qwen25_coder_14b_instruct_int4_degrade_int2_wikitext2_ppl.log
```

PPL sensitivity 为 `NLL(single-layer INT2) - NLL(INT4 base)`。

## Task-Aware and comparison

现有 4data 与 GSM8K 结果已经完整，只需汇总：

```bash
python analyse/ranking_analysis/summarize_task_aware.py --domain code \
  --output analyse/ranking_analysis/outputs/code/task-aware-int4-to-int2.json
python analyse/ranking_analysis/summarize_task_aware.py --domain math \
  --output analyse/ranking_analysis/outputs/math/task-aware-int4-to-int2.json
```

等 proxy/PPL 完成后，运行 `compare_rankings.py`。示例：

```bash
python analyse/ranking_analysis/compare_rankings.py --domain code \
  --hessian analyse/ranking_analysis/outputs/code/hessian-int4-to-int2-s32-t1024.json \
  --activation-fisher analyse/ranking_analysis/outputs/code/activation-fisher-int4-to-int2-s32-t1024.json \
  --ppl eval/outputs/perplexity/code_magicoder/qwen25_coder_14b_instruct_int4_magicoder_degrade_int2_code_ppl/ranking.json \
  --task-aware analyse/ranking_analysis/outputs/code/task-aware-int4-to-int2.json \
  --output-dir analyse/ranking_analysis/outputs/code/comparison
```

Math 只需把 `code` 路径替换为 `math`，PPL ranking 路径替换为
`eval/outputs/perplexity/gsm8k_train/qwen25_coder_14b_instruct_int4_magicoder_degrade_int2_math_ppl/ranking.json`。
输出 CSV/JSON/Markdown，以及曲线图和热力图的 PNG/PDF。

## Fixed-budget AQLM proxy allocations

`build_aqlm_proxy_allocations.py` 将旧 Code GPTQ INT2→INT4 restore 实验的 Hessian、
Activation、Fisher 和 PPL 分数转换为固定预算 AQLM 分配。2.60–3.48 BPW 使用 1-bit
base 到 2-bit donor，并与 calibration selector 一样按
`score / sqrt(module_delta_bytes)` 贪心填充。3.70 BPW 使用与 selector multibit 实验一致的
1/2/4-bit 策略：以 2-bit 为 base，将原始分数最高的 32 个模块升到 4-bit，再将最低分
模块降到 1-bit，直到满足目标预算。Hessian、Activation、Fisher 使用 module-level
upgrade gain；PPL 使用 INT2 base 单层恢复 INT4 的 `delta_nll_vs_int2`，因此将 layer
score 广播给层内七个 linear module。

这组实验在“从低 bit base 恢复高 bit module”的干预方向上与主实验一致，但 proxy 仍来自
GPTQ 2→4，而实际 allocation 是 AQLM 1→2，因此衡量的是跨量化器、跨位宽区间迁移。
若作为最终严格同量化器消融，应再收集 AQLM 1→2 proxy；生成器和评测 profile 不需要改变。

```bash
python analyse/ranking_analysis/build_aqlm_proxy_allocations.py \
  --hessian analyse/ranking_analysis/legacy_int2_to_int4/hessian/qwen25-coder-14b-gptq-int2-to-int4-magicoder-s32-t1024.json \
  --activation-fisher analyse/ranking_analysis/legacy_int2_to_int4/activation_fisher/qwen25-coder-14b-gptq-int2-to-int4-magicoder-s32-t1024.json \
  --ppl /data/vlm/jlk/Quant/report/9_05/ppl_vs_code_layer_sensitivity.csv \
  --base-dir quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor-dir quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --donor4-dir quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-4bit-2x16-magicoder-hf \
  --target-bpw 2.60 --target-bpw 3.20 --target-bpw 3.30 --target-bpw 3.48 --target-bpw 3.70 \
  --profile-name qwen25_coder_14b_instruct_aqlm_proxy_allocations \
  --run-prefix qwen25-coder-14b-instruct-aqlm-proxy \
  --output-profile eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_proxy_allocations.sh \
  --output-plan analyse/ranking_analysis/outputs/code/qwen25_coder_14b_instruct_aqlm_proxy_allocations.json
```

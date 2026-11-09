# Target-Model Selector Training Pipeline

本目录将 Qwen 主线的任务反馈 → oracle 组合 → calibration features → logistic
selector 训练整理成可重复运行的流程。当前支持 dense Llama/Qwen2/Mistral 系列的 AQLM
1-bit/2-bit HF checkpoint，复用现有正式 4data runner，不重新量化、不修改提示词、
生成长度或代码测试规则。最终产物是 `selector.json` 基线和 `variants/` 下的三版对照权重；不生成最终测评 profile、
混合 checkpoint，也不进行 BigCodeBench 测评。

## Stages

1. 检查高低精度 checkpoint 的架构、模块覆盖、字节成本和 calibration cache。
2. 测评完整 1-bit、2-bit baseline；以 2-bit 为起点，每次将一个完整层降至 1-bit。
   Llama 有 32 个层级干预。每项均跑 HumanEval / HumanEval+ / MBPP / MBPP+。
3. 汇总每层四个数据集的净损伤、原来通过而现在失败的题、恢复通过的题。
4. 自动覆盖 1→2 bit 增量预算的 50%、65%、80%、90%，不是固定某个模型的 BPW。
   每个预算默认 12 个候选提案：按层反馈排序、反馈/成本、反馈与 drift 混合、
   MLP/attention/MLP+V 模块组、反馈中心窗口，以及围绕已测最佳组合的局部交换。
   不硬编码 Qwen 的敏感层编号。相同 bit map 复用结果。
5. 每个候选组合实际跑 4data，以总通过数优先、最弱数据集通过率和更低占用破同分。
   层反馈只是搜索线索，不假设损伤可相加。最好的已测组合称为 oracle，但不保证全局最优。
6. 组合中的模块是否被选中作为标签；与 s32-t1024 calibration 特征、结构/成本/
   预算特征合并成训练表。不能把单层损伤复制成七个模块的真实因果标签。
7. 调用已有标准化 + `Linear(D,1)` + BCE 训练逻辑，保存全局预算条件 logistic
   classifier。删除 Qwen 的手工 core/edge 区域特征和 `calib_calls/elem_count/token_count`。
   留一预算标签预测是诊断，不是独立下游任务泛化成绩。
8. 在相同训练表上固定比较原版 logistic BCE、logistic BCE+ranking、MLP BCE+ranking。
   训练检查与独立 profile 导出共用 allocator；不自动根据训练拟合结果替换基线。

选中一层部分模块 → 只替换对应线性模块；选中全部七个 → 替换整个 donor block，
包括其 LayerNorm。逐层降级时整个层来自 1-bit，其他层、embedding、lm_head 来自
2-bit。组合搜索则以 1-bit 为起点恢复模块，沿用 Qwen 的同一条件替换规则。
字节预算计算也包含完整 block 的非线性部分差额。训练预算是 checkpoint 字节估计，
不等于 CUDA 峰值显存。

4data 在本 pipeline 中是任务反馈/开发数据，不是未见测试集；最终另用未参与搜索的
基准检验泛化。四套评测的加权汇总沿用历史口径，不表示 963 道相互独立的题。

## Run

### Mistral-7B-Instruct-v0.3

配置为 `configs/mistral7b_v03_code.json`，使用正式 1-bit/2-bit HF checkpoint 和
Mistral tokenizer 生成的 Magicoder cache。复用同一反馈、搜索、训练及 allocator
实现，不使用 Llama/Qwen 的 selector 权重或手工层编号。

Mistral 的四个正式代码 runner 保持原提示词、生成长度和执行评分；只在输入已含
原生 BOS 时避免再添加 BOS，输出按完整 token 上下文解码后取后缀，防止单独解码
生成部分时丢失第一个缩进空格。其他模型沿用原有 tokenization/decode 调用。

```bash
python -m analyse.selector_training_pipeline \
  --config analyse/selector_training_pipeline/configs/mistral7b_v03_code.json --plan-only

python -m analyse.selector_training_pipeline \
  --config analyse/selector_training_pipeline/configs/mistral7b_v03_code.json \
  --gpus 0,1,2 --workers-per-gpu 2 --smoke

python -m analyse.selector_training_pipeline \
  --config analyse/selector_training_pipeline/configs/mistral7b_v03_code.json \
  --gpus 0,1,2 --workers-per-gpu 2 \
  2>&1 | tee analyse/selector_training_pipeline/logs/mistral7b_v03_code.log
```

smoke 单独写入 `runs/mistral7b_v03_code-smoke/`；重复运行 smoke 使用 `--resume`。
正式目录为 `runs/mistral7b_v03_code/`，只跑 smoke 不会训练 selector。
训练四个预算来自当前模型 1→2 bit 增量字节预算的相同比例，并非 Llama 的 BPW。
完整训练后使用 `variants/mlp_rank/selector.json` 对齐现有 MLP 主线；保留其他
固定版本作为诊断，不根据测试结果自动选权重。正式评测预算在导出 profile 时指定。

冻结 Mistral selector 后，正式验证 profile 为：
`eval/profiles/sensitivity/mistral7b_v03_aqlm_selector_validation.sh`。
它包含 FP16、完整 1-bit/2-bit、MLP target 2.17/2.35/2.54/2.66/2.75，
以及 target 2.35/2.66 各三个随机对照（预先固定实际 seed 1/2/3），共 14 组。
MLP 和随机分配分别保存在同目录的 `mistral7b_v03_aqlm_pipeline_selector.sh`
和 `mistral7b_v03_aqlm_random_modules.sh`，计划位于本目录 `plans/`。
随机数初始化沿用历史 `random.Random(f"{seed}:{target_bpw:.6f}")`；trial 0/1/2
只是显示编号。两种分配都按全部七个模块选中时整层替换的同一规则加载。

4data 和 BigCodeBench 使用同一 profile，不重新打分、抽样或重训。
两者在不同输出目录保存结果；4data 的量化 baseline 已在训练 pipeline 内测过，
本验证 profile 会在标准 `eval/outputs/` 下重新记录，不自动复用训练目录。
4data 仍是开发反馈；BigCodeBench 才是未参与这次搜索的独立验证。
Target BPW 是预算上限，不是实际 BPW，不能把取整后的 target 当作原训练预算。

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
MODEL_PROFILE=eval/profiles/sensitivity/mistral7b_v03_aqlm_selector_validation.sh \
FORCE_RERUN=0 LIMIT= RUN_FILTER= bash eval/batch/run_4data.sh

CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
MODEL_PROFILE=eval/profiles/sensitivity/mistral7b_v03_aqlm_selector_validation.sh \
FORCE_RERUN=0 LIMIT= RUN_FILTER= bash eval/batch/run_bigcodebench.sh

CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
python eval/utils/model_size_report.py \
  --profile eval/profiles/sensitivity/mistral7b_v03_aqlm_selector_validation.sh \
  --output eval/outputs/model_size/mistral7b_v03_aqlm_selector_validation.csv \
  --json-output eval/outputs/model_size/mistral7b_v03_aqlm_selector_validation.json \
  --local-files-only --measure-runtime-load
```

BPW 对照以 `loaded tensor bpw` 实测列为准；`dtype_theoretical` 的 16-bit
估算不是 AQLM 的真实加载占用。生成分配和 BPW 静态检查不等于已完成 GPU 测评。

### Llama/Qwen

在 CodeSensiQuant 根目录、项目环境中执行。默认配置使用现有正式 Llama 量化
checkpoint 和已有 drift，不使用旧 adapter、causal ranker 或 Qwen selector 权重。

先检查本地输入和自动预算，不加载模型、不启动 GPU 测评：

```bash
python -m analyse.selector_training_pipeline --plan-only
```

先做 smoke：原始 2-bit 加第 0、中间、最后一层三个降级模型，每个数据集前两题。
单独写入 `runs/llama3_8b_code-smoke/`，不会训练或覆盖正式 selector：

```bash
mkdir -p analyse/selector_training_pipeline/logs
CUDA_VISIBLE_DEVICES=0 python -m analyse.selector_training_pipeline --smoke \
  2>&1 | tee analyse/selector_training_pipeline/logs/llama3_8b_code_smoke.log
```

完整一键训练，示例使用 GPU 0、1、2，每卡最多两个测评进程；不需要指定最终测评 BPW：

```bash
python -m analyse.selector_training_pipeline \
  --config analyse/selector_training_pipeline/configs/llama3_8b_code.json \
  --gpus 0,1,2 \
  --workers-per-gpu 2 \
  2>&1 | tee analyse/selector_training_pipeline/logs/llama3_8b_code.log
```

单卡一个进程则去掉 `--gpus`，通过 `CUDA_VISIBLE_DEVICES=0` 指定 GPU。多卡参数是
物理 GPU 编号，每个进程只看到其分配的一张卡。`--workers-per-gpu` 默认 1，设为
2 必须显式指定 `--gpus`，不重复填写 GPU 编号。空闲 worker 从共享队列领取下一个
模型配置，相同配置不会被同时测两次；错误后停止领取新任务，已启动任务结束后报错。
baseline 和所有逐层降级配置放入同一个共享队列，启动时即可运行两个 baseline 和
四个逐层配置，共六个进程；任务完成的 worker 立即领取下一个配置。逐层评测本身
不依赖 baseline 的结果，只在全部完成后统一计算层排名。待评测配置不足时不强制
占满六个并发位。组合搜索每轮四个训练预算，最多四个进程，仍按轮同步等待真实
反馈，不提前生成依赖上一轮结果的候选，避免调度快慢改变候选和训练标签。
`--plan-only` 的 `initial_feedback_jobs` 和 `max_initial_feedback_parallelism`
分别显示共享队列大小及其并发上限。评测参数、每模型四套数据集顺序、替换规则和
训练方法不变；已完成的单项测评仍按原规则跳过。修改前启动的旧 run 仍受代码
指纹检查保护，不会默默忽略实现变化后混用结果。
默认最多 82 个不同模型配置、每项 963 个
任务；其中 34 个 baseline/逐层配置、最多 48 个组合提案。去重会减少实际任务数。
这是长时间任务，不能按上次 64 道 MBPP 少量反馈实验估算耗时。

中断续跑：

```bash
python -m analyse.selector_training_pipeline --gpus 0,1,2 --workers-per-gpu 2 --resume \
  2>&1 | tee -a analyse/selector_training_pipeline/logs/llama3_8b_code.log
```

各模型各数据集的日志/结果都在 `runs/llama3_8b_code/feedback/`；终端打印进度与日志
位置。完整有效结果直接跳过，未完成题使用正式 runner 的 resume。磁盘写满造成的
JSONL 尾部残行只截掉最后无效记录；不删除有效题目，内部损坏或重复结果直接报错。
输入配置、代码、calibration 文件、tokenizer 和 checkpoint 元数据改变时拒绝混跑。
checkpoint 指纹使用配置 SHA256 和权重文件尺寸/mtime，不对全部大权重文件做 SHA256。
同一 work directory 有运行锁，拒绝同时启动第二个训练/续跑进程；进程退出后锁自动释放。
续跑可改变 GPU 和 worker 数量，但不能改变训练配置、模型或实现代码。

## Default Training Parameters

- `feature_samples=32`、`feature_tokens_per_sample=1024`：收集模块 drift 的校准规模，
  不是任务反馈题数；默认复用已经匹配正式 checkpoint 的完整 cache。
- `training_budget_fractions=[0.50,0.65,0.80,0.90]`：模型自身 1→2 bit 增量字节预算的
  四个位置，不是指定最终部署预算。当前 Llama 对应约 3.5179 / 3.6833 / 3.8486 / 3.9588 BPW。
- `candidates_per_budget=12`：每预算八个初始化提案、四个局部搜索提案。适合首版有限
  搜索，不保证找到最优组合；提高该值会增加真实 4data 推理，而不是只增加分类器训练。
- `epochs=1000`、`lr=0.05`、`weight_decay=0.001`、`seed=0`：沿用已有标准化 logistic
  classifier 的训练设置，训练在 CPU 上进行，不是 AQLM 的量化/finetune 参数。
- 正式反馈使用全部四套评测：164 / 164 / 257 / 378 项；不继承 smoke 的两题限制。
  保持原 runner 的 greedy generation、提示词和测试规则，HE/HE+ 上限 1024 token，
  MBPP/MBPP+ 上限 512 token。无效生成代码记为失败，不因 Parser stack overflow 中断。

训练默认只输出 896 行预算条件标签，重复预算下的同一模块并非独立样本。
增加 epochs 不能弥补组合搜索覆盖不足；完成后需另测 classifier 实际产生的分配，
不能仅凭训练 AUC 或八条 smoke 通过率宣称优于随机对照。

## Outputs

- `selector.json`：正式训练权重，兼容 `analyse/learnable_selector/select_aqlm_learnable.py`。
- `variants/`：三种固定训练版本及其实际分配差异、留一预算诊断；新增版本使用本目录
  `export.py`，不通过仅支持旧 logistic JSON 的历史导出入口。
- `report.md`：训练预算、oracle 实测成绩、标签诊断和方法边界。
- `layer_feedback.json`：baseline、各层降级损伤与逐题变化。
- `search.json`、`oracle_labels.json`：内部搜索过程与监督标签来源；不是最终用户分配 plan。
- `calibration_features.json`、`training_table.jsonl`：可复现的特征和训练表。
- `context.json`、`completed.json`：运行身份、完成记录和最终权重 SHA256。

四个预算产生 Llama `4 × 32 × 7 = 896` 行训练数据。权重训练完成不代表下游效果
已验证：以后独立调用 allocator 时仍应按 `score/sqrt(cost)` 生成分配，并测评最终
classifier 产生的组合；分类器标签 AUC 高不等于代码 pass@1 高。

## Frozen Llama Selector Evaluation

`eval/profiles/sensitivity/llama3_8b_instruct_aqlm_pipeline_selector.sh` 测评本次 pipeline
训练后的实际 classifier 分配，不是 oracle 搜索组合，也不是旧 MBPP 小样本 selector。
共九个 target，不重复包含两组完整 1-bit/2-bit baseline。使用 `hybrid`，即
`score/sqrt(module_delta_bytes)`，继续采用部分模块替换、全七模块时整层替换的规则。

| Target BPW | Estimated allocated BPW | 2-bit modules |
| --- | --- | --- |
| 3.0700 | 3.0685 | 36 |
| 3.517932168774193 | 3.5178 | 145 |
| 3.5915 | 3.5903 | 159 |
| 3.6832635896829045 | 3.6827 | 173 |
| 3.7500 | 3.7475 | 183 |
| 3.8485950105916156 | 3.8435 | 197 |
| 3.8761 | 3.8686 | 200 |
| 3.9588159578640894 | 3.9521 | 210 |
| 4.0000 | 3.9939 | 215 |

3.07 对应约 9.4% 的 1→2 bit 额外字节预算，是靠近 1-bit 的边界测试，
不是 3.07-bit 均匀量化。3.07 和 4.00 是训练预算范围之外的外推，不截断预算输入。
其余新增点在训练范围内插值。实际分配预算因模块不可拆分而可能低于 target；
最终比较应使用 BPW 统计结果。4data 参与过训练和搜索，本次仍属于开发集评估，
不能作为独立泛化成绩。

重新生成 plan 和 profile（会覆盖同名生成文件，不改训练权重）：

```bash
python analyse/learnable_selector/select_aqlm_learnable.py \
  --table analyse/selector_training_pipeline/runs/llama3_8b_code/training_table.jsonl \
  --model analyse/selector_training_pipeline/runs/llama3_8b_code/selector.json \
  --base-dir quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor-dir quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --target-bpw 3.07 \
  --target-bpw 3.517932168774193 \
  --target-bpw 3.5915 \
  --target-bpw 3.6832635896829045 \
  --target-bpw 3.75 \
  --target-bpw 3.8485950105916156 \
  --target-bpw 3.8761 \
  --target-bpw 3.9588159578640894 \
  --target-bpw 4.00 \
  --sort-by hybrid \
  --profile-name llama3_8b_instruct_aqlm_pipeline_selector \
  --run-prefix llama3-8b-instruct-aqlm-pipeline-selector \
  --output-profile eval/profiles/sensitivity/llama3_8b_instruct_aqlm_pipeline_selector.sh \
  --output-plan analyse/selector_training_pipeline/plans/llama3_8b_instruct_aqlm_pipeline_selector.json
```

完整 4data（在已激活的项目环境、repo 根目录运行）：

```bash
mkdir -p eval/logs/batch eval/outputs/model_size
set -o pipefail
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
FORCE_RERUN=0 LIMIT= RUN_FILTER= \
MODEL_PROFILE=eval/profiles/sensitivity/llama3_8b_instruct_aqlm_pipeline_selector.sh \
bash eval/batch/run_4data.sh \
  2>&1 | tee -a eval/logs/batch/llama3_8b_instruct_aqlm_pipeline_selector.log
```

BPW 与实际模型加载显存统计（另行运行，不与测评争用同一张卡）：

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 \
python eval/utils/model_size_report.py \
  --profile eval/profiles/sensitivity/llama3_8b_instruct_aqlm_pipeline_selector.sh \
  --output eval/outputs/model_size/llama3_8b_instruct_aqlm_pipeline_selector.csv \
  --json-output eval/outputs/model_size/llama3_8b_instruct_aqlm_pipeline_selector.json \
  --local-files-only \
  --measure-runtime-load
```

默认保留完整题目记录，中断后使用相同测评命令继续；不设置 `FORCE_RERUN=1`。
首次生成九组 profile 后未自动启动 GPU 测评或加载统计。

## Allocator-Aligned Three-Way Comparison

旧 Llama 搜索结果和原版 selector 均保留。无需重新量化、收集 drift 或跑逐层反馈。
对已完成的 run，使用 CPU 入口在**新目录**训练：

```bash
python -m analyse.selector_training_pipeline.retrain \
  --source-run analyse/selector_training_pipeline/runs/llama3_8b_code \
  --output-dir analyse/selector_training_pipeline/runs/llama3_8b_code-aligned \
  --threads 2
```

该命令已经运行完成，不必在同一目录再运行；现有输出目录会被拒绝覆盖。需要复现时
指定新的 output directory。它检查 source 完成标记、原权重 SHA256、checkpoint
元数据、calibration cache，并从保存的 oracle/calibration 重建训练表核对。
不会调用任何 GPU runner，也不会修改旧 source run。代码改变后不要用旧完整 pipeline
的 `--resume` 接着跑；旧 context 的实现指纹会拒绝这种混跑，改用上述重训练入口。

| 固定版本 | 模型 | 目标 |
| --- | --- | --- |
| `logreg_bce` | 原版 `Linear(46,1)` + sigmoid | 原冻结权重直接复制，不重新选择原版 checkpoint |
| `logreg_rank` | `Linear(46,1)` + sigmoid | 分类 BCE + 预算内 pairwise ranking |
| `mlp_rank` | `Linear(46,32)` + tanh + `Linear(32,1)` + sigmoid | 同样的 BCE + ranking |

维数随输入模型的训练表变化，46 是当前 Llama 的维数，不硬编码层号或架构名称。
allocator 仍然使用 `score/sqrt(module_delta_bytes)`，放得下就升级、放不下就跳过；
统一字节取整、整层额外成本和同分时的模块键排序。部分选中换线性模块、七个全选
换整个 block 的规则不变。Qwen 的旧训练、导出脚本、权重和 profile 不受修改。

两个新增版本的目标为：

```text
u_i = log(sigmoid(logit_i)) - 0.5 * log(cost_i / median_cost)
L_rank = mean_budget mean_(selected i, unselected j) softplus((0.1 - (u_i-u_j)) / 0.2)
L = class-weighted BCE + 1.0 * L_rank
```

`u_i` 的排序与正式 allocator 的 `score/sqrt(cost)` 完全相同。所有正负配对只在
同一个训练预算内比较。median_cost 只移去公共常数，不改变优先级。标签来自实测
组合的 membership，不是假装已获得每个模块的独立因果增益。

固定 seed=0、weight_decay=0.001、1000 步；logistic lr=0.05、MLP lr=0.01。
每 25 步及最后一步调用真实 allocator，优先保留训练预算下 FN+FP 总数最少的
checkpoint，同分时比较总 loss。不做额外超参数搜索。另做留一预算训练，标准化
只由三个训练预算计算，checkpoint 不根据被留出的预算选择。

本次 CPU 分配检查结果如下，数字为相对该预算最佳实测组合的 **FN+FP**：

| Target BPW | 原 logistic BCE | logistic + ranking | MLP + ranking |
| --- | ---: | ---: | ---: |
| 3.517932169 | 69 | 56 | 5 |
| 3.683263590 | 30 | 36 | 4 |
| 3.848595011 | 16 | 17 | 0 |
| 3.958815958 | 18 | 20 | 0 |

MLP 在两个较高训练预算逐模块复现了已有组合，能对应到历史实测的 311/963、
384/963；这不是新跑的 MLP 测评成绩。留一预算仍存在误差，尤其低预算不稳定，
不能把训练组合拟合成功当成新预算、新模型或未见任务的性能保证。线性排序版
没有稳定改善，暂保留用于对照，最终是否精简由真实任务测评决定。

输出目录中每个版本有 `selector.json`、`audit.json`；总表为 `comparison.json`、
`report.md`。对新模型完整运行 pipeline 时同样会在 `variants/` 自动生成三版，
无需为 Llama 单独维护训练分支。

当前主实验 profile 覆盖两个新增版本的八个预算，共十六组：

| Target BPW | 用途 |
| --- | --- |
| 3.10 | 接近 1-bit 的能力恢复边界；低于训练预算范围 |
| 3.517932168774193 | 精确沿用原训练低预算 target，不改成 3.52 |
| 3.60 | 与新 random 低预算对照一致 |
| 3.75 | 第一版 selector 在相同 target 下已有 237/963，可作版本对照 |
| 3.8485950105916156 | 原训练中高预算及第一版 MBPP 异常点的精确对照，旧简称 3.8486 |
| 3.85 | 中间折中点，同时与新 random 高预算对照一致 |
| 3.9588159578640894 | 精确沿用原训练/第一版高预算 target，不改成 3.96 |
| 4.00 | 接近完整 2-bit；略高于训练预算范围 |

Target 是运行前设定的预算上限，不是模型实际加载 BPW。四个主线预算仍为
3.10/3.60/3.85/4.00；专门用于历史对齐的预算保留原始精度，3.75 本来就是精确的
第一版 target。profile 注释分别写出 `target_bpw` 和 `estimated_bpw`，后者是存储估计，
最终结果另列 `model_size_report.py` 的 loaded tensor BPW。
高预算 target 为 3.9588159578640894，原训练组合的估计 BPW 为 3.957351851275661，
第一版实际加载 BPW 约为 3.9520；三者不是同一个量，不能拿实际值替代原 target。
当前 MLP 在这个精确 target 下恢复为 202 模块，bit map 与原训练组合一致。
这不是新测成绩；其他配置需正式测评。主线 target 3.85 不冒称与旧 target
3.8485950105916156 完全相同，复用历史成绩必须额外核对 bit map 和 checkpoint。

原版九组结果保持不变，不加入本 profile 重复跑。重新导出命令：

```bash
python -m analyse.selector_training_pipeline.export \
  --source-run analyse/selector_training_pipeline/runs/llama3_8b_code \
  --comparison-dir analyse/selector_training_pipeline/runs/llama3_8b_code-aligned \
  --variant logreg_rank --variant mlp_rank \
  --target-bpw 3.10 --target-bpw 3.517932168774193 --target-bpw 3.60 --target-bpw 3.75 \
  --target-bpw 3.8485950105916156 --target-bpw 3.85 \
  --target-bpw 3.9588159578640894 --target-bpw 4.00 \
  --target-decimals 2 --preserve-exact-target-labels \
  --profile-name llama3_8b_instruct_aqlm_pipeline_selector_aligned \
  --run-prefix llama3-8b-instruct-aqlm-pipeline-selector-aligned \
  --output-profile eval/profiles/sensitivity/llama3_8b_instruct_aqlm_pipeline_selector_aligned.sh \
  --output-plan analyse/selector_training_pipeline/plans/llama3_8b_instruct_aqlm_pipeline_selector_aligned.json \
  --overwrite
```

不传 `--variant` 时导出全部三版；可以显式只选一版。完整 pipeline 新 run 的
`--comparison-dir` 使用其 `variants/`。导出不读取选中标签来决定模块，只用特征、
冻结权重及成本；plan 另标注是否与历史已测 oracle bit map 相同，供人工复用结果。

新 random profile 仍为六组：target 3.60/3.85，每个预算展示 trial 0/1/2，对应真实
seed 1/2/3。预算和随机初始化字符串改变后是另一批配置，原始 seed0/1/2 批次保留在
`tmp/random/llama3_seed0_1_2_20261023_002610/`，中途停止的旧预算运行已清理，
记录在 `tmp/random/cleanup_records/`。新随机对照的生成命令：

```bash
python analyse/sensitivity_selector/select_aqlm_baselines.py \
  --base-dir quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor-dir quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --target-bpw 3.60 --target-bpw 3.85 --target-decimals 2 \
  --strategy random_modules --random-seed 1 --random-seed 2 --random-seed 3 \
  --random-trial-labels --experiment-tag llama3-main20261023-seeds1-2-3 \
  --profile-name llama3_8b_instruct_aqlm_random_modules \
  --run-prefix llama3-8b-instruct-aqlm-random-modules-main20261023 \
  --output-profile eval/profiles/sensitivity/llama3_8b_instruct_aqlm_random_modules.sh \
  --output-plan analyse/calibration_selector/plans/llama3_8b_instruct_aqlm_random_modules.json
```

测试当前 selector 的全部十六组（不筛选 target/variant），不会自动启动：

```bash
mkdir -p eval/logs/batch eval/outputs/model_size
set -o pipefail
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
FORCE_RERUN=0 LIMIT= RUN_FILTER= \
MODEL_PROFILE=eval/profiles/sensitivity/llama3_8b_instruct_aqlm_pipeline_selector_aligned.sh \
bash eval/batch/run_4data.sh \
  2>&1 | tee -a eval/logs/batch/llama3_8b_instruct_aqlm_pipeline_selector_aligned.log
```

random 六组和 selector 十六组使用两个独立临时脚本。
每个脚本均使用 GPU 0/1，每卡两进程；可在两个终端同时运行，合计每卡四进程：

```bash
FORCE_RERUN=0 bash /data/vlm/jlk/Quant/tmp/run_llama3_random_modules_gpu01_2proc.sh

FORCE_RERUN=0 bash /data/vlm/jlk/Quant/tmp/run_llama3_pipeline_selector_aligned_gpu01_2proc.sh
```

工作目录分别为 `/data/vlm/jlk/Quant/tmp/llama3_random_modules_gpu01_2proc` 和
`/data/vlm/jlk/Quant/tmp/llama3_pipeline_selector_aligned_gpu01_2proc`。
完成后分别合并到 `eval/logs/batch/llama3_8b_instruct_aqlm_random_modules.log` 和
`eval/logs/batch/llama3_8b_instruct_aqlm_pipeline_selector_aligned.log`。
不设置 LIMIT/RUN_FILTER，保持完整 4data。首次若需显式从头开始可用 FORCE_RERUN=1；
中断后使用 0。脚本分别检查六组 random 和十六组 selector 不重不漏，
仅锁定各自工作目录和合并日志，防止同一脚本重复启动；不限制两个脚本同时运行。
仅 dry-run、从未产生 worker 日志或状态的工作目录允许刷新分片快照；已有测评历史
且 profile/协议改变时仍拒绝混跑，需要指定新 WORK_DIR。

十六组 selector 参数/BPW 统计，另行运行，不与测评争用同一卡：

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 \
python eval/utils/model_size_report.py \
  --profile eval/profiles/sensitivity/llama3_8b_instruct_aqlm_pipeline_selector_aligned.sh \
  --output eval/outputs/model_size/llama3_8b_instruct_aqlm_pipeline_selector_aligned.csv \
  --json-output eval/outputs/model_size/llama3_8b_instruct_aqlm_pipeline_selector_aligned.json \
  --local-files-only --measure-runtime-load
```

## Llama BigCodeBench Independent Evaluation

`eval/profiles/sensitivity/llama3_8b_instruct_aqlm_bigcodebench_generalization.sh` 复用冻结的
FP16、正式 AQLM 1-bit/2-bit、`mlp_rank` target 3.85，以及相同 target 下现有
random trial 0/1/2（真实 seed 1/2/3），共七组。不重新抽样 random、不重新训练
selector、不根据 BigCodeBench 结果调整分配。模型 spec 与对应 4data profile 完全一致。
Target 3.85 是预算上限，不是实际加载 BPW；以单独统计的 loaded tensor BPW 为准。

沿用 Qwen 的 `run_bigcodebench.sh` 与 `bigcodebench.yaml`：完整 BigCodeBench-Instruct、
数据版本 v0.1.4、greedy 生成、1280 token 上限和现有执行环境；不切换官方执行器或
排除 missing_dependency 题目。代码编译检查与 4data 一样，将过度嵌套等无法编译的
候选记为失败，避免因解析异常中断整轮。没有在配置阶段启动模型生成或任务执行。

```bash
mkdir -p eval/logs/batch eval/outputs/model_size
set -o pipefail
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
FORCE_RERUN=0 LIMIT= RUN_FILTER= \
MODEL_PROFILE=eval/profiles/sensitivity/llama3_8b_instruct_aqlm_bigcodebench_generalization.sh \
bash eval/batch/run_bigcodebench.sh \
  2>&1 | tee -a eval/logs/batch/llama3_8b_instruct_aqlm_bigcodebench_generalization.log

CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 \
python eval/utils/model_size_report.py \
  --profile eval/profiles/sensitivity/llama3_8b_instruct_aqlm_bigcodebench_generalization.sh \
  --output eval/outputs/model_size/llama3_8b_instruct_aqlm_bigcodebench_generalization.csv \
  --json-output eval/outputs/model_size/llama3_8b_instruct_aqlm_bigcodebench_generalization.json \
  --local-files-only --measure-runtime-load
```

结果写入 `eval/outputs/bigcodebench/instruct/<原 run_name>/`，不会覆盖 4data 的结果。
中断后仍用 FORCE_RERUN=0 续跑；只有明确需要重生成全部题目时才使用 1。

## Reuse Qwen Labels For MLP

已有 Qwen 标签可以直接用于同一 `mlp_rank` 实现，不重新量化、收集 drift 或搜索
任务反馈，也不训练另外两个版本。仍然使用原 Qwen 标签；这不是重新运行了一次
Llama 的完整反馈采集 pipeline。原 logistic 权重、plan、profile 和历史结果保持不变。

```bash
python -m analyse.selector_training_pipeline.train_from_table \
  --reference-plan analyse/calibration_selector/plans/qwen25_coder_14b_instruct_aqlm_calibration_selector_s32_t1024.json \
  --output-dir analyse/selector_training_pipeline/runs/qwen25_coder_14b_code-mlp_rank \
  --output-profile eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_mlp_selector.sh \
  --output-plan analyse/selector_training_pipeline/plans/qwen25_coder_14b_instruct_aqlm_mlp_selector.json \
  --profile-name qwen25_coder_14b_instruct_aqlm_mlp_selector \
  --run-prefix qwen25-coder-14b-instruct-aqlm-mlp-selector
```

该命令只进行 CPU 训练和配置导出，输出路径必须是新路径。目标预算沿用参考 plan
与训练表的四档 2.60/3.20/3.30/3.48，不自动增加预算。输入表与 checkpoint 模块
成本、预算特征、标签覆盖均会核对。采用与 Llama 一致的特征筛选，去掉六个 Qwen
core/edge 标记和三个校准计数特征，当前得到 46 维输入、32 单元 tanh 隐藏层。
训练使用相同 `fit(..., variant="mlp_rank")`，1000 步、seed=0、lr=0.01、
weight_decay=0.001，BCE + 成本感知排序损失，按实际 allocator 的训练 bit map
差异选择权重。训练标签和校准统计没有改变，不承诺任务性能必然优于原 logistic。

| Target BPW | Estimated Allocated BPW | 2-bit Modules | Training Label FN / FP |
| --- | --- | --- | --- |
| 2.60 | 2.599271 | 15 | 0 / 6 |
| 3.20 | 3.199624 | 183 | 0 / 4 |
| 3.30 | 3.299749 | 205 | 0 / 2 |
| 3.48 | 3.479999 | 288 | 0 / 2 |

上表是分配检查，不是 pass@1；估计 BPW 不等于实际加载张量 BPW 或显存峰值。
四个配置均不同于原 logistic，需要正式测评，不能复用原版分数。

```bash
mkdir -p eval/logs/batch eval/outputs/model_size
set -o pipefail
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
FORCE_RERUN=0 LIMIT= RUN_FILTER= \
MODEL_PROFILE=eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_mlp_selector.sh \
bash eval/batch/run_4data.sh \
  2>&1 | tee -a eval/logs/batch/qwen25_coder_14b_instruct_aqlm_mlp_selector.log

CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 \
python eval/utils/model_size_report.py \
  --profile eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_mlp_selector.sh \
  --output eval/outputs/model_size/qwen25_coder_14b_instruct_aqlm_mlp_selector.csv \
  --json-output eval/outputs/model_size/qwen25_coder_14b_instruct_aqlm_mlp_selector.json \
  --local-files-only --measure-runtime-load
```

## New Model / Task

另存 JSON 配置，替换 `model_name`、`base_dir`、`donor_dir`、`calibration`、`work_dir`。
设置 `calibration_features` 为 `null` 会在 pipeline 内自动收集；已有 cache 必须覆盖
全部模块且模型/采样参数一致。预算按该模型实际大小自动换算。

任务通过 `tasks` 指定 runner、配置和完整题数。当前直接支持项目中采用相同
`--config`、`results.jsonl`、`summary.json` 接口的代码 runner。新增数学等任务时需
提供输出统一执行结果接口的 task adapter；本版不声称已经支持任意数据集或量化后端。

CPU 回归测试（不启动实际模型）：

```bash
python -m unittest discover -s analyse/selector_training_pipeline/tests -v
```

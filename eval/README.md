# CodeSensiQuant Evaluation Commands

本文档说明如何在 `eval/` 下运行 9 个代码评测集：

- HumanEval: `openai/openai_humaneval`
- HumanEval+: `evalplus/humanevalplus`
- MBPP: `google-research-datasets/mbpp`
- MBPP+: `evalplus/mbppplus`
- MultiPL-E: `nuprl/MultiPL-E`
- McEval: `Multilingual-Multimodal-NLP/McEval`
- BigCodeBench: `bigcode/bigcodebench`
- SWE-bench Verified: `SWE-bench/SWE-bench_Verified`
- SWE-bench Multilingual: `SWE-bench/SWE-bench_Multilingual`

前半部分给出“单独对一个模型测试一个数据集”的直接命令，不依赖批量入口脚本。后半部分给出按模型 profile 批量复现的脚本入口。

## 目录结构

```text
eval/
├── batch/          # smoke/full 批量入口
├── profiles/       # 模型矩阵 profile
├── utils/          # 数据集 runner、YAML 配置、official eval wrapper
├── postprocess/    # 旧版强后处理 HumanEval 备份
├── cache/          # 本地生成缓存，Git 忽略
├── logs/           # 运行日志，Git 忽略
└── outputs/        # 评测输出，Git 忽略
```

## 0. 通用约定

以下命令默认在项目根目录 `CodeSensiQuant/` 下执行。如果你当前在父目录 `Quant/`，先进入项目：

```bash
cd CodeSensiQuant
```

如果已经激活 `codesensiquant` 环境，直接使用 `python`。如果没有激活环境，可以把下面所有 `python` 替换成：

```bash
uv run python
```

单模型测试时建议统一设置变量，后续命令直接复用：

```bash
export CUDA_VISIBLE_DEVICES=0
export MODEL="Qwen/Qwen2.5-Coder-7B-Instruct"
export RUN_NAME="qwen25-coder-7b-instruct-fp16"
export DTYPE="fp16"
export QUANTIZATION="none"
export LIMIT=5
```

其中：

- smoke 测试：保留 `--limit "${LIMIT}"`。
- 正式完整测试：删除 `--limit "${LIMIT}"`。
- bnb int8：`DTYPE=fp16`，`QUANTIZATION=bnb_int8`。
- bnb nf4：`DTYPE=fp16`，`QUANTIZATION=bnb_nf4`。
- GPTQ 官方模型：设置 `MODEL` 为 GPTQ 模型路径，`DTYPE=auto`，`QUANTIZATION=none`。

示例：

```bash
export MODEL="Qwen/Qwen2.5-Coder-7B-Instruct-GPTQ-Int4"
export RUN_NAME="qwen25-coder-7b-instruct-gptq-int4"
export DTYPE="auto"
export QUANTIZATION="none"
```

### 日志和输出约定

本项目现在使用两类日志：

- `eval/logs/<dataset>/<run_name>.log`: Python runner 日志。对 HumanEval、MBPP、BigCodeBench 这类本地执行数据集，它同时包含生成和本地测试；对 MultiPL-E、McEval、SWE-bench 这类外部官方评测数据集，它只包含候选生成。
- `eval/logs/<dataset>/<subset_or_config>/<run_name>.official.log` 或 `eval/logs/<dataset>/<subset_or_config>/official_<profile>_<mode>.log`: Docker/official harness 日志。只有需要外部官方评测的数据集才有。

如果你在命令外层又加：

```bash
mkdir -p eval/logs/batch
... 2>&1 | tee eval/logs/batch/my_full_batch.log
```

这个外层日志会包含整个 batch 的所有 stdout/stderr，包括生成日志和 official eval 日志；它是便于观察长任务的总日志，不替代 `eval/logs/` 下的结构化 per-run 日志。

输出目录约定：

- 本地直接评测：`eval/outputs/<dataset>/<run_name>/`
- 带子集/配置的数据集：`eval/outputs/<dataset>/<subset_or_config>/<run_name>/`
- 外部官方评测结果：`eval/outputs/<dataset>_official_results/<profile>/<mode>/<subset_or_config>/...`
- 外部官方评测临时文件：`eval/cache/...`，不放在 `eval/outputs/`。

### 模型大小和权重占用统计

如果要比较 fp16/bf16、bnb、GPTQ 官方模型和自量化模型的参数量、checkpoint 体积和有效 bits-per-weight，可以使用：

```bash
python eval/utils/model_size_report.py \
  --profile eval/profiles/qwen25_coder_7b_instruct.sh \
  --output eval/outputs/model_size/qwen25_coder_7b_instruct.csv \
  --json-output eval/outputs/model_size/qwen25_coder_7b_instruct.json
```

默认模式不会完整加载模型，只根据模型 config、profile 和权重文件元信息统计。需要真实加载后的 tensor storage / CUDA memory 时，打开：

```bash
CUDA_VISIBLE_DEVICES=0 python eval/utils/model_size_report.py \
  --profile eval/profiles/qwen25_coder_7b_instruct.sh \
  --measure-runtime-load \
  --output eval/outputs/model_size/qwen25_coder_7b_instruct.runtime.csv \
  --json-output eval/outputs/model_size/qwen25_coder_7b_instruct.runtime.json
```

如果要统计尚未加入 profile 的单个模型，可以用 `--spec`，格式为 `run_name|model|dtype|quantization`：

```bash
python eval/utils/model_size_report.py \
  --spec "smoke-qwen25-coder-7b-instruct-gptq-int2-c4|quant/outputs/gptq/smoke-qwen25-coder-7b-instruct-gptq-int2-c4|auto|none"
```

只测某一类 run 可以加 `--run-name-glob`：

```bash
CUDA_VISIBLE_DEVICES=0 python eval/utils/model_size_report.py \
  --profile eval/profiles/qwen25_coder_7b_instruct.sh \
  --run-name-glob "*bnb*" \
  --measure-runtime-load
```

主要字段：

- `params_b`: 参数量，单位 billion。
- `checkpoint_weight_gib`: checkpoint 中权重文件体积，单位 GiB。
- `checkpoint_effective_bpw`: checkpoint 权重文件折算到每个参数的 bits-per-weight。
- `runtime_weight_estimate_gib`: 按 dtype 或 quantization 配置估算的运行时权重体积。
- `runtime_loaded_tensor_storage_gib`: `--measure-runtime-load` 后真实加载 tensor storage 体积。
- `runtime_loaded_tensor_storage_bpw`: 真实加载 tensor storage 折算的 bpw，比较 bnb int8/nf4 时优先看这个字段。
- `cuda_peak_memory_allocated_gib`: 加载期间 PyTorch CUDA peak allocated memory，主要用于观察加载峰值。

`bpw` 是 bits per weight。GPTQ 的实际 bpw 通常高于 nominal bits，因为还包含 scale、zero、group metadata 和未量化模块；bnb 默认估算值是理论下界，真实占用以 `runtime_loaded_tensor_storage_bpw` 为准。

## 1. HumanEval

smoke 测试：

```bash
mkdir -p eval/logs/humaneval

python eval/utils/run_humaneval.py \
  --config eval/utils/humaneval.yaml \
  --model "${MODEL}" \
  --dtype "${DTYPE}" \
  --quantization "${QUANTIZATION}" \
  --limit "${LIMIT}" \
  --output-dir "eval/outputs/humaneval/${RUN_NAME}" \
  --no-resume 2>&1 | tee "eval/logs/humaneval/${RUN_NAME}.log"
```

正式完整测试：删除上面命令中的 `--limit "${LIMIT}"`。

主要输出：

```text
eval/outputs/humaneval/<run_name>/summary.json
eval/outputs/humaneval/<run_name>/results.jsonl
eval/outputs/humaneval/<run_name>/candidates/
eval/logs/humaneval/<run_name>.log
```

## 2. HumanEval+

smoke 测试：

```bash
mkdir -p eval/logs/humanevalplus

python eval/utils/run_humanevalplus.py \
  --config eval/utils/humanevalplus.yaml \
  --model "${MODEL}" \
  --dtype "${DTYPE}" \
  --quantization "${QUANTIZATION}" \
  --limit "${LIMIT}" \
  --output-dir "eval/outputs/humanevalplus/${RUN_NAME}" \
  --no-resume 2>&1 | tee "eval/logs/humanevalplus/${RUN_NAME}.log"
```

正式完整测试：删除 `--limit "${LIMIT}"`。

## 3. MBPP

smoke 测试：

```bash
mkdir -p eval/logs/mbpp

python eval/utils/run_mbpp.py \
  --config eval/utils/mbpp.yaml \
  --model "${MODEL}" \
  --dtype "${DTYPE}" \
  --quantization "${QUANTIZATION}" \
  --limit "${LIMIT}" \
  --output-dir "eval/outputs/mbpp/${RUN_NAME}" \
  --no-resume 2>&1 | tee "eval/logs/mbpp/${RUN_NAME}.log"
```

正式完整测试：删除 `--limit "${LIMIT}"`。

## 4. MBPP+

smoke 测试：

```bash
mkdir -p eval/logs/mbppplus

python eval/utils/run_mbppplus.py \
  --config eval/utils/mbppplus.yaml \
  --model "${MODEL}" \
  --dtype "${DTYPE}" \
  --quantization "${QUANTIZATION}" \
  --limit "${LIMIT}" \
  --output-dir "eval/outputs/mbppplus/${RUN_NAME}" \
  --no-resume 2>&1 | tee "eval/logs/mbppplus/${RUN_NAME}.log"
```

正式完整测试：删除 `--limit "${LIMIT}"`。

## 5. BigCodeBench

当前脚本默认测试 `BigCodeBench-Instruct`，使用 `instruct_prompt`，适合 instruct/chat 模型。

smoke 测试：

```bash
mkdir -p eval/logs/bigcodebench/instruct

python eval/utils/run_bigcodebench.py \
  --config eval/utils/bigcodebench.yaml \
  --bcb-split instruct \
  --model "${MODEL}" \
  --dtype "${DTYPE}" \
  --quantization "${QUANTIZATION}" \
  --limit "${LIMIT}" \
  --output-dir "eval/outputs/bigcodebench/instruct/${RUN_NAME}" \
  --no-resume 2>&1 | tee "eval/logs/bigcodebench/instruct/${RUN_NAME}.log"
```

正式完整测试：删除 `--limit "${LIMIT}"`。

如果要测试 `BigCodeBench-Complete`，把 `--bcb-split instruct` 改成：

```bash
--bcb-split complete
```

并建议同时使用 base/completion 模型，或关闭 chat template 后重新设置配置。

注意：BigCodeBench 任务会调用较多 Python 第三方库。本地执行时如果缺依赖，`summary.json` 里的 `status_counts` 可能出现 `missing_dependency`。这种情况不是模型生成失败，而是当前 Python 环境不具备执行该任务的依赖。

额外输出：

```text
eval/outputs/bigcodebench/instruct/<run_name>/samples.jsonl
```

`samples.jsonl` 可用于后续接官方 `bigcodebench.evaluate`。

## 6. MultiPL-E

MultiPL-E 需要两步：

1. 使用本项目脚本生成候选代码。
2. 使用 MultiPL-E 官方 Docker 环境执行和统计。

### 6.1 配置官方仓库和 Docker 镜像

官方仓库建议放在：

```bash
../MultiPL-E
```

如果还没有 clone：

```bash
cd ..
git clone https://github.com/nuprl/MultiPL-E.git
cd CodeSensiQuant
```

拉取官方评测镜像并打本地 tag：

```bash
docker pull ghcr.io/nuprl/multipl-e-evaluation
docker tag ghcr.io/nuprl/multipl-e-evaluation multipl-e-eval
```

如果你的环境使用官方仓库自带构建方式，也可以在官方仓库里构建：

```bash
cd ../MultiPL-E/evaluation
make build
cd ../../CodeSensiQuant
```

后续命令默认使用：

```bash
export MULTIPLE_REPO="$(pwd)/../MultiPL-E"
export MULTIPLE_IMAGE="multipl-e-eval"
```

注意：当前通用 MultiPL-E 官方评测镜像不一定支持 Ada / Dart 子集；Clojure 子集在默认 `--network none`、非 root 容器运行方式下也会因为 Maven/Clojure 依赖缓存不可用而全部失败。项目 batch 脚本默认跳过 `humaneval-adb`、`humaneval-dart`、`humaneval-clj`、`mbpp-adb` 和 `mbpp-clj` 的候选生成与 official Docker eval。official summary/CSV 中不会包含这些子集。只有在你准备了兼容这些语言并预热依赖缓存的评测镜像后，才建议设置：

```bash
MULTIPL_E_SKIP_UNSUPPORTED_DATASETS=0
```

### 6.2 对单个 MultiPL-E config 测一个模型

smoke 示例使用 `humaneval-cpp`：

```bash
export MULTIPLE_DATASET="humaneval-cpp"
mkdir -p "eval/logs/multipl_e/${MULTIPLE_DATASET}"

python eval/utils/run_multipl_e.py \
  --config eval/utils/multipl_e.yaml \
  --dataset-name "${MULTIPLE_DATASET}" \
  --model "${MODEL}" \
  --dtype "${DTYPE}" \
  --quantization "${QUANTIZATION}" \
  --limit "${LIMIT}" \
  --output-dir "eval/outputs/multipl_e/${MULTIPLE_DATASET}/${RUN_NAME}" \
  --no-resume \
  --skip-execution 2>&1 | tee "eval/logs/multipl_e/${MULTIPLE_DATASET}/${RUN_NAME}.log"
```

正式测试单个 config：删除 `--limit "${LIMIT}"`。

### 6.3 转成官方输入格式

```bash
export MULTIPLE_OFFICIAL_INPUT="eval/outputs/multipl_e_official_inputs/manual/${MULTIPLE_DATASET}"

python eval/utils/export_multipl_e_official.py \
  --input-root "eval/outputs/multipl_e/${MULTIPLE_DATASET}" \
  --output-root "${MULTIPLE_OFFICIAL_INPUT}" \
  --run-name-glob "${RUN_NAME}" \
  --overwrite
```

### 6.4 使用 Docker 官方评测

```bash
export MULTIPLE_OFFICIAL_RESULT="eval/outputs/multipl_e_official_results/manual/${MULTIPLE_DATASET}"
mkdir -p "${MULTIPLE_OFFICIAL_RESULT}"

docker run \
  --rm \
  --user "$(id -u):$(id -g)" \
  --network none \
  -v "${PWD}/${MULTIPLE_OFFICIAL_INPUT}:/inputs:ro" \
  -v "${PWD}/${MULTIPLE_OFFICIAL_RESULT}:/outputs:rw" \
  "${MULTIPLE_IMAGE}" --dir /inputs --output-dir /outputs --recursive
```

建议保留 `--user "$(id -u):$(id -g)"`，否则 Docker 可能把结果文件写成 `nobody:nogroup`，下一次清理结果目录时会出现权限错误。

### 6.5 统计 pass@1

```bash
mapfile -t MULTIPLE_RESULT_DIRS < <(find "${MULTIPLE_OFFICIAL_RESULT}" -mindepth 2 -maxdepth 2 -type d | sort)
if [[ "${#MULTIPLE_RESULT_DIRS[@]}" -eq 0 ]]; then
  mapfile -t MULTIPLE_RESULT_DIRS < <(find "${MULTIPLE_OFFICIAL_RESULT}" -mindepth 1 -maxdepth 1 -type d | sort)
fi

python "${MULTIPLE_REPO}/pass_k.py" "${MULTIPLE_RESULT_DIRS[@]}" \
  | tee "${MULTIPLE_OFFICIAL_RESULT}/passk.csv"

python eval/utils/summarize_multipl_e_official.py \
  --result-root "${MULTIPLE_OFFICIAL_RESULT}" \
  --output "${MULTIPLE_OFFICIAL_RESULT}/summary.csv"
```

### 6.6 正式跑全部 MultiPL-E configs

如果手工运行，可以用一个临时 shell loop。下面只展示 config 列表位置，实际全量会耗时很久：

```bash
MULTIPLE_DATASETS=(
  humaneval-adb humaneval-clj humaneval-cpp humaneval-cs humaneval-d
  humaneval-dart humaneval-elixir humaneval-go humaneval-hs humaneval-java
  humaneval-jl humaneval-js humaneval-lua humaneval-ml humaneval-php
  humaneval-pl humaneval-r humaneval-rb humaneval-rkt humaneval-rs
  humaneval-scala humaneval-sh humaneval-swift humaneval-ts
  mbpp-adb mbpp-clj mbpp-cpp mbpp-cs mbpp-d mbpp-elixir mbpp-go
  mbpp-hs mbpp-java mbpp-jl mbpp-js mbpp-lua mbpp-ml mbpp-php
  mbpp-pl mbpp-r mbpp-rb mbpp-rkt mbpp-rs mbpp-scala mbpp-sh
  mbpp-swift mbpp-ts
)
```

对每个 `${MULTIPLE_DATASET}` 重复 6.2 到 6.5。使用 batch 脚本时，`humaneval-adb`、`humaneval-dart` 和 `mbpp-adb` 默认整体跳过，原因见 6.1。

## 7. McEval

McEval 覆盖多语言，建议候选生成和官方执行分开。当前项目脚本生成 `official_inputs`，官方 Docker 负责执行。

### 7.1 配置官方仓库和 Docker 镜像

官方仓库建议放在：

```bash
../McEval
```

如果还没有 clone：

```bash
cd ..
git clone https://github.com/MCEVAL/MCEVAL.git McEval
cd CodeSensiQuant
```

拉取官方镜像：

```bash
docker pull multilingualnlp/mceval
```

官方镜像存在两个已知问题：

- 缺少 `bs4`。
- Python3 版本较老，不支持 `shutil.copytree(..., dirs_exist_ok=True)`。

本项目的修复方式：

- `eval/utils/Dockerfile.mceval` 基于官方镜像安装 `python3-bs4`。
- `eval/utils/mceval_eval_wrapper.py` 在运行官方 `eval_all.py` 前补上旧 Python 兼容逻辑、UTF-8 文本读取、Erlang `module` 字段兼容，以及缺运行时语言过滤。

构建修复镜像：

```bash
mkdir -p /tmp/mceval-build-context

docker build \
  -f "$(pwd)/eval/utils/Dockerfile.mceval" \
  -t mceval-csq \
  /tmp/mceval-build-context
```

后续命令默认使用：

```bash
export MCEVAL_REPO="$(pwd)/../McEval"
export MCEVAL_IMAGE="mceval-csq"
```

注意：McEval 官方脚本会在仓库里的 `eval/tmp` 写临时文件。项目批量脚本不会使用 `../McEval/eval/tmp`，而是把本项目下的临时目录挂载到容器内：

```text
eval/cache/mceval_official_tmp/
```

这样可以避免官方仓库中历史 Docker 临时文件属于 `nobody:nogroup` 后导致后续评测权限错误。

注意：当前 `mceval-csq` 镜像并不包含所有 McEval 语言运行时。官方评测 wrapper 默认会在容器内检测缺失运行时，并跳过对应语言输入文件，使这些语言不进入分母。跳过清单写入每个 run 的：

```text
eval/outputs/mceval_official_results/<profile>/<mode>/<subset>/<run_name>/skipped_languages.json
```

如果要关闭自动跳过，设：

```bash
MCEVAL_SKIP_MISSING_RUNTIME_LANGS=0
```

如果要手动指定额外跳过语言，设：

```bash
MCEVAL_SKIP_LANGS="Go Swift Haskell"
```

### 7.2 生成 McEval 候选

默认 subset 是 `generation`。smoke 测试：

```bash
export MCEVAL_SUBSET="generation"
mkdir -p "eval/logs/mceval/${MCEVAL_SUBSET}"

python eval/utils/run_mceval.py \
  --config eval/utils/mceval.yaml \
  --subset "${MCEVAL_SUBSET}" \
  --model "${MODEL}" \
  --dtype "${DTYPE}" \
  --quantization "${QUANTIZATION}" \
  --limit "${LIMIT}" \
  --output-dir "eval/outputs/mceval/${MCEVAL_SUBSET}/${RUN_NAME}" \
  --no-resume 2>&1 | tee "eval/logs/mceval/${MCEVAL_SUBSET}/${RUN_NAME}.log"
```

正式完整测试：删除 `--limit "${LIMIT}"`。

可选 subset：

```text
generation
completion
explanation
```

### 7.3 使用修复后的 Docker 官方评测

```bash
export MCEVAL_RESULT_ROOT="eval/outputs/mceval_official_results/manual/${MCEVAL_SUBSET}/${RUN_NAME}"
export MCEVAL_TMP_ROOT="eval/cache/mceval_official_tmp/manual/${MCEVAL_SUBSET}/${RUN_NAME}"
rm -rf "${MCEVAL_RESULT_ROOT}"
rm -rf "${MCEVAL_TMP_ROOT}"
mkdir -p "${MCEVAL_RESULT_ROOT}"
mkdir -p "${MCEVAL_TMP_ROOT}"

docker run \
  --rm \
  --user "0:0" \
  --network none \
  -e LANG=C.UTF-8 \
  -e LC_ALL=C.UTF-8 \
  -e PYTHONIOENCODING=utf-8 \
  -e MCEVAL_SKIP_MISSING_RUNTIME_LANGS=1 \
  -v "${MCEVAL_REPO}:/workspace/MMCodeEval:rw" \
  -v "${PWD}/${MCEVAL_TMP_ROOT}:/workspace/MMCodeEval/eval/tmp:rw" \
  -v "${PWD}:/workspace/CodeSensiQuant:rw" \
  "${MCEVAL_IMAGE}" \
  bash -lc "cd /workspace/MMCodeEval/eval && mkdir -p tmp && python3 -u /workspace/CodeSensiQuant/eval/utils/mceval_eval_wrapper.py --result_path '/workspace/CodeSensiQuant/eval/outputs/mceval/${MCEVAL_SUBSET}/${RUN_NAME}/official_inputs' --save_path '/workspace/CodeSensiQuant/${MCEVAL_RESULT_ROOT}'; status=\$?; chown -R $(id -u):$(id -g) '/workspace/CodeSensiQuant/${MCEVAL_RESULT_ROOT}' /workspace/MMCodeEval/eval/tmp || true; exit \$status"
```

`mesg: ttyname failed` 是 Docker 非交互终端噪声，可以忽略。

评测成功后可以删除临时目录：

```bash
rm -rf "${MCEVAL_TMP_ROOT}"
```

### 7.4 汇总 McEval 官方结果

```bash
python eval/utils/summarize_mceval_official.py \
  --result-root "${MCEVAL_RESULT_ROOT}" \
  --output "${MCEVAL_RESULT_ROOT}/summary.csv"
```

## 8. SWE-bench Verified / Multilingual

SWE-bench 任务不是单文件代码补全，而是给定真实 GitHub issue，让模型生成可应用到仓库的 unified diff patch。当前项目使用 SWE-bench 官方 `create_text_dataset` 生成好的 `style-3 + oracle file_source` 文本数据；生成阶段直接读取 `text` 字段，不再现场 clone 仓库拼接 context，也不会把 gold patch 内容喂给模型。

已生成好的数据应保留在：

```text
eval/cache/swebench_text_datasets/SWE-bench__SWE-bench_Verified__style-3__fs-oracle
eval/cache/swebench_text_datasets/SWE-bench__SWE-bench_Multilingual__style-3__fs-oracle
```

如果这两个目录不存在，需要先用 SWE-bench 官方脚本生成一次。生成过程可能需要访问 GitHub 仓库，完成后后续模型测试不再需要这一步。

```bash
python -m swebench.inference.make_datasets.create_text_dataset \
  --dataset_name_or_path SWE-bench/SWE-bench_Verified \
  --splits test \
  --output_dir eval/cache/swebench_text_datasets \
  --prompt_style style-3 \
  --file_source oracle

python -m swebench.inference.make_datasets.create_text_dataset \
  --dataset_name_or_path SWE-bench/SWE-bench_Multilingual \
  --splits test \
  --output_dir eval/cache/swebench_text_datasets \
  --prompt_style style-3 \
  --file_source oracle
```

### 8.1 生成 SWE-bench Verified predictions

smoke 测试：

```bash
mkdir -p eval/logs/swebench/verified

python eval/utils/run_swebench.py \
  --config eval/utils/swebench_verified.yaml \
  --dataset-split test \
  --model "${MODEL}" \
  --dtype "${DTYPE}" \
  --quantization "${QUANTIZATION}" \
  --limit "${LIMIT}" \
  --output-dir "eval/outputs/swebench/verified/${RUN_NAME}" \
  --no-resume 2>&1 | tee "eval/logs/swebench/verified/${RUN_NAME}.log"
```

正式完整测试：删除 `--limit "${LIMIT}"`。

### 8.2 生成 SWE-bench Multilingual predictions

smoke 测试：

```bash
mkdir -p eval/logs/swebench/multilingual

python eval/utils/run_swebench.py \
  --config eval/utils/swebench_multilingual.yaml \
  --dataset-split test \
  --model "${MODEL}" \
  --dtype "${DTYPE}" \
  --quantization "${QUANTIZATION}" \
  --limit "${LIMIT}" \
  --output-dir "eval/outputs/swebench/multilingual/${RUN_NAME}" \
  --no-resume 2>&1 | tee "eval/logs/swebench/multilingual/${RUN_NAME}.log"
```

正式完整测试：删除 `--limit "${LIMIT}"`。

主要输出：

```text
eval/outputs/swebench/<verified|multilingual>/<run_name>/predictions.jsonl
eval/outputs/swebench/<verified|multilingual>/<run_name>/summary.json
eval/outputs/swebench/<verified|multilingual>/<run_name>/results.jsonl
eval/outputs/swebench/<verified|multilingual>/<run_name>/candidates/*.patch
eval/outputs/swebench/<verified|multilingual>/<run_name>/prompts/*.txt
```

其中 `predictions.jsonl` 是 SWE-bench 官方 harness 需要的格式：

```json
{"instance_id": "...", "model_name_or_path": "<run_name>", "model_patch": "diff ..."}
```

### 8.3 配置 SWE-bench 官方 harness

官方仓库建议放在：

```bash
../SWE-bench
```

你已经 clone 后，建议先安装一次官方包依赖：

```bash
uv pip install --no-build-isolation -e ../SWE-bench
```

SWE-bench 官方评测会调用 Docker，为每个 issue 构建/运行隔离环境。首次运行会很慢，也会占用较多 Docker 镜像空间。

### 8.4 对一个 predictions 文件跑官方评测

以 Verified 为例：

```bash
mkdir -p eval/logs/swebench/verified

DATASET_NAME="SWE-bench/SWE-bench_Verified" \
DATASET_SPLIT="test" \
PREDICTIONS_PATH="eval/outputs/swebench/verified/${RUN_NAME}/predictions.jsonl" \
RUN_ID="${RUN_NAME}_swebench_verified" \
REPORT_DIR="eval/outputs/swebench_official_results/manual/verified/${RUN_NAME}" \
bash eval/utils/run_swebench_official_eval.sh \
  2>&1 | tee "eval/logs/swebench/verified/${RUN_NAME}.official.log"
```

Multilingual 只需要改数据集和输出目录：

```bash
mkdir -p eval/logs/swebench/multilingual

DATASET_NAME="SWE-bench/SWE-bench_Multilingual" \
DATASET_SPLIT="test" \
PREDICTIONS_PATH="eval/outputs/swebench/multilingual/${RUN_NAME}/predictions.jsonl" \
RUN_ID="${RUN_NAME}_swebench_multilingual" \
REPORT_DIR="eval/outputs/swebench_official_results/manual/multilingual/${RUN_NAME}" \
bash eval/utils/run_swebench_official_eval.sh \
  2>&1 | tee "eval/logs/swebench/multilingual/${RUN_NAME}.official.log"
```

官方 harness 的逐实例日志仍在 `../SWE-bench/logs/run_evaluation/` 下；项目 wrapper 会把最终 summary 复制到 `REPORT_DIR/summary.json`，上面的 `*.official.log` 记录本次官方评测入口的完整 stdout/stderr。

常用官方评测参数：

```bash
SWEBENCH_MAX_WORKERS=4
SWEBENCH_TIMEOUT=1800
SWEBENCH_CACHE_LEVEL=env
SWEBENCH_CLEAN=false
```

## 9. 按模型 profile 批量复现

本节可以使用项目脚本。批量脚本位置：

```text
eval/batch/
```

模型矩阵 profile 位置：

```text
eval/profiles/
```

目前已有：

```text
eval/profiles/qwen25_coder_7b.sh
eval/profiles/qwen25_coder_7b_instruct.sh
eval/profiles/qwen25_coder_14b_instruct.sh
```

如果不设置 `MODEL_PROFILE`，默认使用：

```bash
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh
```

profile 含义：

- `qwen25_coder_7b.sh`: `Qwen/Qwen2.5-Coder-7B`
- `qwen25_coder_7b_instruct.sh`: `Qwen/Qwen2.5-Coder-7B-Instruct`
- `qwen25_coder_14b_instruct.sh`: `Qwen/Qwen2.5-Coder-14B-Instruct`

`qwen25_coder_7b_instruct.sh` 覆盖以下 11 个 run：

- fp32
- fp16
- bf16
- bnb_int8
- bnb_nf4
- Qwen 官方 GPTQ Int8
- Qwen 官方 GPTQ Int4
- self GPTQ Int4 Magicoder calibration
- self GPTQ Int8 Magicoder calibration
- self GPTQ Int4 C4 calibration
- self GPTQ Int8 C4 calibration

`qwen25_coder_7b.sh` 目前覆盖 fp32/fp16/bf16/bnb。`qwen25_coder_14b_instruct.sh` 目前覆盖 fp16/bf16/bnb/GPTQ 官方模型；14B 自量化路径需要量化完成后再加到 profile。

### 9.1 单数据集 smoke

```bash
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/smoke_humaneval.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/smoke_humanevalplus.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/smoke_mbpp.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/smoke_mbppplus.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/smoke_multipl_e.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/smoke_mceval.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/smoke_bigcodebench.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/smoke_swebench_verified.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/smoke_swebench_multilingual.sh
```

### 9.2 单数据集正式测试

```bash
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/run_humaneval.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/run_humanevalplus.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/run_mbpp.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/run_mbppplus.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/run_multipl_e.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/run_mceval.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/run_bigcodebench.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/run_swebench_verified.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/run_swebench_multilingual.sh
```

### 9.3 全部 smoke 串行复现

包含 MultiPL-E、McEval 和 SWE-bench 的官方 Docker 评测：

```bash
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/smoke_all.sh
```

### 9.4 全部正式串行复现

包含 HumanEval、HumanEval+、MBPP、MBPP+、MultiPL-E、McEval 和 BigCodeBench。SWE-bench 当前在 `run_all.sh` 中临时禁用，建议单独调度：

```bash
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/run_all.sh
```

`run_all.sh` 会在每个子脚本前后打印时间戳和耗时；如果某一步失败，会打印 `FAIL <dataset> ... exit=<code>` 后退出。

单独跑 SWE-bench：

```bash
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/run_swebench_verified.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/run_swebench_multilingual.sh
```

切换到 14B，只需要换 profile：

```bash
MODEL_PROFILE=eval/profiles/qwen25_coder_14b_instruct.sh bash eval/batch/smoke_all.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_14b_instruct.sh bash eval/batch/run_all.sh
```

切换到无 Instruct 后缀的 7B：

```bash
MODEL_PROFILE=eval/profiles/qwen25_coder_7b.sh bash eval/batch/smoke_all.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b.sh bash eval/batch/run_all.sh
```

### 9.5 常用批量复现环境变量

切换 GPU：

```bash
CUDA_VISIBLE_DEVICES=2 \
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh \
  bash eval/batch/smoke_all.sh
```

smoke 默认不 resume；如果要从已有 smoke 输出继续跑：

```bash
RESUME_SMOKE=1 \
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh \
  bash eval/batch/smoke_all.sh
```

切换 GPU 并只 resume fp16 smoke：

```bash
CUDA_VISIBLE_DEVICES=2 \
RESUME_SMOKE=1 \
RUN_FILTER="*fp16" \
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh \
  bash eval/batch/smoke_all.sh 2>&1 | tee eval/logs/batch/qwen25_coder_7b_instruct.log
```

只跑某个 run，例如只跑 fp16：

```bash
RUN_FILTER="*fp16" \
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh \
  bash eval/batch/smoke_all.sh
```

强制删除对应 output 后重跑：

```bash
FORCE_RERUN=1 \
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh \
  bash eval/batch/run_humaneval.sh
```

smoke 默认 `LIMIT=5`，可以改成 20：

```bash
SMOKE_LIMIT=20 \
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh \
  bash eval/batch/smoke_mbpp.sh
```

跳过 MultiPL-E/McEval 官方 Docker 评测，只生成候选：

```bash
RUN_OFFICIAL_EVAL=0 \
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh \
  bash eval/batch/smoke_multipl_e.sh

RUN_OFFICIAL_EVAL=0 \
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh \
  bash eval/batch/smoke_mceval.sh
```

只跑外部 official eval，不重新生成候选：

```bash
RUN_FILTER="__official_only__" \
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh \
  bash eval/batch/run_multipl_e.sh

RUN_FILTER="__official_only__" \
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh \
  bash eval/batch/run_mceval.sh

RUN_FILTER="__official_only__" \
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh \
  bash eval/batch/run_swebench_verified.sh
```

`__official_only__` 会跳过 Python candidate generation，只使用已存在的 official input 或 predictions 文件。它适合网络中断后继续跑 Docker/official harness。

默认情况下，MultiPL-E 和 McEval 的 official eval 会跳过已经完成的结果：

- MultiPL-E 会检查 `passk.csv` 是否已经包含当前 profile 中所有需要的 `run_name`。
- McEval 会检查 `summary.csv` 中是否已经包含当前 run 的有效结果。
- Python candidate runner 如果发现当前 run 已经覆盖全部 task，会直接输出 summary，不再重新加载模型。

如果要强制重新执行 official eval，但不主动清理旧目录：

```bash
SKIP_EXISTING_OFFICIAL_EVAL=0 \
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh \
  bash eval/batch/run_mceval.sh
```

如果怀疑旧 official 结果被旧脚本、旧环境或中断污染，建议清理后重评：

```bash
CLEAN_OFFICIAL=1 \
SKIP_EXISTING_OFFICIAL_EVAL=0 \
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh \
  bash eval/batch/run_mceval.sh
```

一句话：断点续跑用默认值；确认要覆盖旧 official 结果时再使用 `CLEAN_OFFICIAL=1`。

MultiPL-E smoke 默认只跑 `humaneval-cpp`。自定义 configs：

```bash
MULTIPL_E_DATASETS="humaneval-cpp humaneval-d" \
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh \
  bash eval/batch/smoke_multipl_e.sh
```

MultiPL-E 默认跳过当前通用官方镜像/默认容器环境不可靠的 `humaneval-adb`、`humaneval-dart`、`humaneval-clj`、`mbpp-adb` 和 `mbpp-clj`，候选生成和 official eval 都会跳过。如果你有兼容这些语言并预热依赖缓存的镜像，可以显式关闭跳过：

```bash
MULTIPL_E_SKIP_UNSUPPORTED_DATASETS=0 \
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh \
  bash eval/batch/run_multipl_e.sh
```

McEval 默认只跑 `generation`。测试全部 subset：

```bash
MCEVAL_SUBSETS="generation completion explanation" \
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh \
  bash eval/batch/run_mceval.sh
```

指定 Docker 镜像名：

```bash
MULTIPLE_CONTAINER_ENGINE=docker \
MULTIPLE_CONTAINER_IMAGE=multipl-e-eval \
MCEVAL_CONTAINER_ENGINE=docker \
MCEVAL_CONTAINER_IMAGE=mceval-csq \
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh \
  bash eval/batch/smoke_all.sh
```

MultiPL-E 和 McEval 的官方 Docker wrapper 默认会用当前用户 UID/GID 写输出。通常不要用 `sudo` 跑整个 `smoke_all.sh`，否则新生成的日志、结果和缓存可能变成 root 拥有。

如果历史 Docker 结果已经是 `nobody:nogroup` 或 root 属主，可以只修正输出目录权限：

```bash
sudo chown -R "$USER:$USER" eval/outputs/multipl_e_official_results eval/outputs/mceval_official_results
```

McEval 的官方临时目录默认会在每次官方评测后清理。如果需要保留临时文件排查问题：

```bash
KEEP_OFFICIAL_TMP=1 \
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh \
  bash eval/batch/smoke_mceval.sh
```

SWE-bench 批量脚本和 MultiPL-E/McEval 一样由 `RUN_OFFICIAL_EVAL` 控制官方评测。默认会在生成 `predictions.jsonl` 后调用官方 Docker harness；如果只想生成 predictions，设为 `0`。

```bash
RUN_OFFICIAL_EVAL=0 \
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh \
  bash eval/batch/smoke_swebench_verified.sh
```

常用 SWE-bench 官方 harness 参数：

```bash
SWEBENCH_MAX_WORKERS=4
SWEBENCH_TIMEOUT=1800
SWEBENCH_CACHE_LEVEL=env
SWEBENCH_CLEAN=false
```

## 10. 新增支持模型

新增一个模型系列时，不需要复制 `eval/batch/`。只需要新增一个 profile 文件，然后复用现有批量脚本。

### 10.1 新建 profile

在 `eval/profiles/` 下新建一个文件，例如：

```text
eval/profiles/qwen25_coder_14b.sh
```

profile 文件格式固定：

```bash
#!/usr/bin/env bash

PROFILE_NAME="qwen25_coder_14b"

# Format:
#   run_name|model|dtype|quantization
RUN_SPECS=(
  "qwen25-coder-14b-fp16|Qwen/Qwen2.5-Coder-14B|fp16|none"
  "qwen25-coder-14b-bf16|Qwen/Qwen2.5-Coder-14B|bf16|none"
  "qwen25-coder-14b-bnb-int8|Qwen/Qwen2.5-Coder-14B|fp16|bnb_int8"
  "qwen25-coder-14b-bnb-nf4|Qwen/Qwen2.5-Coder-14B|fp16|bnb_nf4"
)
```

字段含义：

- `PROFILE_NAME`: 当前模型系列的命名空间，用于 MultiPL-E/McEval 官方 Docker 结果目录和汇总文件名。
- `RUN_SPECS`: 当前模型系列下要跑的所有实验配置。
- 每条 `RUN_SPECS` 是 `run_name|model|dtype|quantization`。
- `run_name`: 输出目录和日志名，建议全局唯一、全小写、用 `-` 连接。
- `model`: Hugging Face 模型名或本地量化模型目录，例如 `quant/outputs/gptq/...`。
- `dtype`: `fp32`、`fp16`、`bf16` 或 `auto`。
- `quantization`: `none`、`bnb_int8` 或 `bnb_nf4`。

`model` 也支持 `mixed-gptq:` 描述，用于 GPTQ 逐层替换敏感性分析。格式如下：

```text
mixed-gptq:base=<base_dir>;donor=<donor_dir>;tokenizer=<tokenizer_dir>;backend=triton;layers=<layer_list>
```

`base` 是主要加载的 checkpoint，`donor` 提供要替换进去的 Transformer block。这个机制既可以做 `int2 -> int4` 恢复实验，也可以做 `int4 -> int2` 降级实验。

`int2 -> int4` 示例：

```bash
RUN_SPECS=(
  "qwen25-coder-7b-instruct-gptq-int2-magicoder-restore-l00-int4|mixed-gptq:base=quant/outputs/gptq/qwen-qwen2.5-coder-7b-instruct-gptq-int2-magicoder;donor=quant/outputs/gptq/qwen-qwen2.5-coder-7b-instruct-gptq-int4-magicoder;tokenizer=quant/outputs/gptq/qwen-qwen2.5-coder-7b-instruct-gptq-int2-magicoder;backend=triton;layers=0|auto|none"
)
```

`int4 -> int2` 示例：

```bash
RUN_SPECS=(
  "qwen25-coder-14b-instruct-gptq-int4-magicoder-degrade-l00-int2|mixed-gptq:base=quant/outputs/gptq/qwen-qwen2.5-coder-14b-instruct-gptq-int4-magicoder;donor=quant/outputs/gptq/qwen-qwen2.5-coder-14b-instruct-gptq-int2-magicoder;tokenizer=quant/outputs/gptq/qwen-qwen2.5-coder-14b-instruct-gptq-int4-magicoder;backend=triton;layers=0|auto|none"
)
```

注意：

- `mixed-gptq:` 不生成新的 checkpoint；它在评测加载时先加载 base，再把指定 Transformer block 替换为 donor 的 block。
- `quantization` 必须是 `none`，因为 base/donor 本身已经是 GPTQ checkpoint。
- `layers` 支持 `0`、`0,3,7`、`0-7` 这类格式。
- `backend` 默认建议使用 `triton`，并且 base/donor 必须使用同一个 backend，避免 Exllama/Triton 等不同 GPTQ CUDA kernel 混用。
- 逐层 profile 可以用 `quant/make_gptq_layer_restore_profile.py` 生成；当前仓库已提供 `eval/profiles/sensitivity/*restore_int4_by_layer.sh` 和 `eval/profiles/sensitivity/*degrade_int2_by_layer.sh`。

`model` 也支持 `mixed-aqlm:` 描述，用于 AQLM oracle mixed 实验。第一版同样是加载 base checkpoint 后，把指定 Transformer block 替换为 donor checkpoint 中的同层 block，不生成新的 checkpoint。

```text
mixed-aqlm:base=<base_dir>;donor=<donor_dir>;tokenizer=<tokenizer_dir>;layers=<layer_list>
```

如果只替换指定层里的部分子模块，可以添加 `modules=<module_list>`。模块名使用模型内部路径，例如：

```text
mixed-aqlm:base=<base_dir>;donor=<donor_dir>;tokenizer=<tokenizer_dir>;layers=16-44;modules=mlp.gate_proj,mlp.up_proj,mlp.down_proj
```

也支持按顺序应用多个 donor，例如先把一段层替换成 2bit，再把 top-k 层覆盖成 4bit：

```text
mixed-aqlm:base=<1bit_dir>;donor2=<2bit_dir>;layers2=<layer_list>;donor4=<4bit_dir>;layers4=<layer_list>;tokenizer=<tokenizer_dir>
```

多 donor 写法中可以用 `modules2=` 和 `modules4=` 分别控制每个 donor 替换的模块；如果只写 `modules=`，则作为所有 donor 的默认模块过滤器。

AQLM `2bit -> 4bit` 逐层恢复示例：

```bash
RUN_SPECS=(
  "qwen25-coder-14b-instruct-aqlm-2bit-restore-l00-4bit|mixed-aqlm:base=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf;donor=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-4bit-2x16-magicoder-hf;tokenizer=quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf;layers=0|auto|none"
)
```

注意：

- `quantization` 必须是 `none`，因为 base/donor 本身已经是 AQLM HF checkpoint。
- `layers` 支持 `0`、`0,3,7`、`0-7` 这类格式。
- `modules` 支持 `self_attn.q_proj`、`self_attn.k_proj`、`self_attn.v_proj`、`self_attn.o_proj`、`mlp.gate_proj`、`mlp.up_proj`、`mlp.down_proj` 等子模块；不写 `modules` 时替换整层 Transformer block。
- 多 donor 写法按 `donor2/layers2/modules2` 后 `donor4/layers4/modules4` 的顺序替换；重叠层或重叠模块以后出现的 donor 为准。
- 逐层 profile 可以用 `quant/make_aqlm_layer_restore_profile.py` 生成。
- 当前 mixed-aqlm 会同时加载 base 和 donor checkpoint，再把 donor 的指定层或指定模块挂到 base 上；单卡实验建议先用一个 layer/module 做 smoke，避免 device_map/offload 或峰值显存问题。

实验解释：

- `int4 -> int2`: 某层替换成 Int2 后掉分越明显，说明该层越敏感，越应该保留 Int4。
- `int2 -> int4`: 某层恢复成 Int4 后涨分越明显，说明该层对修复 Int2 退化越有帮助。
- 单层结果用于排序，不是最终混合精度方案。后续应继续生成 top-k、连续窗口和分段 profile，再用 HumanEval/MBPP/plus 数据集验证。

命名建议：

- 如果 Hugging Face 模型名是 `Qwen/Qwen2.5-Coder-7B`，profile 就用 `qwen25_coder_7b.sh`，run name 用 `qwen25-coder-7b-fp16`，不要额外加 `base`。
- 如果模型名带 `Instruct`，profile 和 run name 都显式保留 `instruct`，例如 `qwen25_coder_7b_instruct.sh`、`qwen25-coder-7b-instruct-fp16`。
- GPTQ 官方模型建议用 `dtype=auto`、`quantization=none`。
- bnb int8/nf4 建议仍用 `dtype=fp16`，因为 bitsandbytes 的 int8/NF4 通常用 fp16/bf16 作为计算 dtype，而不是权重存储 dtype。

### 10.2 跑 smoke 检查

先跑一个最小 smoke：

```bash
MODEL_PROFILE=eval/profiles/qwen25_coder_14b.sh \
  bash eval/batch/smoke_humaneval.sh
```

确认能加载模型、能生成、能写 `summary.json` 后，再跑全部 smoke：

```bash
MODEL_PROFILE=eval/profiles/qwen25_coder_14b.sh \
  bash eval/batch/smoke_all.sh
```

如果只想生成 MultiPL-E/McEval 候选，不想立刻跑 Docker 官方评测：

```bash
RUN_OFFICIAL_EVAL=0 \
MODEL_PROFILE=eval/profiles/qwen25_coder_14b.sh \
  bash eval/batch/smoke_all.sh
```

### 10.3 正式复现

```bash
MODEL_PROFILE=eval/profiles/qwen25_coder_14b.sh \
  bash eval/batch/run_all.sh
```

也可以只跑某一个数据集：

```bash
MODEL_PROFILE=eval/profiles/qwen25_coder_14b.sh \
  bash eval/batch/run_mbpp.sh
```

### 10.4 非 instruct 模型注意事项

当前 `HumanEval`、`HumanEval+`、`MBPP`、`MBPP+` 的 prompt 更接近 completion/code-generation 协议，base 和 instruct 模型都可以直接比较。

`BigCodeBench-Instruct`、`McEval` 以及部分配置会使用 chat/instruct 风格字段。非 instruct 模型可以先跑 smoke，但如果结果明显异常，应为该数据集增加更适合 base 模型的 yaml 配置，而不是只改 profile。

## 11. 结果读取位置

### WikiText-2 PPL 单层敏感度

`qwen25_coder_14b_instruct_int2_restore_int4_wikitext2_ppl.sh` 包含 GPTQ INT2 base、
INT4 donor 和48个 INT2→INT4 单层恢复配置。统一使用
`wikitext/wikitext-2-raw-v1` 的 test split，连续文本按2048 token 非重叠分块，
不使用 chat template。每个分块首 token 没有前文，因此不计入 NLL。

先用两个分块检查数据、模型加载和输出路径：

```bash
LIMIT=2 \
RUN_FILTER=qwen25-coder-14b-instruct-gptq-int2-c4 \
MODEL_PROFILE=eval/profiles/sensitivity/qwen25_coder_14b_instruct_int2_restore_int4_wikitext2_ppl.sh \
  bash eval/batch/run_wikitext2_ppl.sh
```

完整顺序运行：

```bash
MODEL_PROFILE=eval/profiles/sensitivity/qwen25_coder_14b_instruct_int2_restore_int4_wikitext2_ppl.sh \
  bash eval/batch/run_wikitext2_ppl.sh
```

单模型结果位于：

```text
eval/outputs/perplexity/wikitext2/<profile>/<run_name>/summary.json
```

全部完成后，批量脚本自动生成：

```text
eval/outputs/perplexity/wikitext2/<profile>/summary.csv
eval/outputs/perplexity/wikitext2/<profile>/ranking.json
eval/outputs/perplexity/wikitext2/<profile>/ranking.md
```

排名依据为相对 INT2 base 的 `delta_nll_vs_base`，正值表示单层恢复降低 NLL。

### GSM8K 单层敏感度

`qwen25_coder_14b_instruct_int2_magicoder_restore_int4_gsm8k.sh` 包含 GPTQ
INT2 base、INT4 donor 和 48 个 INT2->INT4 单层恢复配置，共 50 组。评测使用
`openai/gsm8k` 的 test split、固定 5-shot train 示例、greedy decoding 和数值
Exact Match。首次下载数据时建议显式使用 Hugging Face 官方端点，因为部分镜像不包含
该数据集。

只评测 INT2/INT4 两个参考点时，使用独立的双基线 profile：

```bash
HF_ENDPOINT=https://huggingface.co \
LIMIT=8 \
MODEL_PROFILE=eval/profiles/sensitivity/qwen25_coder_14b_instruct_gptq_int2_int4_gsm8k.sh \
  bash eval/batch/run_gsm8k.sh
```

正式运行 50 组配置时可以先使用 `LIMIT=512` 得到较快的层排名，最终论文结果应去掉
`LIMIT`，覆盖 GSM8K test 的全部 1319 道题：

```bash
HF_ENDPOINT=https://huggingface.co \
MODEL_PROFILE=eval/profiles/sensitivity/qwen25_coder_14b_instruct_int2_magicoder_restore_int4_gsm8k.sh \
  bash eval/batch/run_gsm8k.sh
```

与 HumanEval/MBPP 一致，批量脚本只执行评测，每个模型的原始结果写入：

```text
eval/outputs/gsm8k/<run_name>/summary.json
eval/outputs/gsm8k/<run_name>/results.jsonl
eval/outputs/gsm8k/<run_name>/generations.jsonl
```

评测脚本不会自动生成层排名。需要在实验完成后单独分析时，再显式运行：

```bash
python eval/utils/summarize_gsm8k.py \
  --root eval/outputs/gsm8k \
  --base-run qwen25-coder-14b-instruct-gptq-int2-magicoder
```

该分析按相对 INT2 base 的 `delta_accuracy_vs_base` 排名，正值表示恢复该层后
GSM8K Exact Match 提升；准确率相同的层使用平均排名。

反向单层降级实验从 GPTQ INT4 出发，每次将一层替换为 INT2。去掉 `LIMIT`
即可评测 GSM8K test 的全部 1319 道题：

```bash
CUDA_VISIBLE_DEVICES=1 \
MODEL_PROFILE=eval/profiles/sensitivity/qwen25_coder_14b_instruct_int4_magicoder_degrade_int2_gsm8k.sh \
  bash eval/batch/run_gsm8k.sh
```

完成后按相对 INT4 base 的准确率损失生成数学敏感度排名：

```bash
python eval/utils/summarize_gsm8k.py \
  --root eval/outputs/gsm8k \
  --output-dir eval/outputs/gsm8k/rankings/qwen25_coder_14b_int4_degrade_int2 \
  --base-run qwen25-coder-14b-instruct-gptq-int4-magicoder \
  --layer-regex 'degrade-l(\d+)-' \
  --ranking-mode degrade
```

常规本地执行数据集：

```text
eval/outputs/<dataset>/<run_name>/summary.json
eval/outputs/<dataset>/<run_name>/results.jsonl
eval/logs/<dataset>/<run_name>.log
```

BigCodeBench：

```text
eval/outputs/bigcodebench/instruct/<run_name>/summary.json
eval/outputs/bigcodebench/instruct/<run_name>/samples.jsonl
```

SWE-bench：

```text
eval/outputs/swebench/verified/<run_name>/summary.json
eval/outputs/swebench/verified/<run_name>/predictions.jsonl
eval/outputs/swebench/multilingual/<run_name>/summary.json
eval/outputs/swebench/multilingual/<run_name>/predictions.jsonl
```

MultiPL-E 官方 Docker 结果：

```text
eval/outputs/multipl_e/<dataset_name>/<run_name>/summary.json
eval/outputs/multipl_e/<dataset_name>/<run_name>/results.jsonl
eval/logs/multipl_e/<dataset_name>/<run_name>.log
eval/logs/multipl_e/<dataset_name>/official_<profile>_<mode>.log
eval/outputs/multipl_e_official_inputs/<profile>/<mode>/<dataset_name>/
eval/outputs/multipl_e_official_results/<profile>/<mode>/<dataset_name>/<run_name>/
eval/outputs/multipl_e_official_results/<profile>/<mode>/<dataset_name>/passk.csv
eval/outputs/multipl_e_official_results/<profile>/<mode>/<dataset_name>/summary.csv
```

McEval 官方 Docker 结果：

```text
eval/outputs/mceval/<subset>/<run_name>/summary.json
eval/outputs/mceval/<subset>/<run_name>/official_inputs/
eval/logs/mceval/<subset>/<run_name>.log
eval/logs/mceval/<subset>/official_<profile>_<mode>.log
eval/outputs/mceval_official_results/<profile>/<mode>/<subset>/<run_name>/
eval/outputs/mceval_official_results/<profile>/<mode>/<subset>/summary.csv
eval/cache/mceval_official_tmp/
```

SWE-bench 官方 harness 结果：

```text
eval/outputs/swebench/<verified|multilingual>/<run_name>/summary.json
eval/outputs/swebench/<verified|multilingual>/<run_name>/predictions.jsonl
eval/logs/swebench/<verified|multilingual>/<run_name>.log
eval/logs/swebench/<verified|multilingual>/<run_name>.official.log
eval/outputs/swebench_official_results/<profile>/<mode>/<verified|multilingual>/<run_name>/summary.json
eval/outputs/swebench_official_results/<profile>/<mode>/<verified|multilingual>/<run_name>/source_report.txt
../SWE-bench/logs/run_evaluation/<run_id>/<model_name_or_path>/<instance_id>/run_instance.log
```

批量脚本外层总日志：

```text
eval/logs/batch/<profile_or_custom_name>.log
```

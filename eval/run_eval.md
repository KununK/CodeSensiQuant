# CodeSensiQuant Evaluation Commands

本文档说明如何在 `eval/` 下运行 7 个代码评测集：

- HumanEval: `openai/openai_humaneval`
- HumanEval+: `evalplus/humanevalplus`
- MBPP: `google-research-datasets/mbpp`
- MBPP+: `evalplus/mbppplus`
- MultiPL-E: `nuprl/MultiPL-E`
- McEval: `Multilingual-Multimodal-NLP/McEval`
- BigCodeBench: `bigcode/bigcodebench`

前半部分给出“单独对一个模型测试一个数据集”的直接命令，不依赖批量入口脚本。后半部分给出按模型 profile 批量复现的脚本入口。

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
  | tee "eval/outputs/multipl_e_official_passk_manual_${MULTIPLE_DATASET}_${RUN_NAME}.csv"

python eval/utils/summarize_multipl_e_official.py \
  --result-root "${MULTIPLE_OFFICIAL_RESULT}" \
  --output "eval/outputs/multipl_e_official_summary_manual_${MULTIPLE_DATASET}_${RUN_NAME}.csv"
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

对每个 `${MULTIPLE_DATASET}` 重复 6.2 到 6.5。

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
- `eval/utils/mceval_eval_wrapper.py` 在运行官方 `eval_all.py` 前补上旧 Python 兼容逻辑。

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
eval/outputs/mceval_official_tmp/
```

这样可以避免官方仓库中历史 Docker 临时文件属于 `nobody:nogroup` 后导致后续评测权限错误。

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
export MCEVAL_TMP_ROOT="eval/outputs/mceval_official_tmp/manual/${MCEVAL_SUBSET}/${RUN_NAME}"
rm -rf "${MCEVAL_RESULT_ROOT}"
rm -rf "${MCEVAL_TMP_ROOT}"
mkdir -p "${MCEVAL_RESULT_ROOT}"
mkdir -p "${MCEVAL_TMP_ROOT}"

docker run \
  --rm \
  --user "$(id -u):$(id -g)" \
  --network none \
  -v "${MCEVAL_REPO}:/workspace/MMCodeEval:rw" \
  -v "${PWD}/${MCEVAL_TMP_ROOT}:/workspace/MMCodeEval/eval/tmp:rw" \
  -v "${PWD}:/workspace/CodeSensiQuant:rw" \
  "${MCEVAL_IMAGE}" \
  bash -lc "cd /workspace/MMCodeEval/eval && mkdir -p tmp && python3 -u /workspace/CodeSensiQuant/eval/utils/mceval_eval_wrapper.py --result_path '/workspace/CodeSensiQuant/eval/outputs/mceval/${MCEVAL_SUBSET}/${RUN_NAME}/official_inputs' --save_path '/workspace/CodeSensiQuant/${MCEVAL_RESULT_ROOT}'"
```

`mesg: ttyname failed` 是 Docker 非交互终端噪声，可以忽略。

评测成功后可以删除临时目录：

```bash
rm -rf "${MCEVAL_TMP_ROOT}"
```

### 7.4 汇总 McEval 官方结果

```bash
python eval/utils/summarize_mceval_official.py \
  --result-root "eval/outputs/mceval_official_results/manual/${MCEVAL_SUBSET}" \
  --output "eval/outputs/mceval_official_summary_manual_${MCEVAL_SUBSET}_${RUN_NAME}.csv"
```

## 8. 按模型 profile 批量复现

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

`qwen25_coder_7b_instruct.sh` 覆盖以下 9 个 run：

- fp32
- fp16
- bf16
- bnb_int8
- bnb_nf4
- Qwen 官方 GPTQ Int8
- Qwen 官方 GPTQ Int4
- self GPTQ Int4 Magicoder calibration
- self GPTQ Int8 Magicoder calibration

`qwen25_coder_7b.sh` 目前覆盖 fp32/fp16/bf16/bnb。`qwen25_coder_14b_instruct.sh` 目前覆盖 fp16/bf16/bnb/GPTQ 官方模型；14B 自量化路径需要量化完成后再加到 profile。

### 8.1 单数据集 smoke

```bash
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/smoke_humaneval.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/smoke_humanevalplus.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/smoke_mbpp.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/smoke_mbppplus.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/smoke_multipl_e.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/smoke_mceval.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/smoke_bigcodebench.sh
```

### 8.2 单数据集正式测试

```bash
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/run_humaneval.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/run_humanevalplus.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/run_mbpp.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/run_mbppplus.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/run_multipl_e.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/run_mceval.sh
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/run_bigcodebench.sh
```

### 8.3 全部 smoke 串行复现

包含 MultiPL-E 和 McEval 的 Docker 官方评测：

```bash
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/smoke_all.sh
```

### 8.4 全部正式串行复现

包含 MultiPL-E 和 McEval 的 Docker 官方评测：

```bash
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh bash eval/batch/run_all.sh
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

### 8.5 常用批量复现环境变量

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
  bash eval/batch/smoke_all.sh 2>&1 | tee qwen25_coder_7b_instruct.log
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

MultiPL-E smoke 默认只跑 `humaneval-cpp`。自定义 configs：

```bash
MULTIPL_E_DATASETS="humaneval-cpp humaneval-d" \
MODEL_PROFILE=eval/profiles/qwen25_coder_7b_instruct.sh \
  bash eval/batch/smoke_multipl_e.sh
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

## 9. 新增支持模型

新增一个模型系列时，不需要复制 `eval/batch/`。只需要新增一个 profile 文件，然后复用现有批量脚本。

### 9.1 新建 profile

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

命名建议：

- 如果 Hugging Face 模型名是 `Qwen/Qwen2.5-Coder-7B`，profile 就用 `qwen25_coder_7b.sh`，run name 用 `qwen25-coder-7b-fp16`，不要额外加 `base`。
- 如果模型名带 `Instruct`，profile 和 run name 都显式保留 `instruct`，例如 `qwen25_coder_7b_instruct.sh`、`qwen25-coder-7b-instruct-fp16`。
- GPTQ 官方模型建议用 `dtype=auto`、`quantization=none`。
- bnb int8/nf4 建议仍用 `dtype=fp16`，因为 bitsandbytes 的 int8/NF4 通常用 fp16/bf16 作为计算 dtype，而不是权重存储 dtype。

### 9.2 跑 smoke 检查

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

### 9.3 正式复现

```bash
MODEL_PROFILE=eval/profiles/qwen25_coder_14b.sh \
  bash eval/batch/run_all.sh
```

也可以只跑某一个数据集：

```bash
MODEL_PROFILE=eval/profiles/qwen25_coder_14b.sh \
  bash eval/batch/run_mbpp.sh
```

### 9.4 非 instruct 模型注意事项

当前 `HumanEval`、`HumanEval+`、`MBPP`、`MBPP+` 的 prompt 更接近 completion/code-generation 协议，base 和 instruct 模型都可以直接比较。

`BigCodeBench-Instruct`、`McEval` 以及部分配置会使用 chat/instruct 风格字段。非 instruct 模型可以先跑 smoke，但如果结果明显异常，应为该数据集增加更适合 base 模型的 yaml 配置，而不是只改 profile。

## 10. 结果读取位置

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

MultiPL-E 官方 Docker 结果：

```text
eval/outputs/multipl_e_official_results/
eval/outputs/multipl_e_official_passk*.csv
eval/outputs/multipl_e_official_summary*.csv
```

McEval 官方 Docker 结果：

```text
eval/outputs/mceval_official_results/
eval/outputs/mceval_official_summary*.csv
```

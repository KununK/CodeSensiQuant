# AQLM Group-Mixed Prototype

This folder contains the first fine-grained AQLM oracle prototype.

- `score_groups.py`: scores output-channel groups from AQLM 1bit base vs AQLM
  2bit donor outputs on calibration activations.
- `make_plan.py`: selects top, low-score, or random groups from score JSON.
  It supports global selection and coverage-aware per-module selection.
- `make_profile.py`: writes eval profiles that use `mixed-aqlm-group:`.
- `make_task_sensitive_profile.py`: writes a single exploration profile for
  stronger layer windows, core group pruning, and task-sensitive module/layer
  ablations.
- `summarize_task_sensitive_results.py`: merges MBPP+ summaries and optional
  BPW reports into a markdown table.

The current implementation is a research oracle.  It keeps selected donor
modules available at evaluation time and should not be treated as the final
packed storage format.  Use it to test whether score-selected groups beat
same-budget random or low-score controls before implementing a real PTQ packing
method.

Current result status: group-level selection is not the main result.  On
Qwen2.5-Coder-14B-Instruct, score-selected output groups did not reliably beat
the best layer/module mixed-AQLM profile, and random controls were sometimes
competitive.  This is useful negative evidence: simple activation-delta or
weight-error scores do not yet replace code-task-sensitive layer/module
selection.  The current main line is to turn the stronger layer/module oracle
profiles into an automatic code-sensitive selector.

Use global selection to spend the whole group budget on the highest scoring
groups across all modules:

```bash
python quant/aqlm_group_mixed/make_plan.py \
  --scores quant/cache/aqlm_group_scores/qwen25-coder-14b-module-frontier-g128-s32-t1024.json \
  --output quant/cache/aqlm_group_plans/qwen25-coder-14b-module-frontier-global-top-g128-n8192.json \
  --strategy top \
  --selection-scope global \
  --num-groups 8192
```

Use per-module selection to keep module coverage while preserving the same
total group budget:

```bash
python quant/aqlm_group_mixed/make_plan.py \
  --scores quant/cache/aqlm_group_scores/qwen25-coder-14b-module-frontier-g128-s32-t1024.json \
  --output quant/cache/aqlm_group_plans/qwen25-coder-14b-module-frontier-per-module-top-g128-n8192.json \
  --strategy top \
  --selection-scope per-module \
  --num-groups 8192
```

## Task-Sensitive Exploration

Use MBPP+ as the first-pass screening task.  It is much cheaper than the full
4-data matrix while still being large enough to expose many regressions.  After
ranking candidates, rerun only the top few on `eval/batch/run_4data.sh`.

Generate one profile containing:

- strong-window sanity checks: larger 1bit -> 2bit layer windows;
- core group pruning: keep edge `MLP+v_proj` full and keep 85%/95% of core
  all-linear output groups;
- task-sensitive candidates: remove one module family or one layer band from
  the current full frontier and measure the MBPP+ drop.

```bash
cd /data/vlm/jlk/Quant/CodeSensiQuant
source /data/vlm/jlk/switch-cuda.sh 12.6
source .venv/bin/activate

python quant/aqlm_group_mixed/make_task_sensitive_profile.py \
  --scores quant/cache/aqlm_group_scores/qwen25-coder-14b-module-frontier-g128-s32-t1024.json \
  --plan-dir quant/cache/aqlm_group_plans/task_sensitive \
  --output eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_task_sensitive_explore.sh \
  --profile-name qwen25_coder_14b_instruct_aqlm_task_sensitive_explore \
  --run-prefix qwen25-coder-14b-instruct-aqlm-task-sensitive
```

Smoke one candidate first:

```bash
CUDA_VISIBLE_DEVICES=6 \
RUN_FILTER="*strong-window-l14-l46-2bit" \
MODEL_PROFILE=eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_task_sensitive_explore.sh \
bash eval/batch/smoke_mbppplus.sh 2>&1 | tee eval/logs/batch/smoke_qwen25_coder_14b_instruct_aqlm_task_sensitive_explore_mbppplus.log
```

Run the full MBPP+ screen:

```bash
CUDA_VISIBLE_DEVICES=6 \
MODEL_PROFILE=eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_task_sensitive_explore.sh \
bash eval/batch/run_mbppplus.sh 2>&1 | tee eval/logs/batch/qwen25_coder_14b_instruct_aqlm_task_sensitive_explore_mbppplus.log
```

Compute BPW for the same profile:

```bash
CUDA_VISIBLE_DEVICES=6 python eval/utils/model_size_report.py \
  --profile eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_task_sensitive_explore.sh \
  --output eval/outputs/model_size/qwen25_coder_14b_instruct_aqlm_task_sensitive_explore.csv \
  --json-output eval/outputs/model_size/qwen25_coder_14b_instruct_aqlm_task_sensitive_explore.json \
  --measure-runtime-load
```

Summarize the screen:

```bash
python quant/aqlm_group_mixed/summarize_task_sensitive_results.py \
  --profile eval/profiles/sensitivity/qwen25_coder_14b_instruct_aqlm_task_sensitive_explore.sh \
  --output-root eval/outputs/mbppplus \
  --size-csv eval/outputs/model_size/qwen25_coder_14b_instruct_aqlm_task_sensitive_explore.csv \
  --output-md /data/vlm/jlk/Quant/report/8_08/qwen25_coder_14b_instruct_aqlm_task_sensitive_mbppplus.md
```

Current granularity note: `mixed-aqlm-group` replaces selected output-channel
groups from the donor model.  This corresponds to weight row groups.  True
input-column group mixing needs a different linear implementation or an offline
packed checkpoint and is not implemented in this runtime prototype.

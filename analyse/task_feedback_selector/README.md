# Small Task Feedback Selector

Adapt a module ranker to a new model using a small set of code execution tasks.
The first supported quantization backend is the existing mixed-AQLM loader.
No full layer/module intervention sweep is required. Final 4data results are not
read by this pipeline. Generation, prompts, postprocessing and execution reuse
`eval/utils/run_mbpp.py`.

## Data

Use `google-research-datasets/mbpp`, `full`, `train`. Exclude both IDs and normalized
problem texts present in the configured MBPP test, MBPP+ test or prompt examples.
The sanitized train split is unsuitable without filtering: 108 of its 120 tasks
also occur in our 378-task MBPP+ evaluation.

Default split: 64 adaptation tasks and 32 validation tasks, sampled without
replacement with seed 0. Reference code must compile and pass its provided tests.
The manifest stores tasks, exclusions, few-shot examples and the prompt/generation
configuration. It is fingerprinted and checked before training.

The prepared seed-0 manifest contains 374 source tasks, 109 excluded overlapping
tasks and 265 eligible tasks. All selected 64+32 reference solutions pass their
provided tests. The remaining eligible tasks are not used by this run.

## Model And Training

The model is a 13-feature linear module ranker:

```text
priority(module) = weights @ features(module)
```

Features are the model-relative ranks of the existing adapter priority, causal
priority, relative drift MSE and cosine distance; normalized layer position;
module-cost rank; and seven module-role indicators. Adapter and causal inputs are
required in this version. Their cost adjustments are already included in their
priority ranks; no additional cost division is applied to the final linear score.
Weights may change the relative preference for module roles, depth and drift.

Training is a sequential coefficient search using real MBPP execution feedback,
not BCE training on invented module labels. Five initial candidates cover the
adapter, causal, two drift signals and an adapter/causal blend. Subsequent trials
perturb the best adaptation-set weights. Selection maximizes solved tasks, then
the mean fraction of independently passing assertions. Up to 24 coefficient
proposals are evaluated; identical bit maps reuse feedback. Only the top three
distinct adaptation candidates are evaluated on validation. Validation selects
one frozen model, and never drives new candidate proposals.

Allocation is greedy by learned priority with the actual checkpoint byte delta
for each module. Every trial obeys the same target BPW. This first version learns
one target budget per run; a new model uses the same pipeline with its own inputs
and its own learned weights. It does not promise to beat every random allocation.

## Llama Run

Run from the CodeSensiQuant repository with its `.venv` active. The following
commands use the formal Llama checkpoints and existing drift/causal features.

### 1. Prepare Independent Tasks

```bash
python -m analyse.task_feedback_selector.prepare \
  --train-size 64 \
  --validation-size 32 \
  --seed 0 \
  --output analyse/task_feedback_selector/data/mbpp_full_train_disjoint_s64_v32.json
```

Preparation requires access to the full MBPP train split on first use. It refuses
to silently reduce the sample count. Review the reported eligible task count.

### 2. Train

```bash
mkdir -p analyse/task_feedback_selector/logs

CUDA_VISIBLE_DEVICES=0 python -m analyse.task_feedback_selector.train \
  --manifest analyse/task_feedback_selector/data/mbpp_full_train_disjoint_s64_v32.json \
  --table analyse/calibration_selector/tables/llama3_8b_instruct_aqlm_calibration_selector_inference.jsonl \
  --adapter-model analyse/selector_llama_adapter/models/selector_llama_adapter_logreg_v1.json \
  --causal-scores analyse/causal_calibration_selector/cache/llama3-8b-magicoder-s32-t256.json \
  --base-dir quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-1bit-1x8-magicoder-hf \
  --donor-dir quant/outputs/aqlm/meta-llama-3-8b-instruct-aqlm-2bit-1x16-magicoder-hf \
  --target-bpw 3.8760542572500283 \
  --num-trials 24 \
  --validation-finalists 3 \
  --seed 0 \
  --dtype auto \
  --device cuda:0 \
  --work-dir analyse/task_feedback_selector/runs/llama3_8b_mbpp64_val32_target3.8761 \
  2>&1 | tee analyse/task_feedback_selector/logs/llama3_8b_mbpp64_val32_target3.8761.log
```

Append `--plan-only` to inspect feature construction and the five initial
allocations without loading models. Append `--resume` and change `tee` to `tee -a`
to resume an interrupted training run with the same inputs/settings. Completed
generations and execution feedback are retained. Only an invalid final JSONL
record is truncated; a complete record without its final newline is retained.
Checkpoint/config/input fingerprints prevent accidentally mixing different runs.

The pipeline first measures the actual 2-bit model on both partitions, then
searches mixed allocations. Both quantized checkpoints remain in memory so module
objects can be switched without reloading weights for every candidate. Original
base modules are retained and restored between candidates. No checkpoint weights
are optimized. GPU timing depends on generated sequence lengths; the baseline
and trial summaries report measured per-task times.

Outputs: `search.json`, per-trial generations/results, `selector.json` and
`report.md`. The JSON contains the learned weights, feature contract, data source,
validation feedback and the frozen module map. Low validation accuracy is a
reason to inspect results before spending time on full evaluation.

### 3. Export Frozen Profile

```bash
python -m analyse.task_feedback_selector.select \
  --model analyse/task_feedback_selector/runs/llama3_8b_mbpp64_val32_target3.8761/selector.json \
  --profile-name llama3_8b_instruct_aqlm_task_feedback_selector \
  --run-prefix llama3-8b-instruct-aqlm-task-feedback-selector \
  --output-profile eval/profiles/sensitivity/llama3_8b_instruct_aqlm_task_feedback_selector.sh \
  --output-plan analyse/task_feedback_selector/plans/llama3_8b_instruct_aqlm_task_feedback_selector.json
```

The exporter reloads the features and weights and requires an identical module
map before writing the profile. Even when all seven linear modules in a layer
are selected, it exports explicit module replacements, not a whole-block donor
replacement. LayerNorm and other non-selected state remain from the base, matching
the training evaluator. No test scores are involved in export.

### 4. Evaluate 4data And Measure BPW

```bash
mkdir -p eval/logs/batch

CUDA_VISIBLE_DEVICES=0 \
MODEL_PROFILE=eval/profiles/sensitivity/llama3_8b_instruct_aqlm_task_feedback_selector.sh \
bash eval/batch/run_4data.sh \
  2>&1 | tee eval/logs/batch/llama3_8b_instruct_aqlm_task_feedback_selector.log

CUDA_VISIBLE_DEVICES=0 python eval/utils/model_size_report.py \
  --profile eval/profiles/sensitivity/llama3_8b_instruct_aqlm_task_feedback_selector.sh \
  --output eval/outputs/model_size/llama3_8b_instruct_aqlm_task_feedback_selector.csv \
  --json-output eval/outputs/model_size/llama3_8b_instruct_aqlm_task_feedback_selector.json \
  --measure-runtime-load
```

## Checks

```bash
python -m unittest discover -s analyse/task_feedback_selector/tests -v
```

Tests cover overlap exclusion, deterministic disjoint splits, manifest integrity,
budget constraints, candidate proposals ignoring validation feedback, interrupted
JSONL recovery and restoring base module objects after switching allocations.

# AQLM Group-Mixed Prototype

This folder contains the first fine-grained AQLM oracle prototype.

- `score_groups.py`: scores output-channel groups from AQLM 1bit base vs AQLM
  2bit donor outputs on calibration activations.
- `make_plan.py`: selects top, low-score, or random groups from score JSON.
  It supports global selection and coverage-aware per-module selection.
- `make_profile.py`: writes eval profiles that use `mixed-aqlm-group:`.

The current implementation is a research oracle.  It keeps selected donor
modules available at evaluation time and should not be treated as the final
packed storage format.  Use it to test whether score-selected groups beat
same-budget random or low-score controls before implementing a real PTQ packing
method.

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

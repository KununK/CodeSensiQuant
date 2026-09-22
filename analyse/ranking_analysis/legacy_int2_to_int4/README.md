# Legacy INT2-to-INT4 Rankings

This directory archives the original layer-ranking experiment that used GPTQ
INT2 as the baseline and restored one layer at a time from the INT4 checkpoint.
It is retained for reproducing the earlier reports; new experiments use the
unified INT4-to-INT2 direction documented in the parent directory.

## Contents

- `hessian/`: Hessian cache, layer/module CSV files, and the original run log.
- `activation_fisher/`: activation/Fisher cache and layer/module CSV files.
- `compare_hessian_with_code.py`: legacy Hessian vs code comparison.
- `compare_methods_with_code.py`: legacy five-method comparison.

The local proxy score is the error difference `E(INT2) - E(INT4)`. Numerically,
this can be read either as damage caused by degrading INT4 to INT2 or as damage
recovered by restoring INT2 to INT4. The archived Task-Aware and PPL results,
however, follow the original restoration experiment and must not be mixed with
the new INT4-to-INT2 rankings in one comparison table.

The old Hessian comparison remains runnable with its archived cache:

```bash
python analyse/ranking_analysis/legacy_int2_to_int4/compare_hessian_with_code.py
```

The five-method script also requires the historical PPL CSV and code report in
their original report locations, or explicit `--ppl-scores` and `--code-report`
arguments.

# Learnable Selector Feature Ablation

- Table: `analyse/learnable_selector/tables/qwen25_coder_14b_instruct_aqlm_learnable_selector_train.jsonl`
- Sort by: `hybrid`
- Targets: 2.6000, 3.2000, 3.3000, 3.4800

## Training Metrics

| Variant | Groups | Features | Train AUC | Train Acc. |
|---|---|---:|---:|---:|
| structure_only | `budget_cost,structure` | 33 | 0.9926 | 0.9472 |
| structure_baseline | `budget_cost,structure,baseline` | 38 | 0.9945 | 0.9598 |
| structure_ranker | `budget_cost,structure,ranker` | 37 | 1.0000 | 0.9978 |
| structure_probe | `budget_cost,structure,probe` | 38 | 0.9937 | 0.9501 |
| structure_ranker_probe | `budget_cost,structure,ranker,probe` | 42 | 1.0000 | 1.0000 |
| all_features | `all` | 47 | 1.0000 | 1.0000 |

## Generated Allocations

| Variant | Target BPW | Selected BPW | Modules |
|---|---:|---:|---:|
| structure_only | 2.6000 | 2.5998 | 14 |
| structure_only | 3.2000 | 3.1998 | 188 |
| structure_only | 3.3000 | 3.2996 | 210 |
| structure_only | 3.4800 | 3.4794 | 282 |
| structure_baseline | 2.6000 | 2.5998 | 14 |
| structure_baseline | 3.2000 | 3.1994 | 186 |
| structure_baseline | 3.3000 | 3.2996 | 212 |
| structure_baseline | 3.4800 | 3.4794 | 282 |
| structure_ranker | 2.6000 | 2.5993 | 15 |
| structure_ranker | 3.2000 | 3.1996 | 183 |
| structure_ranker | 3.3000 | 3.2997 | 205 |
| structure_ranker | 3.4800 | 3.4795 | 289 |
| structure_probe | 2.6000 | 2.5998 | 14 |
| structure_probe | 3.2000 | 3.1998 | 188 |
| structure_probe | 3.3000 | 3.2998 | 212 |
| structure_probe | 3.4800 | 3.4794 | 282 |
| structure_ranker_probe | 2.6000 | 2.5993 | 15 |
| structure_ranker_probe | 3.2000 | 3.1996 | 183 |
| structure_ranker_probe | 3.3000 | 3.2997 | 205 |
| structure_ranker_probe | 3.4800 | 3.4795 | 289 |
| all_features | 2.6000 | 2.5993 | 15 |
| all_features | 3.2000 | 3.1996 | 183 |
| all_features | 3.3000 | 3.2997 | 205 |
| all_features | 3.4800 | 3.4795 | 289 |

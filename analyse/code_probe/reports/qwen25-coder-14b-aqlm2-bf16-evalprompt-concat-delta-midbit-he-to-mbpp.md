# Code-sensitive Hidden-state Probe Report

- Metrics: `analyse/code_probe/reports/qwen25-coder-14b-aqlm2-bf16-evalprompt-concat-delta-midbit-he-to-mbpp.metrics.json`
- Samples: 359
- Positive samples: 49
- Layers: 48
- Hidden size: 10240
- Feature mode: `concat_delta`
- Train datasets: `humaneval`
- Test datasets: `mbpp`

| Rank | Layer | Test AUC | Test Accuracy | Majority Acc. | Test Positive Rate | Weight Norm |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 41 | 0.5437 | 0.1889 | 0.8433 | 0.1567 | 23.7141 |
| 2 | 45 | 0.5273 | 0.1659 | 0.8433 | 0.1567 | 24.3930 |
| 3 | 43 | 0.5219 | 0.1705 | 0.8433 | 0.1567 | 24.2730 |
| 4 | 44 | 0.5215 | 0.2120 | 0.8433 | 0.1567 | 24.5454 |
| 5 | 42 | 0.5191 | 0.1705 | 0.8433 | 0.1567 | 24.2086 |
| 6 | 47 | 0.5082 | 0.1659 | 0.8433 | 0.1567 | 23.7374 |
| 7 | 46 | 0.5056 | 0.1751 | 0.8433 | 0.1567 | 24.8446 |
| 8 | 32 | 0.5055 | 0.1567 | 0.8433 | 0.1567 | 24.6456 |
| 9 | 34 | 0.5027 | 0.1613 | 0.8433 | 0.1567 | 24.8980 |
| 10 | 39 | 0.5027 | 0.1613 | 0.8433 | 0.1567 | 23.4288 |
| 11 | 5 | 0.5027 | 0.1567 | 0.8433 | 0.1567 | 20.2524 |
| 12 | 35 | 0.5027 | 0.1567 | 0.8433 | 0.1567 | 24.1802 |

## Interpretation

高 AUC 层表示该层 pooled hidden state 更容易线性区分代码量化敏感样本。如果高分层和 mixed-AQLM oracle 的核心窗口重合，就说明代码敏感性可以从 hidden state 中被 probe 出来。

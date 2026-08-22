# Code-sensitive Hidden-state Probe Report

- Metrics: `analyse/code_probe/reports/qwen25-coder-14b-aqlm2-bf16-evalprompt-concat-delta-midbit-mbpp-to-he.metrics.json`
- Samples: 359
- Positive samples: 49
- Layers: 48
- Hidden size: 10240
- Feature mode: `concat_delta`
- Train datasets: `mbpp`
- Test datasets: `humaneval`

| Rank | Layer | Test AUC | Test Accuracy | Majority Acc. | Test Positive Rate | Weight Norm |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 42 | 0.7381 | 0.7465 | 0.8944 | 0.1056 | 26.3436 |
| 2 | 41 | 0.7181 | 0.9014 | 0.8944 | 0.1056 | 26.1124 |
| 3 | 45 | 0.6850 | 0.8028 | 0.8944 | 0.1056 | 26.6507 |
| 4 | 38 | 0.6848 | 0.8521 | 0.8944 | 0.1056 | 25.9469 |
| 5 | 40 | 0.6777 | 0.6056 | 0.8944 | 0.1056 | 26.5019 |
| 6 | 39 | 0.6388 | 0.5282 | 0.8944 | 0.1056 | 25.8596 |
| 7 | 35 | 0.6367 | 0.5845 | 0.8944 | 0.1056 | 25.1418 |
| 8 | 46 | 0.6226 | 0.7746 | 0.8944 | 0.1056 | 26.2610 |
| 9 | 37 | 0.6192 | 0.8944 | 0.8944 | 0.1056 | 25.2661 |
| 10 | 44 | 0.6115 | 0.5352 | 0.8944 | 0.1056 | 26.9580 |
| 11 | 1 | 0.6076 | 0.5775 | 0.8944 | 0.1056 | 21.8445 |
| 12 | 34 | 0.6058 | 0.8592 | 0.8944 | 0.1056 | 24.1859 |

## Interpretation

高 AUC 层表示该层 pooled hidden state 更容易线性区分代码量化敏感样本。如果高分层和 mixed-AQLM oracle 的核心窗口重合，就说明代码敏感性可以从 hidden state 中被 probe 出来。

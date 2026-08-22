# Code-sensitive Hidden-state Probe Report

- Metrics: `analyse/code_probe/reports/qwen25-coder-14b-aqlm2-bf16-evalprompt-delta-midbit-mbpp-to-he.metrics.json`
- Samples: 359
- Positive samples: 49
- Layers: 48
- Hidden size: 5120
- Feature mode: `delta`
- Train datasets: `mbpp`
- Test datasets: `humaneval`

| Rank | Layer | Test AUC | Test Accuracy | Majority Acc. | Test Positive Rate | Weight Norm |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 41 | 0.6992 | 0.8732 | 0.8944 | 0.1056 | 19.1883 |
| 2 | 45 | 0.6934 | 0.8028 | 0.8944 | 0.1056 | 19.7622 |
| 3 | 42 | 0.6714 | 0.4366 | 0.8944 | 0.1056 | 19.2525 |
| 4 | 40 | 0.6682 | 0.8944 | 0.8944 | 0.1056 | 19.2734 |
| 5 | 44 | 0.6286 | 0.6268 | 0.8944 | 0.1056 | 19.4834 |
| 6 | 17 | 0.6278 | 0.7676 | 0.8944 | 0.1056 | 15.5488 |
| 7 | 38 | 0.6249 | 0.4507 | 0.8944 | 0.1056 | 18.9480 |
| 8 | 39 | 0.6047 | 0.8380 | 0.8944 | 0.1056 | 19.4442 |
| 9 | 33 | 0.5940 | 0.6761 | 0.8944 | 0.1056 | 18.3897 |
| 10 | 35 | 0.5932 | 0.3662 | 0.8944 | 0.1056 | 18.3296 |
| 11 | 3 | 0.5877 | 0.8662 | 0.8944 | 0.1056 | 15.0738 |
| 12 | 43 | 0.5874 | 0.7113 | 0.8944 | 0.1056 | 19.6519 |

## Interpretation

高 AUC 层表示该层 pooled hidden state 更容易线性区分代码量化敏感样本。如果高分层和 mixed-AQLM oracle 的核心窗口重合，就说明代码敏感性可以从 hidden state 中被 probe 出来。

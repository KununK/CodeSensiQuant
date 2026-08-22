# Code-sensitive Hidden-state Probe Report

- Metrics: `analyse/code_probe/reports/qwen25-coder-14b-aqlm2-bf16-evalprompt-delta-midbit-he-to-mbpp.metrics.json`
- Samples: 359
- Positive samples: 49
- Layers: 48
- Hidden size: 5120
- Feature mode: `delta`
- Train datasets: `humaneval`
- Test datasets: `mbpp`

| Rank | Layer | Test AUC | Test Accuracy | Majority Acc. | Test Positive Rate | Weight Norm |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 47 | 0.5728 | 0.4516 | 0.8433 | 0.1567 | 18.0596 |
| 2 | 32 | 0.5568 | 0.2811 | 0.8433 | 0.1567 | 18.0735 |
| 3 | 44 | 0.5550 | 0.2212 | 0.8433 | 0.1567 | 18.1651 |
| 4 | 31 | 0.5534 | 0.2120 | 0.8433 | 0.1567 | 18.3963 |
| 5 | 45 | 0.5442 | 0.2581 | 0.8433 | 0.1567 | 17.8332 |
| 6 | 41 | 0.5384 | 0.1889 | 0.8433 | 0.1567 | 18.1268 |
| 7 | 34 | 0.5380 | 0.2627 | 0.8433 | 0.1567 | 17.6286 |
| 8 | 7 | 0.5358 | 0.1567 | 0.8433 | 0.1567 | 14.8446 |
| 9 | 40 | 0.5274 | 0.1705 | 0.8433 | 0.1567 | 18.3454 |
| 10 | 35 | 0.5252 | 0.1521 | 0.8433 | 0.1567 | 17.6959 |
| 11 | 26 | 0.5222 | 0.1567 | 0.8433 | 0.1567 | 17.6333 |
| 12 | 16 | 0.5210 | 0.1567 | 0.8433 | 0.1567 | 15.9149 |

## Interpretation

高 AUC 层表示该层 pooled hidden state 更容易线性区分代码量化敏感样本。如果高分层和 mixed-AQLM oracle 的核心窗口重合，就说明代码敏感性可以从 hidden state 中被 probe 出来。

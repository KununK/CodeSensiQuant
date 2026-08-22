# Code-sensitive Hidden-state Probe Report

- Metrics: `analyse/code_probe/reports/qwen25-coder-14b-aqlm1-bf16-evalprompt-delta-lowbit-mbpp-to-he.metrics.json`
- Samples: 311
- Positive samples: 264
- Layers: 48
- Hidden size: 5120
- Feature mode: `delta`
- Train datasets: `mbpp`
- Test datasets: `humaneval`

| Rank | Layer | Test AUC | Test Accuracy | Majority Acc. | Test Positive Rate | Weight Norm |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15 | 0.7279 | 0.6063 | 0.9291 | 0.9291 | 15.5624 |
| 2 | 28 | 0.6408 | 0.3937 | 0.9291 | 0.9291 | 18.4346 |
| 3 | 26 | 0.6290 | 0.7638 | 0.9291 | 0.9291 | 17.2978 |
| 4 | 33 | 0.6271 | 0.8819 | 0.9291 | 0.9291 | 18.7445 |
| 5 | 35 | 0.6055 | 0.2756 | 0.9291 | 0.9291 | 18.3060 |
| 6 | 4 | 0.5669 | 0.8346 | 0.9291 | 0.9291 | 15.7120 |
| 7 | 23 | 0.5645 | 0.1496 | 0.9291 | 0.9291 | 16.7856 |
| 8 | 38 | 0.5556 | 0.3465 | 0.9291 | 0.9291 | 19.1777 |
| 9 | 42 | 0.5499 | 0.0866 | 0.9291 | 0.9291 | 19.2542 |
| 10 | 39 | 0.5480 | 0.2992 | 0.9291 | 0.9291 | 18.9463 |
| 11 | 17 | 0.5480 | 0.2362 | 0.9291 | 0.9291 | 14.8418 |
| 12 | 13 | 0.5447 | 0.3386 | 0.9291 | 0.9291 | 15.3639 |

## Interpretation

高 AUC 层表示该层 pooled hidden state 更容易线性区分代码量化敏感样本。如果高分层和 mixed-AQLM oracle 的核心窗口重合，就说明代码敏感性可以从 hidden state 中被 probe 出来。

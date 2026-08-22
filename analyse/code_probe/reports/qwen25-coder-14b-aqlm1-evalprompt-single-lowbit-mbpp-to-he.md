# Code-sensitive Hidden-state Probe Report

- Metrics: `analyse/code_probe/reports/qwen25-coder-14b-aqlm1-evalprompt-single-lowbit-mbpp-to-he.metrics.json`
- Samples: 311
- Positive samples: 264
- Layers: 48
- Hidden size: 5120
- Feature mode: `single`
- Train datasets: `mbpp`
- Test datasets: `humaneval`

| Rank | Layer | Test AUC | Test Accuracy | Majority Acc. | Test Positive Rate | Weight Norm |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 36 | 0.8390 | 0.9055 | 0.9291 | 0.9291 | 15.9742 |
| 2 | 40 | 0.8347 | 0.4016 | 0.9291 | 0.9291 | 16.2036 |
| 3 | 38 | 0.7990 | 0.9370 | 0.9291 | 0.9291 | 15.5402 |
| 4 | 39 | 0.7721 | 0.8976 | 0.9291 | 0.9291 | 15.5531 |
| 5 | 35 | 0.7137 | 0.8976 | 0.9291 | 0.9291 | 16.2030 |
| 6 | 46 | 0.6827 | 0.7795 | 0.9291 | 0.9291 | 14.9016 |
| 7 | 47 | 0.6794 | 0.8110 | 0.9291 | 0.9291 | 14.5894 |
| 8 | 41 | 0.6629 | 0.8819 | 0.9291 | 0.9291 | 15.8263 |
| 9 | 24 | 0.5885 | 0.9213 | 0.9291 | 0.9291 | 15.0721 |
| 10 | 23 | 0.5786 | 0.9055 | 0.9291 | 0.9291 | 14.8329 |
| 11 | 20 | 0.5556 | 0.9370 | 0.9291 | 0.9291 | 13.9224 |
| 12 | 21 | 0.5556 | 0.9291 | 0.9291 | 0.9291 | 15.5852 |

## Interpretation

高 AUC 层表示该层 pooled hidden state 更容易线性区分代码量化敏感样本。如果高分层和 mixed-AQLM oracle 的核心窗口重合，就说明代码敏感性可以从 hidden state 中被 probe 出来。

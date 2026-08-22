# Code-sensitive Hidden-state Probe Report

- Metrics: `analyse/code_probe/reports/qwen25-coder-14b-aqlm1-bf16-evalprompt-delta-lowbit-he-to-mbpp.metrics.json`
- Samples: 311
- Positive samples: 264
- Layers: 48
- Hidden size: 5120
- Feature mode: `delta`
- Train datasets: `humaneval`
- Test datasets: `mbpp`

| Rank | Layer | Test AUC | Test Accuracy | Majority Acc. | Test Positive Rate | Weight Norm |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 35 | 0.6637 | 0.6522 | 0.7935 | 0.7935 | 16.1994 |
| 2 | 40 | 0.6061 | 0.6848 | 0.7935 | 0.7935 | 15.9497 |
| 3 | 44 | 0.5902 | 0.7283 | 0.7935 | 0.7935 | 16.9564 |
| 4 | 39 | 0.5833 | 0.6739 | 0.7935 | 0.7935 | 16.8877 |
| 5 | 15 | 0.5815 | 0.2120 | 0.7935 | 0.7935 | 15.8636 |
| 6 | 37 | 0.5773 | 0.4402 | 0.7935 | 0.7935 | 16.8365 |
| 7 | 42 | 0.5757 | 0.7663 | 0.7935 | 0.7935 | 17.1543 |
| 8 | 43 | 0.5698 | 0.7554 | 0.7935 | 0.7935 | 17.4752 |
| 9 | 11 | 0.5613 | 0.2065 | 0.7935 | 0.7935 | 15.0369 |
| 10 | 31 | 0.5570 | 0.5054 | 0.7935 | 0.7935 | 17.2023 |
| 11 | 38 | 0.5530 | 0.6141 | 0.7935 | 0.7935 | 16.7210 |
| 12 | 14 | 0.5528 | 0.2065 | 0.7935 | 0.7935 | 14.6929 |

## Interpretation

高 AUC 层表示该层 pooled hidden state 更容易线性区分代码量化敏感样本。如果高分层和 mixed-AQLM oracle 的核心窗口重合，就说明代码敏感性可以从 hidden state 中被 probe 出来。

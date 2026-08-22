# Code-sensitive Hidden-state Probe Report

- Metrics: `analyse/code_probe/reports/qwen25-coder-14b-aqlm1-bf16-evalprompt-concat-delta-lowbit-he-to-mbpp.metrics.json`
- Samples: 311
- Positive samples: 264
- Layers: 48
- Hidden size: 10240
- Feature mode: `concat_delta`
- Train datasets: `humaneval`
- Test datasets: `mbpp`

| Rank | Layer | Test AUC | Test Accuracy | Majority Acc. | Test Positive Rate | Weight Norm |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 47 | 0.6882 | 0.6467 | 0.7935 | 0.7935 | 24.0740 |
| 2 | 42 | 0.6767 | 0.6739 | 0.7935 | 0.7935 | 24.5615 |
| 3 | 33 | 0.6729 | 0.6793 | 0.7935 | 0.7935 | 21.9997 |
| 4 | 34 | 0.6680 | 0.4946 | 0.7935 | 0.7935 | 23.6259 |
| 5 | 43 | 0.6679 | 0.6413 | 0.7935 | 0.7935 | 24.8483 |
| 6 | 41 | 0.6611 | 0.3587 | 0.7935 | 0.7935 | 24.1568 |
| 7 | 38 | 0.6586 | 0.4185 | 0.7935 | 0.7935 | 24.3891 |
| 8 | 44 | 0.6583 | 0.5707 | 0.7935 | 0.7935 | 24.9421 |
| 9 | 28 | 0.6576 | 0.5109 | 0.7935 | 0.7935 | 23.5076 |
| 10 | 36 | 0.6560 | 0.2826 | 0.7935 | 0.7935 | 23.3536 |
| 11 | 31 | 0.6437 | 0.5489 | 0.7935 | 0.7935 | 24.6697 |
| 12 | 45 | 0.6436 | 0.6467 | 0.7935 | 0.7935 | 25.0695 |

## Interpretation

高 AUC 层表示该层 pooled hidden state 更容易线性区分代码量化敏感样本。如果高分层和 mixed-AQLM oracle 的核心窗口重合，就说明代码敏感性可以从 hidden state 中被 probe 出来。

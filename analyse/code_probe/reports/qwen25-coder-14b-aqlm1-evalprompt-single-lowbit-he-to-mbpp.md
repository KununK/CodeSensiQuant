# Code-sensitive Hidden-state Probe Report

- Metrics: `analyse/code_probe/reports/qwen25-coder-14b-aqlm1-evalprompt-single-lowbit-he-to-mbpp.metrics.json`
- Samples: 311
- Positive samples: 264
- Layers: 48
- Hidden size: 5120
- Feature mode: `single`
- Train datasets: `humaneval`
- Test datasets: `mbpp`

| Rank | Layer | Test AUC | Test Accuracy | Majority Acc. | Test Positive Rate | Weight Norm |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 0.7066 | 0.5000 | 0.7935 | 0.7935 | 16.6162 |
| 2 | 46 | 0.6777 | 0.2228 | 0.7935 | 0.7935 | 16.0789 |
| 3 | 31 | 0.6772 | 0.4022 | 0.7935 | 0.7935 | 16.4175 |
| 4 | 37 | 0.6744 | 0.2554 | 0.7935 | 0.7935 | 16.7525 |
| 5 | 44 | 0.6711 | 0.6141 | 0.7935 | 0.7935 | 14.8115 |
| 6 | 39 | 0.6665 | 0.2120 | 0.7935 | 0.7935 | 15.8198 |
| 7 | 38 | 0.6602 | 0.2065 | 0.7935 | 0.7935 | 15.8700 |
| 8 | 40 | 0.6595 | 0.2826 | 0.7935 | 0.7935 | 16.0351 |
| 9 | 33 | 0.6564 | 0.5652 | 0.7935 | 0.7935 | 16.2132 |
| 10 | 35 | 0.6552 | 0.2065 | 0.7935 | 0.7935 | 16.2062 |
| 11 | 42 | 0.6541 | 0.2065 | 0.7935 | 0.7935 | 15.7193 |
| 12 | 34 | 0.6540 | 0.4728 | 0.7935 | 0.7935 | 16.3188 |

## Interpretation

高 AUC 层表示该层 pooled hidden state 更容易线性区分代码量化敏感样本。如果高分层和 mixed-AQLM oracle 的核心窗口重合，就说明代码敏感性可以从 hidden state 中被 probe 出来。

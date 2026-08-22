# Code-sensitive Hidden-state Probe Report

- Metrics: `analyse/code_probe/reports/qwen25-coder-14b-aqlm1-bf16-evalprompt-concat-delta-lowbit-mbpp-to-he.metrics.json`
- Samples: 311
- Positive samples: 264
- Layers: 48
- Hidden size: 10240
- Feature mode: `concat_delta`
- Train datasets: `mbpp`
- Test datasets: `humaneval`

| Rank | Layer | Test AUC | Test Accuracy | Majority Acc. | Test Positive Rate | Weight Norm |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 41 | 0.8310 | 0.6220 | 0.9291 | 0.9291 | 25.9676 |
| 2 | 40 | 0.8117 | 0.5276 | 0.9291 | 0.9291 | 25.9771 |
| 3 | 42 | 0.7453 | 0.3228 | 0.9291 | 0.9291 | 26.5335 |
| 4 | 33 | 0.6921 | 0.7165 | 0.9291 | 0.9291 | 24.5559 |
| 5 | 17 | 0.6874 | 0.8110 | 0.9291 | 0.9291 | 20.8791 |
| 6 | 37 | 0.5993 | 0.9291 | 0.9291 | 0.9291 | 25.1484 |
| 7 | 25 | 0.5556 | 0.9370 | 0.9291 | 0.9291 | 22.3282 |
| 8 | 32 | 0.5556 | 0.9370 | 0.9291 | 0.9291 | 25.0413 |
| 9 | 20 | 0.5556 | 0.9291 | 0.9291 | 0.9291 | 21.8238 |
| 10 | 15 | 0.5546 | 0.5906 | 0.9291 | 0.9291 | 20.8497 |
| 11 | 34 | 0.5518 | 0.9291 | 0.9291 | 0.9291 | 25.4834 |
| 12 | 27 | 0.5508 | 0.9291 | 0.9291 | 0.9291 | 24.4535 |

## Interpretation

高 AUC 层表示该层 pooled hidden state 更容易线性区分代码量化敏感样本。如果高分层和 mixed-AQLM oracle 的核心窗口重合，就说明代码敏感性可以从 hidden state 中被 probe 出来。

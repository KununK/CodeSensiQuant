# Code Probe Summary

| Run | Feature | Train | Test | Best Layer | Test AUC | Test Acc. | Majority Acc. | Pos. Rate | N | Pos. |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen25-coder-14b-aqlm1-bf16-evalprompt-concat-delta-lowbit-he-to-mbpp` | `concat_delta` | `humaneval` | `mbpp` | 47 | 0.6882 | 0.6467 | 0.7935 | 0.7935 | 184 | 146 |
| `qwen25-coder-14b-aqlm1-bf16-evalprompt-concat-delta-lowbit-mbpp-to-he` | `concat_delta` | `mbpp` | `humaneval` | 41 | 0.8310 | 0.6220 | 0.9291 | 0.9291 | 127 | 118 |
| `qwen25-coder-14b-aqlm1-bf16-evalprompt-delta-lowbit-he-to-mbpp` | `delta` | `humaneval` | `mbpp` | 35 | 0.6637 | 0.6522 | 0.7935 | 0.7935 | 184 | 146 |
| `qwen25-coder-14b-aqlm1-bf16-evalprompt-delta-lowbit-mbpp-to-he` | `delta` | `mbpp` | `humaneval` | 15 | 0.7279 | 0.6063 | 0.9291 | 0.9291 | 127 | 118 |
| `qwen25-coder-14b-aqlm1-evalprompt-single-lowbit-he-to-mbpp` | `single` | `humaneval` | `mbpp` | 32 | 0.7066 | 0.5000 | 0.7935 | 0.7935 | 184 | 146 |
| `qwen25-coder-14b-aqlm1-evalprompt-single-lowbit-mbpp-to-he` | `single` | `mbpp` | `humaneval` | 36 | 0.8390 | 0.9055 | 0.9291 | 0.9291 | 127 | 118 |
| `qwen25-coder-14b-aqlm2-bf16-evalprompt-concat-delta-midbit-he-to-mbpp` | `concat_delta` | `humaneval` | `mbpp` | 41 | 0.5437 | 0.1889 | 0.8433 | 0.1567 | 217 | 34 |
| `qwen25-coder-14b-aqlm2-bf16-evalprompt-concat-delta-midbit-mbpp-to-he` | `concat_delta` | `mbpp` | `humaneval` | 42 | 0.7381 | 0.7465 | 0.8944 | 0.1056 | 142 | 15 |
| `qwen25-coder-14b-aqlm2-bf16-evalprompt-delta-midbit-he-to-mbpp` | `delta` | `humaneval` | `mbpp` | 47 | 0.5728 | 0.4516 | 0.8433 | 0.1567 | 217 | 34 |
| `qwen25-coder-14b-aqlm2-bf16-evalprompt-delta-midbit-mbpp-to-he` | `delta` | `mbpp` | `humaneval` | 41 | 0.6992 | 0.8732 | 0.8944 | 0.1056 | 142 | 15 |

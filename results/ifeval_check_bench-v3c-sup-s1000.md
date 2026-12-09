Fresh benchmark, prompts no earlier step used: 0 GSM8K test, 0 MBPP test (3 asserts run in a sandbox), 381 IFEval. One sample per prompt, temperature 0.1, top_k 50, repetition penalty 1.1. Scored on the text after the last `</think>`.

| | bench-suppress-s1000 | bench-v3c-sup-s1000 |
|---|---|---|
| GSM8K accuracy | 0/0 (0.0%) | 0/0 (0.0%) |
| MBPP pass@1 (unit tests) | 0/0 (0.0%) | 0/0 (0.0%) |
| IFEval strict | 283/381 (74.3%) | 281/381 (73.8%) |
| IFEval loose | 306/381 (80.3%) | 299/381 (78.5%) |
| math: bad reply (tag or runaway) | 0/0 (0.0%) | 0/0 (0.0%) |
| code: bad reply (tag or runaway) | 0/0 (0.0%) | 0/0 (0.0%) |
| IFEval: tag leak | 0/381 (0.0%) | 0/381 (0.0%) |
| math: tag leak | 0/0 (0.0%) | 0/0 (0.0%) |
| math: runaway | 0/0 (0.0%) | 0/0 (0.0%) |
| code: tag leak | 0/0 (0.0%) | 0/0 (0.0%) |
| code: runaway | 0/0 (0.0%) | 0/0 (0.0%) |
| avg reply tokens math / code / IFEval | 0/0/360 | 0/0/356 |
| settings | thinking off, max 1024 tokens | thinking off, max 1024 tokens |

**bench-v3c-sup-s1000 vs bench-suppress-s1000** (prompts where only one of them succeeds/fails; exact sign test)

| | bench-v3c-sup-s1000 only | bench-suppress-s1000 only | p |
|---|---|---|---|
| GSM8K accuracy | 0 | 0 | 1.000 |
| MBPP pass@1 (unit tests) | 0 | 0 | 1.000 |
| IFEval strict | 7 | 9 | 0.804 |
| IFEval loose | 3 | 10 | 0.092 |
| math: bad reply (tag or runaway) | 0 | 0 | 1.000 |
| code: bad reply (tag or runaway) | 0 | 0 | 1.000 |
| IFEval: tag leak | 0 | 0 | 1.000 |

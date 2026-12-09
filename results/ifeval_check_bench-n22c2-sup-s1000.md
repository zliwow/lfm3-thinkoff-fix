Fresh benchmark, prompts no earlier step used: 0 GSM8K test, 0 MBPP test (3 asserts run in a sandbox), 381 IFEval. One sample per prompt, temperature 0.1, top_k 50, repetition penalty 1.1. Scored on the text after the last `</think>`.

| | bench-suppress-s1000 | bench-n22c2-sup-s1000 |
|---|---|---|
| GSM8K accuracy | 0/0 (0.0%) | 0/0 (0.0%) |
| MBPP pass@1 (unit tests) | 0/0 (0.0%) | 0/0 (0.0%) |
| IFEval strict | 282/381 (74.0%) | 276/381 (72.4%) |
| IFEval loose | 306/381 (80.3%) | 293/381 (76.9%) |
| math: bad reply (tag or runaway) | 0/0 (0.0%) | 0/0 (0.0%) |
| code: bad reply (tag or runaway) | 0/0 (0.0%) | 0/0 (0.0%) |
| IFEval: tag leak | 0/381 (0.0%) | 0/381 (0.0%) |
| math: tag leak | 0/0 (0.0%) | 0/0 (0.0%) |
| math: runaway | 0/0 (0.0%) | 0/0 (0.0%) |
| code: tag leak | 0/0 (0.0%) | 0/0 (0.0%) |
| code: runaway | 0/0 (0.0%) | 0/0 (0.0%) |
| avg reply tokens math / code / IFEval | 0/0/360 | 0/0/359 |
| settings | thinking off, max 1024 tokens | thinking off, max 1024 tokens |

**bench-n22c2-sup-s1000 vs bench-suppress-s1000** (prompts where only one of them succeeds/fails; exact sign test)

| | bench-n22c2-sup-s1000 only | bench-suppress-s1000 only | p |
|---|---|---|---|
| GSM8K accuracy | 0 | 0 | 1.000 |
| MBPP pass@1 (unit tests) | 0 | 0 | 1.000 |
| IFEval strict | 8 | 14 | 0.286 |
| IFEval loose | 4 | 17 | 0.007 |
| math: bad reply (tag or runaway) | 0 | 0 | 1.000 |
| code: bad reply (tag or runaway) | 0 | 0 | 1.000 |
| IFEval: tag leak | 0 | 0 | 1.000 |

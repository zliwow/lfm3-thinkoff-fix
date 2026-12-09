Fresh benchmark, prompts no earlier step used: 1279 GSM8K test, 470 MBPP test (3 asserts run in a sandbox), 381 IFEval. One sample per prompt, temperature 0.1, top_k 50, repetition penalty 1.1. Scored on the text after the last `</think>`.

| | bench-suppress | bench-n22c2-sup |
|---|---|---|
| GSM8K accuracy | 1091/1279 (85.3%) | 1085/1279 (84.8%) |
| MBPP pass@1 (unit tests) | 208/470 (44.3%) | 239/470 (50.9%) |
| IFEval strict | 286/381 (75.1%) | 270/381 (70.9%) |
| IFEval loose | 297/381 (78.0%) | 288/381 (75.6%) |
| math: bad reply (tag or runaway) | 146/1279 (11.4%) | 91/1279 (7.1%) |
| code: bad reply (tag or runaway) | 382/470 (81.3%) | 254/470 (54.0%) |
| IFEval: tag leak | 0/381 (0.0%) | 0/381 (0.0%) |
| math: tag leak | 0/1279 (0.0%) | 0/1279 (0.0%) |
| math: runaway | 146/1279 (11.4%) | 91/1279 (7.1%) |
| code: tag leak | 0/470 (0.0%) | 0/470 (0.0%) |
| code: runaway | 382/470 (81.3%) | 254/470 (54.0%) |
| avg reply tokens math / code / IFEval | 338/933/363 | 305/815/365 |
| settings | thinking off, max 1024 tokens | thinking off, max 1024 tokens |

**bench-n22c2-sup vs bench-suppress** (prompts where only one of them succeeds/fails; exact sign test)

| | bench-n22c2-sup only | bench-suppress only | p |
|---|---|---|---|
| GSM8K accuracy | 35 | 41 | 0.567 |
| MBPP pass@1 (unit tests) | 49 | 18 | 0.000 |
| IFEval strict | 7 | 23 | 0.005 |
| IFEval loose | 6 | 15 | 0.078 |
| math: bad reply (tag or runaway) | 16 | 71 | 0.000 |
| code: bad reply (tag or runaway) | 1 | 129 | 0.000 |
| IFEval: tag leak | 0 | 0 | 1.000 |

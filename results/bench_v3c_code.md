Fresh benchmark, prompts no earlier step used: 0 GSM8K test, 470 MBPP test (3 asserts run in a sandbox), 0 IFEval. One sample per prompt, temperature 0.1, top_k 50, repetition penalty 1.1. Scored on the text after the last `</think>`.

| | tags-blocked | v2+blocking | v3c+blocking |
|---|---|---|---|
| GSM8K accuracy | 0/0 (0.0%) | 0/0 (0.0%) | 0/0 (0.0%) |
| MBPP pass@1 (unit tests) | 208/470 (44.3%) | 239/470 (50.9%) | 273/470 (58.1%) |
| IFEval strict | 0/0 (0.0%) | 0/0 (0.0%) | 0/0 (0.0%) |
| IFEval loose | 0/0 (0.0%) | 0/0 (0.0%) | 0/0 (0.0%) |
| math: bad reply (tag or runaway) | 0/0 (0.0%) | 0/0 (0.0%) | 0/0 (0.0%) |
| code: bad reply (tag or runaway) | 382/470 (81.3%) | 254/470 (54.0%) | 133/470 (28.3%) |
| IFEval: tag leak | 0/0 (0.0%) | 0/0 (0.0%) | 0/0 (0.0%) |
| math: tag leak | 0/0 (0.0%) | 0/0 (0.0%) | 0/0 (0.0%) |
| math: runaway | 0/0 (0.0%) | 0/0 (0.0%) | 0/0 (0.0%) |
| code: tag leak | 0/470 (0.0%) | 0/470 (0.0%) | 0/470 (0.0%) |
| code: runaway | 382/470 (81.3%) | 254/470 (54.0%) | 133/470 (28.3%) |
| avg reply tokens math / code / IFEval | 0/933/0 | 0/815/0 | 0/707/0 |
| settings | thinking off, max 1024 tokens | thinking off, max 1024 tokens | thinking off, max 1024 tokens |

**v3c+blocking vs tags-blocked** (prompts where only one of them succeeds/fails; exact sign test)

| | v3c+blocking only | tags-blocked only | p |
|---|---|---|---|
| GSM8K accuracy | 0 | 0 | 1.000 |
| MBPP pass@1 (unit tests) | 84 | 19 | 0.000 |
| IFEval strict | 0 | 0 | 1.000 |
| IFEval loose | 0 | 0 | 1.000 |
| math: bad reply (tag or runaway) | 0 | 0 | 1.000 |
| code: bad reply (tag or runaway) | 3 | 252 | 0.000 |
| IFEval: tag leak | 0 | 0 | 1.000 |

**v3c+blocking vs v2+blocking** (prompts where only one of them succeeds/fails; exact sign test)

| | v3c+blocking only | v2+blocking only | p |
|---|---|---|---|
| GSM8K accuracy | 0 | 0 | 1.000 |
| MBPP pass@1 (unit tests) | 49 | 15 | 0.000 |
| IFEval strict | 0 | 0 | 1.000 |
| IFEval loose | 0 | 0 | 1.000 |
| math: bad reply (tag or runaway) | 0 | 0 | 1.000 |
| code: bad reply (tag or runaway) | 11 | 132 | 0.000 |
| IFEval: tag leak | 0 | 0 | 1.000 |

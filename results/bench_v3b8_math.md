Fresh benchmark, prompts no earlier step used: 1279 GSM8K test, 0 MBPP test (3 asserts run in a sandbox), 0 IFEval. One sample per prompt, temperature 0.1, top_k 50, repetition penalty 1.1. Scored on the text after the last `</think>`.

| | tags-blocked | v3c+blocking | v3b8+blocking |
|---|---|---|---|
| GSM8K accuracy | 1091/1279 (85.3%) | 1085/1279 (84.8%) | 1068/1279 (83.5%) |
| MBPP pass@1 (unit tests) | 0/0 (0.0%) | 0/0 (0.0%) | 0/0 (0.0%) |
| IFEval strict | 0/0 (0.0%) | 0/0 (0.0%) | 0/0 (0.0%) |
| IFEval loose | 0/0 (0.0%) | 0/0 (0.0%) | 0/0 (0.0%) |
| math: bad reply (tag or runaway) | 146/1279 (11.4%) | 135/1279 (10.6%) | 33/1279 (2.6%) |
| code: bad reply (tag or runaway) | 0/0 (0.0%) | 0/0 (0.0%) | 0/0 (0.0%) |
| IFEval: tag leak | 0/0 (0.0%) | 0/0 (0.0%) | 0/0 (0.0%) |
| math: tag leak | 0/1279 (0.0%) | 0/1279 (0.0%) | 0/1279 (0.0%) |
| math: runaway | 146/1279 (11.4%) | 135/1279 (10.6%) | 33/1279 (2.6%) |
| code: tag leak | 0/0 (0.0%) | 0/0 (0.0%) | 0/0 (0.0%) |
| code: runaway | 0/0 (0.0%) | 0/0 (0.0%) | 0/0 (0.0%) |
| avg reply tokens math / code / IFEval | 338/0/0 | 329/0/0 | 245/0/0 |
| settings | thinking off, max 1024 tokens | thinking off, max 1024 tokens | thinking off, max 1024 tokens |

**v3b8+blocking vs tags-blocked** (prompts where only one of them succeeds/fails; exact sign test)

| | v3b8+blocking only | tags-blocked only | p |
|---|---|---|---|
| GSM8K accuracy | 50 | 73 | 0.047 |
| MBPP pass@1 (unit tests) | 0 | 0 | 1.000 |
| IFEval strict | 0 | 0 | 1.000 |
| IFEval loose | 0 | 0 | 1.000 |
| math: bad reply (tag or runaway) | 12 | 125 | 0.000 |
| code: bad reply (tag or runaway) | 0 | 0 | 1.000 |
| IFEval: tag leak | 0 | 0 | 1.000 |

**v3b8+blocking vs v3c+blocking** (prompts where only one of them succeeds/fails; exact sign test)

| | v3b8+blocking only | v3c+blocking only | p |
|---|---|---|---|
| GSM8K accuracy | 48 | 65 | 0.132 |
| MBPP pass@1 (unit tests) | 0 | 0 | 1.000 |
| IFEval strict | 0 | 0 | 1.000 |
| IFEval loose | 0 | 0 | 1.000 |
| math: bad reply (tag or runaway) | 10 | 112 | 0.000 |
| code: bad reply (tag or runaway) | 0 | 0 | 1.000 |
| IFEval: tag leak | 0 | 0 | 1.000 |

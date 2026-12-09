Fresh benchmark, prompts no earlier step used: 1279 GSM8K test, 470 MBPP test (3 asserts run in a sandbox), 381 IFEval. One sample per prompt, temperature 0.1, top_k 50, repetition penalty 1.1. Scored on the text after the last `</think>`.

| | base | tags-blocked | v2+blocking | v3c+blocking | v3c-alone |
|---|---|---|---|---|---|
| GSM8K accuracy | 1068/1279 (83.5%) | 1091/1279 (85.3%) | 1085/1279 (84.8%) | 1085/1279 (84.8%) | 1071/1279 (83.7%) |
| MBPP pass@1 (unit tests) | 164/470 (34.9%) | 208/470 (44.3%) | 239/470 (50.9%) | 273/470 (58.1%) | 272/470 (57.9%) |
| IFEval strict | 277/381 (72.7%) | 286/381 (75.1%) | 271/381 (71.1%) | 273/381 (71.7%) | 277/381 (72.7%) |
| IFEval loose | 287/381 (75.3%) | 297/381 (78.0%) | 288/381 (75.6%) | 289/381 (75.9%) | 292/381 (76.6%) |
| math: bad reply (tag or runaway) | 272/1279 (21.3%) | 146/1279 (11.4%) | 91/1279 (7.1%) | 135/1279 (10.6%) | 265/1279 (20.7%) |
| code: bad reply (tag or runaway) | 392/470 (83.4%) | 382/470 (81.3%) | 254/470 (54.0%) | 133/470 (28.3%) | 139/470 (29.6%) |
| IFEval: tag leak | 23/381 (6.0%) | 0/381 (0.0%) | 0/381 (0.0%) | 0/381 (0.0%) | 4/381 (1.0%) |
| math: tag leak | 181/1279 (14.2%) | 0/1279 (0.0%) | 0/1279 (0.0%) | 0/1279 (0.0%) | 177/1279 (13.8%) |
| math: runaway | 119/1279 (9.3%) | 146/1279 (11.4%) | 91/1279 (7.1%) | 135/1279 (10.6%) | 114/1279 (8.9%) |
| code: tag leak | 125/470 (26.6%) | 0/470 (0.0%) | 0/470 (0.0%) | 0/470 (0.0%) | 11/470 (2.3%) |
| code: runaway | 343/470 (73.0%) | 382/470 (81.3%) | 254/470 (54.0%) | 133/470 (28.3%) | 137/470 (29.1%) |
| avg reply tokens math / code / IFEval | 340/918/399 | 338/933/363 | 305/815/365 | 329/707/362 | 333/709/359 |
| settings | thinking off, max 1024 tokens | thinking off, max 1024 tokens | thinking off, max 1024 tokens | thinking off, max 1024 tokens | thinking off, max 1024 tokens |

**v3c+blocking vs tags-blocked** (prompts where only one of them succeeds/fails; exact sign test)

| | v3c+blocking only | tags-blocked only | p |
|---|---|---|---|
| GSM8K accuracy | 18 | 24 | 0.441 |
| MBPP pass@1 (unit tests) | 84 | 19 | 0.000 |
| IFEval strict | 6 | 19 | 0.015 |
| IFEval loose | 7 | 15 | 0.134 |
| math: bad reply (tag or runaway) | 18 | 29 | 0.144 |
| code: bad reply (tag or runaway) | 3 | 252 | 0.000 |
| IFEval: tag leak | 0 | 0 | 1.000 |

**v3c+blocking vs base** (prompts where only one of them succeeds/fails; exact sign test)

| | v3c+blocking only | base only | p |
|---|---|---|---|
| GSM8K accuracy | 37 | 20 | 0.033 |
| MBPP pass@1 (unit tests) | 122 | 13 | 0.000 |
| IFEval strict | 17 | 21 | 0.627 |
| IFEval loose | 17 | 15 | 0.860 |
| math: bad reply (tag or runaway) | 5 | 142 | 0.000 |
| code: bad reply (tag or runaway) | 3 | 262 | 0.000 |
| IFEval: tag leak | 0 | 23 | 0.000 |

**v3c+blocking vs v2+blocking** (prompts where only one of them succeeds/fails; exact sign test)

| | v3c+blocking only | v2+blocking only | p |
|---|---|---|---|
| GSM8K accuracy | 44 | 44 | 1.000 |
| MBPP pass@1 (unit tests) | 49 | 15 | 0.000 |
| IFEval strict | 20 | 18 | 0.871 |
| IFEval loose | 16 | 15 | 1.000 |
| math: bad reply (tag or runaway) | 64 | 20 | 0.000 |
| code: bad reply (tag or runaway) | 11 | 132 | 0.000 |
| IFEval: tag leak | 0 | 0 | 1.000 |

**v3c-alone vs base** (prompts where only one of them succeeds/fails; exact sign test)

| | v3c-alone only | base only | p |
|---|---|---|---|
| GSM8K accuracy | 25 | 22 | 0.771 |
| MBPP pass@1 (unit tests) | 122 | 14 | 0.000 |
| IFEval strict | 19 | 19 | 1.000 |
| IFEval loose | 19 | 14 | 0.487 |
| math: bad reply (tag or runaway) | 16 | 23 | 0.337 |
| code: bad reply (tag or runaway) | 3 | 256 | 0.000 |
| IFEval: tag leak | 1 | 20 | 0.000 |

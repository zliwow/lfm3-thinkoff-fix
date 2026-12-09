Fresh benchmark, prompts no earlier step used: 1279 GSM8K test, 470 MBPP test (3 asserts run in a sandbox), 381 IFEval. One sample per prompt, temperature 0.1, top_k 50, repetition penalty 1.1. Scored on the text after the last `</think>`.

| | base | tags-blocked | v2+blocking | v2-alone |
|---|---|---|---|---|
| GSM8K accuracy | 1068/1279 (83.5%) | 1091/1279 (85.3%) | 1085/1279 (84.8%) | 1075/1279 (84.1%) |
| MBPP pass@1 (unit tests) | 164/470 (34.9%) | 208/470 (44.3%) | 239/470 (50.9%) | 214/470 (45.5%) |
| IFEval strict | 278/381 (73.0%) | 286/381 (75.1%) | 271/381 (71.1%) | 267/381 (70.1%) |
| IFEval loose | 288/381 (75.6%) | 297/381 (78.0%) | 288/381 (75.6%) | 281/381 (73.8%) |
| math: bad reply (tag or runaway) | 272/1279 (21.3%) | 146/1279 (11.4%) | 91/1279 (7.1%) | 155/1279 (12.1%) |
| code: bad reply (tag or runaway) | 392/470 (83.4%) | 382/470 (81.3%) | 254/470 (54.0%) | 259/470 (55.1%) |
| IFEval: tag leak | 23/381 (6.0%) | 0/381 (0.0%) | 0/381 (0.0%) | 21/381 (5.5%) |
| math: tag leak | 181/1279 (14.2%) | 0/1279 (0.0%) | 0/1279 (0.0%) | 89/1279 (7.0%) |
| math: runaway | 119/1279 (9.3%) | 146/1279 (11.4%) | 91/1279 (7.1%) | 81/1279 (6.3%) |
| code: tag leak | 125/470 (26.6%) | 0/470 (0.0%) | 0/470 (0.0%) | 54/470 (11.5%) |
| code: runaway | 343/470 (73.0%) | 382/470 (81.3%) | 254/470 (54.0%) | 244/470 (51.9%) |
| avg reply tokens math / code / IFEval | 340/918/399 | 338/933/363 | 305/815/365 | 306/812/392 |
| settings | thinking off, max 1024 tokens | thinking off, max 1024 tokens | thinking off, max 1024 tokens | thinking off, max 1024 tokens |

**v2+blocking vs tags-blocked** (prompts where only one of them succeeds/fails; exact sign test)

| | v2+blocking only | tags-blocked only | p |
|---|---|---|---|
| GSM8K accuracy | 35 | 41 | 0.567 |
| MBPP pass@1 (unit tests) | 49 | 18 | 0.000 |
| IFEval strict | 7 | 22 | 0.008 |
| IFEval loose | 6 | 15 | 0.078 |
| math: bad reply (tag or runaway) | 16 | 71 | 0.000 |
| code: bad reply (tag or runaway) | 1 | 129 | 0.000 |
| IFEval: tag leak | 0 | 0 | 1.000 |

**v2+blocking vs base** (prompts where only one of them succeeds/fails; exact sign test)

| | v2+blocking only | base only | p |
|---|---|---|---|
| GSM8K accuracy | 51 | 34 | 0.082 |
| MBPP pass@1 (unit tests) | 87 | 12 | 0.000 |
| IFEval strict | 16 | 23 | 0.337 |
| IFEval loose | 15 | 15 | 1.000 |
| math: bad reply (tag or runaway) | 5 | 186 | 0.000 |
| code: bad reply (tag or runaway) | 1 | 139 | 0.000 |
| IFEval: tag leak | 0 | 23 | 0.000 |

**v2-alone vs base** (prompts where only one of them succeeds/fails; exact sign test)

| | v2-alone only | base only | p |
|---|---|---|---|
| GSM8K accuracy | 44 | 37 | 0.505 |
| MBPP pass@1 (unit tests) | 66 | 16 | 0.000 |
| IFEval strict | 9 | 20 | 0.061 |
| IFEval loose | 8 | 15 | 0.210 |
| math: bad reply (tag or runaway) | 9 | 126 | 0.000 |
| code: bad reply (tag or runaway) | 1 | 134 | 0.000 |
| IFEval: tag leak | 2 | 4 | 0.688 |

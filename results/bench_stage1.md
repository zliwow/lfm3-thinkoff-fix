Fresh benchmark, prompts no earlier step used: 200 GSM8K test, 200 MBPP test (3 asserts run in a sandbox), 200 IFEval. One sample per prompt, temperature 0.1, top_k 50, repetition penalty 1.1. Scored on the text after the last `</think>`.

| | base | tags-blocked | v2+blocking | v2-alone |
|---|---|---|---|---|
| GSM8K accuracy | 170/200 (85.0%) | 173/200 (86.5%) | 174/200 (87.0%) | 174/200 (87.0%) |
| MBPP pass@1 (unit tests) | 73/200 (36.5%) | 89/200 (44.5%) | 98/200 (49.0%) | 88/200 (44.0%) |
| IFEval strict | 141/200 (70.5%) | 144/200 (72.0%) | 141/200 (70.5%) | 140/200 (70.0%) |
| IFEval loose | 148/200 (74.0%) | 152/200 (76.0%) | 150/200 (75.0%) | 148/200 (74.0%) |
| math: bad reply (tag or runaway) | 44/200 (22.0%) | 22/200 (11.0%) | 13/200 (6.5%) | 26/200 (13.0%) |
| code: bad reply (tag or runaway) | 169/200 (84.5%) | 164/200 (82.0%) | 111/200 (55.5%) | 113/200 (56.5%) |
| IFEval: tag leak | 10/200 (5.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 8/200 (4.0%) |
| math: tag leak | 28/200 (14.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 16/200 (8.0%) |
| math: runaway | 20/200 (10.0%) | 22/200 (11.0%) | 13/200 (6.5%) | 13/200 (6.5%) |
| code: tag leak | 51/200 (25.5%) | 0/200 (0.0%) | 0/200 (0.0%) | 20/200 (10.0%) |
| code: runaway | 149/200 (74.5%) | 164/200 (82.0%) | 111/200 (55.5%) | 109/200 (54.5%) |
| avg reply tokens math / code / IFEval | 338/915/372 | 332/929/341 | 293/815/335 | 300/813/353 |
| settings | thinking off, max 1024 tokens | thinking off, max 1024 tokens | thinking off, max 1024 tokens | thinking off, max 1024 tokens |

**v2+blocking vs tags-blocked** (prompts where only one of them succeeds/fails; exact sign test)

| | v2+blocking only | tags-blocked only | p |
|---|---|---|---|
| GSM8K accuracy | 6 | 5 | 1.000 |
| MBPP pass@1 (unit tests) | 18 | 9 | 0.122 |
| IFEval strict | 4 | 7 | 0.549 |
| IFEval loose | 4 | 6 | 0.754 |
| math: bad reply (tag or runaway) | 1 | 10 | 0.012 |
| code: bad reply (tag or runaway) | 0 | 53 | 0.000 |
| IFEval: tag leak | 0 | 0 | 1.000 |

**v2+blocking vs base** (prompts where only one of them succeeds/fails; exact sign test)

| | v2+blocking only | base only | p |
|---|---|---|---|
| GSM8K accuracy | 7 | 3 | 0.344 |
| MBPP pass@1 (unit tests) | 30 | 5 | 0.000 |
| IFEval strict | 9 | 9 | 1.000 |
| IFEval loose | 8 | 6 | 0.791 |
| math: bad reply (tag or runaway) | 0 | 31 | 0.000 |
| code: bad reply (tag or runaway) | 0 | 58 | 0.000 |
| IFEval: tag leak | 0 | 10 | 0.002 |

**v2-alone vs base** (prompts where only one of them succeeds/fails; exact sign test)

| | v2-alone only | base only | p |
|---|---|---|---|
| GSM8K accuracy | 7 | 3 | 0.344 |
| MBPP pass@1 (unit tests) | 22 | 7 | 0.008 |
| IFEval strict | 6 | 7 | 1.000 |
| IFEval loose | 6 | 6 | 1.000 |
| math: bad reply (tag or runaway) | 1 | 19 | 0.000 |
| code: bad reply (tag or runaway) | 0 | 56 | 0.000 |
| IFEval: tag leak | 1 | 3 | 0.625 |

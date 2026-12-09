Fresh benchmark, prompts no earlier step used: 200 GSM8K test, 200 MBPP test (3 asserts run in a sandbox), 200 IFEval. One sample per prompt, temperature 0.1, top_k 50, repetition penalty 1.1. Scored on the text after the last `</think>`.

| | base | tags-blocked | v2+blocking | v2-alone | thinking-on-hidden |
|---|---|---|---|---|---|
| GSM8K accuracy | 170/200 (85.0%) | 173/200 (86.5%) | 174/200 (87.0%) | 174/200 (87.0%) | 179/200 (89.5%) |
| MBPP pass@1 (unit tests) | 73/200 (36.5%) | 89/200 (44.5%) | 98/200 (49.0%) | 88/200 (44.0%) | 134/200 (67.0%) |
| IFEval strict | 140/200 (70.0%) | 144/200 (72.0%) | 141/200 (70.5%) | 140/200 (70.0%) | 155/200 (77.5%) |
| IFEval loose | 148/200 (74.0%) | 152/200 (76.0%) | 150/200 (75.0%) | 148/200 (74.0%) | 161/200 (80.5%) |
| math: bad reply (tag or runaway) | 44/200 (22.0%) | 22/200 (11.0%) | 13/200 (6.5%) | 26/200 (13.0%) | 7/200 (3.5%) |
| code: bad reply (tag or runaway) | 169/200 (84.5%) | 164/200 (82.0%) | 111/200 (55.5%) | 113/200 (56.5%) | 62/200 (31.0%) |
| IFEval: tag leak | 10/200 (5.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 8/200 (4.0%) | 30/200 (15.0%) |
| math: tag leak | 28/200 (14.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 16/200 (8.0%) | 7/200 (3.5%) |
| math: runaway | 20/200 (10.0%) | 22/200 (11.0%) | 13/200 (6.5%) | 13/200 (6.5%) | 7/200 (3.5%) |
| code: tag leak | 51/200 (25.5%) | 0/200 (0.0%) | 0/200 (0.0%) | 20/200 (10.0%) | 50/200 (25.0%) |
| code: runaway | 149/200 (74.5%) | 164/200 (82.0%) | 111/200 (55.5%) | 109/200 (54.5%) | 62/200 (31.0%) |
| avg reply tokens math / code / IFEval | 338/915/372 | 332/929/341 | 293/815/335 | 300/813/353 | 870/2601/2332 |
| settings | thinking off, max 1024 tokens | thinking off, max 1024 tokens | thinking off, max 1024 tokens | thinking off, max 1024 tokens | thinking on, max 4096 tokens |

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

**v2+blocking vs thinking-on-hidden** (prompts where only one of them succeeds/fails; exact sign test)

| | v2+blocking only | thinking-on-hidden only | p |
|---|---|---|---|
| GSM8K accuracy | 7 | 12 | 0.359 |
| MBPP pass@1 (unit tests) | 7 | 43 | 0.000 |
| IFEval strict | 16 | 30 | 0.054 |
| IFEval loose | 16 | 27 | 0.126 |
| math: bad reply (tag or runaway) | 11 | 5 | 0.210 |
| code: bad reply (tag or runaway) | 65 | 16 | 0.000 |
| IFEval: tag leak | 0 | 30 | 0.000 |

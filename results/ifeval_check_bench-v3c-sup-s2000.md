Fresh benchmark, prompts no earlier step used: 0 GSM8K test, 0 MBPP test (3 asserts run in a sandbox), 381 IFEval. One sample per prompt, temperature 0.1, top_k 50, repetition penalty 1.1. Scored on the text after the last `</think>`.

| | bench-suppress-s2000 | bench-v3c-sup-s2000 |
|---|---|---|
| GSM8K accuracy | 0/0 (0.0%) | 0/0 (0.0%) |
| MBPP pass@1 (unit tests) | 0/0 (0.0%) | 0/0 (0.0%) |
| IFEval strict | 281/381 (73.8%) | 279/381 (73.2%) |
| IFEval loose | 296/381 (77.7%) | 297/381 (78.0%) |
| math: bad reply (tag or runaway) | 0/0 (0.0%) | 0/0 (0.0%) |
| code: bad reply (tag or runaway) | 0/0 (0.0%) | 0/0 (0.0%) |
| IFEval: tag leak | 0/381 (0.0%) | 0/381 (0.0%) |
| math: tag leak | 0/0 (0.0%) | 0/0 (0.0%) |
| math: runaway | 0/0 (0.0%) | 0/0 (0.0%) |
| code: tag leak | 0/0 (0.0%) | 0/0 (0.0%) |
| code: runaway | 0/0 (0.0%) | 0/0 (0.0%) |
| avg reply tokens math / code / IFEval | 0/0/362 | 0/0/363 |
| settings | thinking off, max 1024 tokens | thinking off, max 1024 tokens |

**bench-v3c-sup-s2000 vs bench-suppress-s2000** (prompts where only one of them succeeds/fails; exact sign test)

| | bench-v3c-sup-s2000 only | bench-suppress-s2000 only | p |
|---|---|---|---|
| GSM8K accuracy | 0 | 0 | 1.000 |
| MBPP pass@1 (unit tests) | 0 | 0 | 1.000 |
| IFEval strict | 8 | 10 | 0.815 |
| IFEval loose | 11 | 10 | 1.000 |
| math: bad reply (tag or runaway) | 0 | 0 | 1.000 |
| code: bad reply (tag or runaway) | 0 | 0 | 1.000 |
| IFEval: tag leak | 0 | 0 | 1.000 |

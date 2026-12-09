Fresh benchmark, prompts no earlier step used: 0 GSM8K test, 0 MBPP test (3 asserts run in a sandbox), 381 IFEval. One sample per prompt, temperature 0.1, top_k 50, repetition penalty 1.1. Scored on the text after the last `</think>`.

| | bench-suppress | bench-jitter-sup |
|---|---|---|
| GSM8K accuracy | 0/0 (0.0%) | 0/0 (0.0%) |
| MBPP pass@1 (unit tests) | 0/0 (0.0%) | 0/0 (0.0%) |
| IFEval strict | 286/381 (75.1%) | 275/381 (72.2%) |
| IFEval loose | 297/381 (78.0%) | 296/381 (77.7%) |
| math: bad reply (tag or runaway) | 0/0 (0.0%) | 0/0 (0.0%) |
| code: bad reply (tag or runaway) | 0/0 (0.0%) | 0/0 (0.0%) |
| IFEval: tag leak | 0/381 (0.0%) | 0/381 (0.0%) |
| math: tag leak | 0/0 (0.0%) | 0/0 (0.0%) |
| math: runaway | 0/0 (0.0%) | 0/0 (0.0%) |
| code: tag leak | 0/0 (0.0%) | 0/0 (0.0%) |
| code: runaway | 0/0 (0.0%) | 0/0 (0.0%) |
| avg reply tokens math / code / IFEval | 0/0/363 | 0/0/360 |
| settings | thinking off, max 1024 tokens | thinking off, max 1024 tokens |

**bench-jitter-sup vs bench-suppress** (prompts where only one of them succeeds/fails; exact sign test)

| | bench-jitter-sup only | bench-suppress only | p |
|---|---|---|---|
| GSM8K accuracy | 0 | 0 | 1.000 |
| MBPP pass@1 (unit tests) | 0 | 0 | 1.000 |
| IFEval strict | 13 | 24 | 0.099 |
| IFEval loose | 14 | 15 | 1.000 |
| math: bad reply (tag or runaway) | 0 | 0 | 1.000 |
| code: bad reply (tag or runaway) | 0 | 0 | 1.000 |
| IFEval: tag leak | 0 | 0 | 1.000 |

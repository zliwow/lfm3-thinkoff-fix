Held-out test split: 100 prompts x 3 seeds (0, 1000, 2000), thinking off, temperature 0.1, top_k 50, repetition penalty 1.1, max 1024 new tokens.

| Metric | base | suppress | l22h7-b0.35 |
|---|---|---|---|
| tag leak | 30/300 (10.0%) | 0/300 (0.0%), p=0.00 | 14/300 (4.7%), p=0.04 |
| runaway (non-IFEval hit 1024 tokens) | 13/300 (4.3%) | 20/300 (6.7%), p=0.25 | 8/300 (2.7%), p=0.46 |
| bad = tag or runaway | 40/300 (13.3%) | 20/300 (6.7%), p=0.02 | 20/300 (6.7%), p=0.03 |
| reasoning idioms visible in reply (diagnostic regex) | 34/300 (11.3%) | 28/300 (9.3%), p=0.40 | 20/300 (6.7%), p=0.05 |
| GSM8K correct | 56/60 (93.3%) | 56/60 (93.3%), p=1.00 | 56/60 (93.3%), p=1.00 |
| IFEval strict | 70/90 (77.8%) | 72/90 (80.0%), p=1.00 | 64/90 (71.1%), p=0.03 |
| IFEval loose | 79/90 (87.8%) | 78/90 (86.7%), p=1.00 | 72/90 (80.0%), p=0.11 |
| avg reply tokens | 325 | 309 | 313 |

p = paired sign-flip permutation test vs the first column, prompt as the unit (counts summed over seeds).

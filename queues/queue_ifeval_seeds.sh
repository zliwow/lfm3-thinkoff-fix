#!/bin/bash
cd "$(dirname "$0")/.."
F='Warning|warn\(|causal_mask|Loading weights|deprecated|Redirects|past_key|A new version|double-check'
for seed in 1000 2000; do
  for m in base l22h7-b0.35; do
    if [ "$m" = base ]; then M=""; else M="--model checkpoints/$m"; fi
    .venv/bin/python scripts/measure_leak.py --name ifeval-$m-diag100-s$seed $M --prompts data/diag_prompts.jsonl --split all --category instruction --seed $seed 2>&1 | grep -v -E "$F" > runs/ifeval-$m-diag100-s$seed.log
  done
done
.venv/bin/python scripts/score_ifeval.py ifeval-base-diag100 ifeval-base-diag100-s1000 ifeval-base-diag100-s2000 ifeval-l22h7-b0.35-diag100 ifeval-l22h7-b0.35-diag100-s1000 ifeval-l22h7-b0.35-diag100-s2000 --split all --prompts data/diag_prompts.jsonl 2>&1 | grep -v -i -E "warn|nltk"

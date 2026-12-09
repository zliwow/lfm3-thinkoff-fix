#!/bin/bash
# Quality checks for edit l22h7-b0.35 vs base. Thinking-ON math (GSM8K-train, diag pool) and IFEval (diag pool, thinking off).
cd "$(dirname "$0")/.."
F='Warning|warn\(|causal_mask|Loading weights|deprecated|Redirects|past_key|A new version|double-check'
for m in base l22h7-b0.35; do
  if [ "$m" = base ]; then M=""; else M="--model checkpoints/$m"; fi
  .venv/bin/python scripts/measure_leak.py --name think-$m-math30 $M --prompts data/diag_prompts.jsonl --split all --category math --limit 30 --thinking --max-new-tokens 2560 2>&1 | grep -v -E "$F" > runs/think-$m-math30.log
done
for m in base l22h7-b0.35; do
  if [ "$m" = base ]; then M=""; else M="--model checkpoints/$m"; fi
  .venv/bin/python scripts/measure_leak.py --name ifeval-$m-diag100 $M --prompts data/diag_prompts.jsonl --split all --category instruction 2>&1 | grep -v -E "$F" > runs/ifeval-$m-diag100.log
done
for m in base l22h7-b0.35; do python3 -I -c "
import json; s=json.load(open('runs/think-$m-math30/summary.json'))
rows=[json.loads(l) for l in open('runs/think-$m-math30/results.jsonl')]
print('THINK-ON $m: closed', s['closed']['k'], '/', s['n'], '| math', s['math_accuracy']['k'], '/', s['math_accuracy']['n'], '| hit limit', s['hit_limit']['k'], '| avg tok', round(sum(r['n_tokens'] for r in rows)/len(rows)))"; done
.venv/bin/python scripts/score_ifeval.py ifeval-base-diag100 ifeval-l22h7-b0.35-diag100 --split all --prompts data/diag_prompts.jsonl 2>&1 | grep -v -i -E "warn|nltk"
for m in base l22h7-b0.35; do python3 -I -c "
import json; s=json.load(open('runs/ifeval-$m-diag100/summary.json')); print('IFEVAL-diag $m leak: tag', s['tag_leak']['k'], 'bad', s['bad']['k'], 'start', s['start'])"; done

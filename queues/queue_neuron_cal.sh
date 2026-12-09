#!/bin/bash
# Calibrated neuron edit n22c-b2 (delivers the same shift as hook 23:23:2 after layer 22's post_ffn_norm).
cd "$(dirname "$0")/.."
F='Warning|warn\(|causal_mask|Loading weights|deprecated|Redirects|past_key|A new version|double-check'
M="--prompts data/diag_prompts.jsonl --split all"
run() { name=$1; shift; .venv/bin/python scripts/measure_leak.py --name $name "$@" 2>&1 | grep -v -E "$F" > runs/$name.log; }
.venv/bin/python scripts/tf_eval.py edits/n22-b2.pt edits/n22c-b2.pt --half 1 2>&1 | grep -E "^edit|^n22|items"
for c in math code; do run diag-n22c2-sup-$c $M --category $c --edit edits/n22c-b2.pt --suppress-think; done
for c in math code; do python3 -I scripts/compare_runs.py diag-base-$c diag-suppress-$c diag-first23x2-sup-$c diag-n22c2-sup-$c --split all --prompts data/diag_prompts.jsonl 2>&1 | tail -5 | sed "s/^/[$c] /"; done
run ifeval-suppress-diag100 $M --category instruction --suppress-think
run ifeval-n22c2-sup-diag100 $M --category instruction --edit edits/n22c-b2.pt --suppress-think
.venv/bin/python scripts/score_ifeval.py ifeval-base-diag100 ifeval-suppress-diag100 ifeval-n22c2-sup-diag100 --split all --prompts data/diag_prompts.jsonl 2>&1 | grep -v -i -E "warn|nltk"
run think-n22c2-math30 $M --category math --limit 30 --thinking --max-new-tokens 2560 --edit edits/n22c-b2.pt
python3 -I scripts/compare_runs.py think-base-math30 think-n22c2-math30 --split all --prompts data/diag_prompts.jsonl | tail -3
for r in think-base-math30 think-n22c2-math30; do python3 -I -c "import json; s=json.load(open('runs/$r/summary.json')); print('$r', {k: s.get(k) for k in ['closed', 'math_accuracy', 'hit_limit']})"; done
for c in math code; do run diag-n22c2-$c $M --category $c --edit edits/n22c-b2.pt; done
for c in math code; do python3 -I scripts/compare_runs.py diag-base-$c diag-n22c2-$c diag-n22c2-sup-$c --split all --prompts data/diag_prompts.jsonl 2>&1 | tail -4 | sed "s/^/[$c] /"; done

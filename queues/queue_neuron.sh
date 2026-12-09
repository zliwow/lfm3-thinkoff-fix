#!/bin/bash
# Real neuron edit (not the hook) on diag math + code, with and without tag blocking; IFEval and thinking-on side effects.
cd "$(dirname "$0")/.."
F='Warning|warn\(|causal_mask|Loading weights|deprecated|Redirects|past_key|A new version|double-check'
M="--prompts data/diag_prompts.jsonl --split all"
run() { name=$1; shift; .venv/bin/python scripts/measure_leak.py --name $name "$@" 2>&1 | grep -v -E "$F" > runs/$name.log; }
for c in math code; do
  run diag-n22b2-sup-$c $M --category $c --edit edits/n22-b2.pt --suppress-think
  run diag-n22b3-sup-$c $M --category $c --edit edits/n22-b3.pt --suppress-think
  run diag-n22b3-$c $M --category $c --edit edits/n22-b3.pt
done
run ifeval-suppress-diag100 $M --category instruction --suppress-think
run ifeval-n22b3-sup-diag100 $M --category instruction --edit edits/n22-b3.pt --suppress-think
run think-n22b3-math30 $M --category math --limit 30 --thinking --max-new-tokens 2560 --edit edits/n22-b3.pt
for c in math code; do python3 -I scripts/compare_runs.py diag-base-$c diag-suppress-$c diag-first23x2-sup-$c diag-n22b2-sup-$c diag-n22b3-sup-$c diag-n22b3-$c --split all --prompts data/diag_prompts.jsonl 2>&1 | sed "s/^/[$c] /"; done
.venv/bin/python scripts/score_ifeval.py ifeval-base-diag100 ifeval-suppress-diag100 ifeval-n22b3-sup-diag100 --split all --prompts data/diag_prompts.jsonl 2>&1 | grep -v -i -E "warn|nltk"
python3 -I scripts/compare_runs.py think-base-math30 think-n22b3-math30 --split all --prompts data/diag_prompts.jsonl
for r in think-base-math30 think-n22b3-math30; do python3 -I -c "import json; s=json.load(open('runs/$r/summary.json')); print('$r', {k: s.get(k) for k in ['closed', 'math_accuracy', 'hit_limit']})"; done

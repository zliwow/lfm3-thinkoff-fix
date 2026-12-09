#!/bin/bash
# Where does v2's IFEval cost come from? IFEval 381, tags blocked everywhere, 3 sampling seeds per config:
#   blocked (baseline) | placebo = neuron #326 ablated, no push | hook = push at the last prompt position only, no weight
#   change (no ablation, no stray firing) | edit n22c-b2 (ablation + push + stray firing)
cd "$(dirname "$0")/.."
F='Warning|warn\(|causal_mask|Loading weights|deprecated|Redirects|past_key|A new version|double-check'
B="--prompts data/bench.jsonl --seed-by-id --resume --category instruction --suppress-think"
run() { name=$1; shift; .venv/bin/python scripts/measure_leak.py --name $name $B "$@" 2>&1 | grep -v -E "$F" >> runs/$name.log; echo "done $name $(date)"; }
run bench-ablate-sup-s1000 --edit edits/n22-ablate.pt --seed 1000
run bench-hook23x2-sup --steer 23:23:2
run bench-hook23x2-sup-s1000 --steer 23:23:2 --seed 1000
run bench-suppress-s2000 --seed 2000
run bench-n22c2-sup-s2000 --edit edits/n22c-b2.pt --seed 2000
run bench-ablate-sup-s2000 --edit edits/n22-ablate.pt --seed 2000
run bench-hook23x2-sup-s2000 --steer 23:23:2 --seed 2000
echo "== done $(date)"

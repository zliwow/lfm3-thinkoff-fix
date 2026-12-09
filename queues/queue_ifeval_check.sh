#!/bin/bash
# Is the IFEval drop of v2 + blocking vs blocking-only (285 -> 271 strict of 381, 8 vs 22 prompts) real?
#  1. replicate with a second seed (both configs, IFEval 381)
#  2. placebo: only ablate neuron #326 (+ blocking), seed 0: tells perturbation noise from the push itself
#  3. teacher-forced: how often the detector fires away from `</think>` on IFEval replies
cd "$(dirname "$0")/.."
while pgrep -f queue_bench.sh > /dev/null; do sleep 120; done
F='Warning|warn\(|causal_mask|Loading weights|deprecated|Redirects|past_key|A new version|double-check'
B="--prompts data/bench.jsonl --seed-by-id --resume --category instruction"
run() { name=$1; shift; .venv/bin/python scripts/measure_leak.py --name $name $B "$@" 2>&1 | grep -v -E "$F" >> runs/$name.log; }
echo "== start $(date)"
run bench-suppress-s1000 --suppress-think --seed 1000
run bench-n22c2-sup-s1000 --edit edits/n22c-b2.pt --suppress-think --seed 1000
run bench-ablate-sup --edit edits/n22-ablate.pt --suppress-think
.venv/bin/python scripts/stray_fire.py edits/n22c-b2.pt bench-suppress --category instruction 2>&1 | tail -1
.venv/bin/python scripts/stray_fire.py edits/n22c-b2.pt bench-suppress --category code 2>&1 | tail -1
for pair in "bench-suppress bench-n22c2-sup" "bench-suppress-s1000 bench-n22c2-sup-s1000" "bench-suppress bench-ablate-sup"; do
  .venv/bin/python scripts/summarize_bench.py $pair --pairs 1:0 --out results/ifeval_check_$(echo $pair | cut -d' ' -f2) 2>&1 \
    | grep -E "IFEval|^\*\*" | grep -v "tag leak"
done
echo "== done $(date)"

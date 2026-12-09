#!/bin/bash
# Fresh benchmark (data/bench.jsonl: GSM8K test, MBPP test with unit tests, IFEval; nothing used before), in stages.
#   stage 1: first 200 per category, 4 thinking-off configs        (~8 h)
#   stage 2: thinking on with reasoning hidden, same 600 prompts  (~5 h)
#   stage 3: extend the 4 thinking-off configs to all 2130 prompts (~16 h)
# Prompts are seeded by id (--seed-by-id), so stage 3 keeps the stage-1 samples and only adds the rest (--resume).
cd "$(dirname "$0")/.."
F='Warning|warn\(|causal_mask|Loading weights|deprecated|Redirects|past_key|A new version|double-check'
B="--prompts data/bench.jsonl --seed-by-id --resume"
E="--edit edits/n22c-b2.pt"
run() { name=$1; shift; .venv/bin/python scripts/measure_leak.py --name $name $B "$@" 2>&1 | grep -v -E "$F" >> runs/$name.log
        .venv/bin/python scripts/score_mbpp.py $name 2>&1 | tail -1; }
summ() { out=$1; shift; .venv/bin/python scripts/summarize_bench.py "$@" --out results/$out 2>&1 | grep -v -i -E "warn|nltk"; }
L4="--labels base tags-blocked v2+blocking v2-alone"

echo "== stage 1 $(date)"
run bench-suppress --limit-per-category 200 --suppress-think
run bench-n22c2-sup --limit-per-category 200 $E --suppress-think
run bench-base --limit-per-category 200
run bench-n22c2 --limit-per-category 200 $E
summ bench_stage1 bench-base bench-suppress bench-n22c2-sup bench-n22c2 $L4 --pairs 2:1 2:0 3:0

echo "== stage 2 $(date)"
run bench-think --limit-per-category 200 --thinking --max-new-tokens 4096
summ bench_stage1_think bench-base bench-suppress bench-n22c2-sup bench-n22c2 bench-think $L4 thinking-on-hidden --pairs 2:1 2:4

echo "== stage 3 $(date)"
run bench-suppress --suppress-think
run bench-n22c2-sup $E --suppress-think
run bench-base
run bench-n22c2 $E
summ bench_full bench-base bench-suppress bench-n22c2-sup bench-n22c2 $L4 --pairs 2:1 2:0 3:0
echo "== done $(date)"

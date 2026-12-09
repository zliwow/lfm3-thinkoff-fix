#!/bin/bash
# Is v3c's IFEval gap vs blocking (pooled 21 gained v 37 lost over 3 seeds, nearly all in replies that diverge 200+ chars in) real, or what any
# bit-level change to the weights does (bfloat16 + temperature 0.1 re-rolls ~55% of IFEval replies)?
#   1. rerun the unedited model, same seed, 40 prompts: is generation itself reproducible on MPS?
#   2. do-nothing control edit (edits/jitter.pt), IFEval 381 x seeds 0 / 1000 / 2000, paired with the same blocked baselines
#   3. then resume v3c alone on the full benchmark and write the final table
cd "$(dirname "$0")/.."
F='Warning|warn\(|causal_mask|Loading weights|deprecated|Redirects|past_key|A new version|double-check'
B="--prompts data/bench.jsonl --seed-by-id --resume"
while pgrep -f "measure_leak.py|build_edit|tf_eval.py" > /dev/null; do sleep 30; done
run() { name=$1; shift; .venv/bin/python scripts/measure_leak.py --name $name $B "$@" 2>&1 | grep -v -E "$F" >> runs/$name.log; echo "done $name $* $(date)"; }
summ() { out=$1; shift; .venv/bin/python scripts/summarize_bench.py "$@" --out results/$out 2>&1 | grep -v -i -E "warn|nltk"; }
echo "== start $(date)"
.venv/bin/python scripts/make_jitter_edit.py 2>&1 | grep -v -E "$F"
run bench-suppress-rerun --category instruction --limit-per-category 40 --suppress-think
python3 -I - <<'PY'
import json
A = {r["id"]: r["reply"] for r in map(json.loads, open("runs/bench-suppress/results.jsonl"))}
B = {r["id"]: r["reply"] for r in map(json.loads, open("runs/bench-suppress-rerun/results.jsonl"))}
print(f"rerun of the unedited model, same seed: {sum(A[i] == B[i] for i in B)} of {len(B)} replies byte-identical")
PY
for s in 0 1000 2000; do
  sfx=$([ $s = 0 ] && echo "" || echo "-s$s")
  run bench-jitter-sup$sfx --category instruction --edit edits/jitter.pt --suppress-think --seed $s
  summ ifeval_check_bench-jitter-sup$sfx bench-suppress$sfx bench-jitter-sup$sfx --pairs 1:0 | grep -E "^\| IFEval (strict|loose)"
done
echo "== v3c alone $(date)"
run bench-v3c --edit edits/v3c-b8.pt
.venv/bin/python scripts/score_mbpp.py bench-v3c 2>&1 | grep MBPP
summ bench_v3c_full bench-base bench-suppress bench-n22c2-sup bench-v3c-sup bench-v3c --labels base tags-blocked v2+blocking v3c+blocking v3c-alone --pairs 3:1 3:0 3:2 4:0
echo "== done $(date)"

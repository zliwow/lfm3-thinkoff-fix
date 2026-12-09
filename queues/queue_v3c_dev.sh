#!/bin/bash
# v3c = v3 with the We neuron sparing math (read-out target 0 for math prompts): v3-b8 lost math accuracy on dev2 (138 -> 131, 1 vs 8).
#  1. v3c + blocking on the same dev2 150/150/78 and IFEval diag-100
#  2. after queue_v3_dev.sh is done: all 400 dev2 math prompts for blocking, v3-b8 and v3c (is the math cost of v3-b8 real? does v3c remove it?)
cd "$(dirname "$0")/.."
F='Warning|warn\(|causal_mask|Loading weights|deprecated|Redirects|past_key|A new version|double-check'
D="--prompts data/dev2_prompts.jsonl --seed-by-id --resume"
E=${1:-v3c-b8}; T=${2:-v3cb8}
run() { name=$1; shift; .venv/bin/python scripts/measure_leak.py --name $name "$@" 2>&1 | grep -v -E "$F" >> runs/$name.log; }
report() {
  for c in code math legit_we; do
    python3 -I - "$c" "$@" <<'PY'
import json, re, sys
from math import comb
cat, runs = sys.argv[1], sys.argv[2:]
def sign(u, d):
    n, k = u + d, min(u, d)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
R = {}
for n in runs:
    try: R[n] = {r["id"]: r for r in map(json.loads, open(f"runs/{n}/results.jsonl")) if r["category"] == cat}
    except FileNotFoundError: pass
ids = set.intersection(*[set(v) for v in R.values()]) if R else set()
for n, D in R.items():
    S = [D[i] for i in ids]
    if not S: continue
    we = sum(bool(re.match(r"(<think>)?\s*We\b", r["reply"].strip())) for r in S)
    tag = sum("<think>" in r["reply"] or "</think>" in r["reply"] for r in S)
    acc = f"{sum(bool(r.get('correct')) for r in S)}" if cat == "math" else "-"
    line = f"[{cat:8}] {n:20} n={len(S):3} starts We {we:3} tag {tag:3} hit limit {sum(r['hit_limit'] for r in S):3} correct {acc:>3} avg tok {sum(r['n_tokens'] for r in S)/len(S):.0f}"
    b = R[runs[0]]
    if n != runs[0] and cat == "math":
        u = sum(bool(D[i].get("correct")) and not b[i].get("correct") for i in ids); d = sum(bool(b[i].get("correct")) and not D[i].get("correct") for i in ids)
        line += f" | correct vs {runs[0]}: +{u} -{d} p={sign(u, d):.3f}"
    print(line)
PY
  done
}
echo "== start $(date)"
# ONE model job at a time (16 GB: four at once filled the swap on 2026-12-06 and stalled everything for 8 hours)
while pgrep -f "measure_leak.py|build_edit|tf_eval.py" > /dev/null; do sleep 30; done
run dev2-$T-sup $D --limit-per-category 150 --edit edits/$E.pt --suppress-think
report dev2-suppress dev2-v3b8-sup dev2-$T-sup
.venv/bin/python scripts/score_mbpp.py dev2-suppress dev2-v3b8-sup dev2-$T-sup --prompts data/dev2_prompts.jsonl 2>&1 | grep MBPP
run ifeval-$T-sup-diag100 --prompts data/diag_prompts.jsonl --split all --category instruction --edit edits/$E.pt --suppress-think
.venv/bin/python scripts/score_ifeval.py ifeval-suppress-diag100 ifeval-v3b8-sup-diag100 ifeval-$T-sup-diag100 --split all --prompts data/diag_prompts.jsonl 2>&1 | grep -v -i -E "warn|nltk"
echo "== all 400 dev2 math $(date)"
run dev2-suppress $D --category math --suppress-think
run dev2-v3b8-sup $D --category math --edit edits/v3-b8.pt --suppress-think
run dev2-$T-sup $D --category math --edit edits/$E.pt --suppress-think
report dev2-suppress dev2-v3b8-sup dev2-$T-sup
echo "== damage check (teacher-forced) $(date)"
.venv/bin/python -u scripts/tf_eval.py edits/v3-b8.pt edits/$E.pt edits/v3-ablate.pt edits/n22c-b2.pt 2>&1 | grep -v -E "$F" | tail -8
echo "== v2 on dev2 $(date)"
run dev2-n22c2-sup $D --limit-per-category 150 --edit edits/n22c-b2.pt --suppress-think
report dev2-suppress dev2-base dev2-n22c2-sup dev2-v3b8-sup dev2-$T-sup dev2-v3b8
.venv/bin/python scripts/score_mbpp.py dev2-base dev2-n22c2-sup dev2-v3b8 --prompts data/dev2_prompts.jsonl 2>&1 | grep MBPP
echo "== last v2 hook seed $(date)"
run bench-hook23x2-sup-s2000 --prompts data/bench.jsonl --seed-by-id --resume --category instruction --suppress-think --steer 23:23:2 --seed 2000
.venv/bin/python scripts/summarize_bench.py bench-suppress-s2000 bench-hook23x2-sup-s2000 --pairs 1:0 --out results/ifeval_check_bench-hook23x2-sup-s2000 2>&1 | grep -E "^\| IFEval (strict|loose)"
echo "== done $(date)"

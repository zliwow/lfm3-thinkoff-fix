#!/bin/bash
# HumanEval (164, function-completion format, no tests in the prompt): untouched second code benchmark for v3c. One model job at a time.
cd "$(dirname "$0")/.."
F='Warning|warn\(|causal_mask|Loading weights|deprecated|Redirects|past_key|A new version|double-check'
B="--prompts data/humaneval.jsonl --seed-by-id --resume"
while pgrep -f "measure_leak.py|build_edit|tf_eval.py|queue_longlimit" > /dev/null; do sleep 30; done
run() { name=$1; shift; .venv/bin/python scripts/measure_leak.py --name $name $B "$@" 2>&1 | grep -v -E "$F" >> runs/$name.log; echo "done $name $(date)"; }
echo "== start $(date)"
run he-v3c-sup --edit edits/v3c-b8.pt --suppress-think
run he-suppress --suppress-think
run he-base
run he-v3c --edit edits/v3c-b8.pt
.venv/bin/python scripts/score_humaneval.py he-base he-suppress he-v3c-sup he-v3c 2>&1 | grep HumanEval
python3 -I - <<'PY'
import json, re
from math import comb
def sign(u, d):
    n, k = u + d, min(u, d)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
runs = ["he-base", "he-suppress", "he-v3c-sup", "he-v3c"]
R = {n: {r["id"]: r for r in map(json.loads, open(f"runs/{n}/results.jsonl"))} for n in runs}
M = {n: {r["id"]: r["pass"] for r in map(json.loads, open(f"runs/{n}/mbpp.jsonl"))} for n in runs}
for n in runs:
    S = list(R[n].values())
    we = sum(bool(re.match(r"(<think>)?\s*We\b", r["reply"].strip())) for r in S)
    tag = sum("<think>" in r["reply"] or "</think>" in r["reply"] for r in S)
    print(f"{n:12} n={len(S)} starts We {we:3} tag {tag:3} hit limit {sum(r['hit_limit'] for r in S):3} pass {sum(M[n].values()):3} avg tok {sum(r['n_tokens'] for r in S)/len(S):.0f}")
for a, b in [("he-suppress", "he-v3c-sup"), ("he-base", "he-v3c-sup"), ("he-base", "he-v3c")]:
    ids = list(R[a])
    u = sum(M[b][i] and not M[a][i] for i in ids); d = sum(M[a][i] and not M[b][i] for i in ids)
    hu = sum(R[b][i]["hit_limit"] and not R[a][i]["hit_limit"] for i in ids); hd = sum(R[a][i]["hit_limit"] and not R[b][i]["hit_limit"] for i in ids)
    print(f"{b} vs {a}: pass +{u} -{d} (p={sign(u, d):.3f}); hit limit new {hu} fixed {hd} (p={sign(hu, hd):.3f})")
PY
echo "== done $(date)"

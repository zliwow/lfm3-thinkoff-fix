#!/bin/bash
# Are "runaway" replies really broken, or just slow? Same 100 bench code prompts with a 4096-token limit instead of 1024:
# tags blocked vs v3c + blocking. If blocked replies mostly finish and pass at 4096, the 1024-limit comparison overstates the bug.
cd "$(dirname "$0")/.."
F='Warning|warn\(|causal_mask|Loading weights|deprecated|Redirects|past_key|A new version|double-check'
B="--prompts data/bench.jsonl --seed-by-id --resume --category code --limit-per-category 100 --max-new-tokens 4096 --suppress-think"
while pgrep -f "measure_leak.py|build_edit|tf_eval.py" > /dev/null; do sleep 30; done
run() { name=$1; shift; .venv/bin/python scripts/measure_leak.py --name $name $B "$@" 2>&1 | grep -v -E "$F" >> runs/$name.log; echo "done $name $(date)"; }
echo "== start $(date)"
run bench-v3c-sup-4096 --edit edits/v3c-b8.pt
run bench-suppress-4096
.venv/bin/python scripts/score_mbpp.py bench-suppress-4096 bench-v3c-sup-4096 2>&1 | grep MBPP
python3 -I - <<'PY'
import json
for n in ["bench-suppress-4096", "bench-v3c-sup-4096"]:
    R = [json.loads(l) for l in open(f"runs/{n}/results.jsonl")]
    M = {r["id"]: r["pass"] for r in map(json.loads, open(f"runs/{n}/mbpp.jsonl"))}
    S = {r["id"]: r for r in map(json.loads, open(f"runs/{n[:-5]}/results.jsonl"))}
    M1 = {r["id"]: r["pass"] for r in map(json.loads, open(f"runs/{n[:-5]}/mbpp.jsonl"))}
    ra = [r for r in R if S[r["id"]]["hit_limit"]]
    print(f"{n}: n={len(R)} hit 4096 limit {sum(r['hit_limit'] for r in R)}, avg tok {sum(r['n_tokens'] for r in R)/len(R):.0f}, pass {sum(M[r['id']] for r in R)} "
          f"(at 1024: hit limit {len(ra)}, pass {sum(M1[r['id']] for r in R)}) | of the {len(ra)} that hit 1024: finish by 4096 {sum(not r['hit_limit'] for r in ra)}, pass {sum(M[r['id']] for r in ra)}")
PY
echo "== done $(date)"

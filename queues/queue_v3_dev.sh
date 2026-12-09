#!/bin/bash
# v3 on the dev sets: dev2 code (MBPP train/val WITH asserts) 150, dev2 math 150, the 78 legit-We prompts, IFEval diag-100.
cd "$(dirname "$0")/.."
F='Warning|warn\(|causal_mask|Loading weights|deprecated|Redirects|past_key|A new version|double-check'
D="--prompts data/dev2_prompts.jsonl --seed-by-id --resume --limit-per-category 150"
V3="--edit edits/${1:-v3-b8}.pt"; T=${2:-v3b8}
run() { name=$1; shift; .venv/bin/python scripts/measure_leak.py --name $name "$@" 2>&1 | grep -v -E "$F" >> runs/$name.log; }
cmp() { for c in code math legit_we; do python3 -I scripts/compare_runs.py "$@" --split all --prompts data/dev2_prompts.jsonl 2>/dev/null | tail -$(($# + 0)) | sed "s/^/[$c] /" > /dev/null; done; }
report() {
  for c in code math legit_we; do
    python3 -I - "$c" "$@" <<'PY'
import json, re, sys
cat, runs = sys.argv[1], sys.argv[2:]
P = {json.loads(l)["id"]: json.loads(l) for l in open("data/dev2_prompts.jsonl")}
for n in runs:
    try: R = [r for r in map(json.loads, open(f"runs/{n}/results.jsonl")) if r["category"] == cat]
    except FileNotFoundError: continue
    if not R: continue
    we = sum(bool(re.match(r"(<think>)?\s*We\b", r["reply"].strip())) for r in R)
    tag = sum("<think>" in r["reply"] or "</think>" in r["reply"] for r in R)
    acc = f"{sum(r.get('correct', False) for r in R)}" if cat == "math" else "-"
    print(f"[{cat:8}] {n:22} n={len(R):3} starts We {we:3} tag {tag:3} hit limit {sum(r['hit_limit'] for r in R):3} correct {acc:>3} avg tok {sum(r['n_tokens'] for r in R)/len(R):.0f}")
PY
  done
  .venv/bin/python scripts/score_mbpp.py "$@" --prompts data/dev2_prompts.jsonl 2>&1 | grep MBPP
}
echo "== start $(date)"
run dev2-$T-sup $D $V3 --suppress-think
run dev2-suppress $D --suppress-think
report dev2-suppress dev2-$T-sup
run ifeval-$T-sup-diag100 --prompts data/diag_prompts.jsonl --split all --category instruction $V3 --suppress-think
.venv/bin/python scripts/score_ifeval.py ifeval-base-diag100 ifeval-suppress-diag100 ifeval-n22c2-sup-diag100 ifeval-$T-sup-diag100 --split all --prompts data/diag_prompts.jsonl 2>&1 | grep -v -i -E "warn|nltk"
run dev2-$T $D $V3
run dev2-base $D
run dev2-n22c2-sup $D --edit edits/n22c-b2.pt --suppress-think
report dev2-base dev2-suppress dev2-n22c2-sup dev2-$T-sup dev2-$T
run ifeval-$T-diag100 --prompts data/diag_prompts.jsonl --split all --category instruction $V3
.venv/bin/python scripts/score_ifeval.py ifeval-base-diag100 ifeval-$T-diag100 --split all --prompts data/diag_prompts.jsonl 2>&1 | grep -v -i -E "warn|nltk"
echo "== done $(date)"

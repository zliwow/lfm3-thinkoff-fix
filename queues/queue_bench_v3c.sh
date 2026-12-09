#!/bin/bash
# v3c on the fresh benchmark (data/bench.jsonl, 2130 prompts; same seeds as the existing base / blocked / v2 runs). One model job at a time.
#   1. v3c + blocking: code (unit tests) -> IFEval -> math, with a summary after each part
#   2. IFEval seeds 1000 and 2000 for v3c + blocking (paired with bench-suppress-s1000 / -s2000)
#   3. v3-b8 + blocking on math only: what removing the "We" opening on math costs/gains on fresh prompts (v3c was chosen on dev2 before this ran)
#   4. v3c alone (no blocking), all prompts
cd "$(dirname "$0")/.."
F='Warning|warn\(|causal_mask|Loading weights|deprecated|Redirects|past_key|A new version|double-check'
B="--prompts data/bench.jsonl --seed-by-id --resume"
E=${1:-v3c-b8}; T=${2:-v3c}
while pgrep -f "measure_leak.py|build_edit|tf_eval.py" > /dev/null; do sleep 30; done
run() { name=$1; shift; .venv/bin/python scripts/measure_leak.py --name $name $B "$@" 2>&1 | grep -v -E "$F" >> runs/$name.log; echo "done $name $* $(date)"; }
mbpp() { .venv/bin/python scripts/score_mbpp.py "$@" 2>&1 | grep MBPP; }
summ() { out=$1; shift; .venv/bin/python scripts/summarize_bench.py "$@" --out results/$out 2>&1 | grep -v -i -E "warn|nltk"; }
echo "== start $(date)"
run bench-$T-sup --category code --edit edits/$E.pt --suppress-think
mbpp bench-$T-sup
summ bench_${T}_code bench-suppress bench-n22c2-sup bench-$T-sup --labels tags-blocked v2+blocking $T+blocking --pairs 2:0 2:1 | grep -E "MBPP|code"
run bench-$T-sup --category instruction --edit edits/$E.pt --suppress-think
run bench-$T-sup --category math --edit edits/$E.pt --suppress-think
summ bench_${T}_sup bench-base bench-suppress bench-n22c2-sup bench-$T-sup --labels base tags-blocked v2+blocking $T+blocking --pairs 3:1 3:0 3:2
echo "== IFEval seeds $(date)"
for s in 1000 2000; do
  run bench-$T-sup-s$s --category instruction --edit edits/$E.pt --suppress-think --seed $s
  summ ifeval_check_bench-$T-sup-s$s bench-suppress-s$s bench-$T-sup-s$s --pairs 1:0 | grep -E "^\| IFEval (strict|loose)"
done
echo "== v3-b8 + blocking, math only $(date)"
run bench-v3b8-sup --category math --edit edits/v3-b8.pt --suppress-think
summ bench_v3b8_math bench-suppress bench-$T-sup bench-v3b8-sup --labels tags-blocked $T+blocking v3b8+blocking --pairs 2:0 2:1 | grep -E "GSM8K|math"
echo "== $T alone $(date)"
run bench-$T --edit edits/$E.pt
mbpp bench-$T
summ bench_${T}_full bench-base bench-suppress bench-n22c2-sup bench-$T-sup bench-$T --labels base tags-blocked v2+blocking $T+blocking $T-alone --pairs 3:1 3:0 3:2 4:0
echo "== done $(date)"

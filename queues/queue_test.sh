#!/bin/bash
# Held-out TEST split, run once for the published numbers: base vs suppress-think (cheap fix) vs edit l22h7-b0.35, 3 seeds.
cd "$(dirname "$0")/.."
F='Warning|warn\(|causal_mask|Loading weights|deprecated|Redirects|past_key|A new version|double-check'
for seed in 0 1000 2000; do
  for m in base suppress l22h7-b0.35; do
    case $m in
      base) X="" ;;
      suppress) X="--suppress-think" ;;
      *) X="--model checkpoints/$m" ;;
    esac
    .venv/bin/python scripts/measure_leak.py --name test-$m-s$seed $X --split test --seed $seed 2>&1 | grep -v -E "$F" > runs/test-$m-s$seed.log
  done
  python3 -I scripts/compare_runs.py test-base-s$seed test-suppress-s$seed test-l22h7-b0.35-s$seed --split test
done
.venv/bin/python scripts/score_ifeval.py test-base-s0 test-base-s1000 test-base-s2000 test-suppress-s0 test-suppress-s1000 test-suppress-s2000 test-l22h7-b0.35-s0 test-l22h7-b0.35-s1000 test-l22h7-b0.35-s2000 --split test 2>&1 | grep -v -i -E "warn|nltk"

#!/bin/bash
# Concept test for v2 = first-position push + tag blocking, on diag math + code (base replies come from queue_diag_base.sh).
cd "$(dirname "$0")/.."
until [ -f runs/diag-base-factual/summary.json ]; do sleep 30; done
F='Warning|warn\(|causal_mask|Loading weights|deprecated|Redirects|past_key|A new version|double-check'
for c in math code; do
  .venv/bin/python scripts/measure_leak.py --name diag-suppress-$c --prompts data/diag_prompts.jsonl --split all --category $c --suppress-think 2>&1 | grep -v -E "$F" > runs/diag-suppress-$c.log
  .venv/bin/python scripts/measure_leak.py --name diag-first23x2-sup-$c --prompts data/diag_prompts.jsonl --split all --category $c --suppress-think --steer 23:23:2 2>&1 | grep -v -E "$F" > runs/diag-first23x2-sup-$c.log
done
for c in math code; do python3 -I scripts/compare_runs.py diag-base-$c diag-suppress-$c diag-first23x2-sup-$c --split all --prompts data/diag_prompts.jsonl 2>&1 | sed "s/^/[$c] /"; done

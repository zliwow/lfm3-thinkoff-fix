#!/bin/bash
# Base thinking-off replies on the diag pool's math + code prompts: leak events and clean replies for the teacher-forced harness.
cd "$(dirname "$0")/.."
F='Warning|warn\(|causal_mask|Loading weights|deprecated|Redirects|past_key|A new version|double-check'
for c in math code factual; do
  .venv/bin/python scripts/measure_leak.py --name diag-base-$c --prompts data/diag_prompts.jsonl --split all --category $c 2>&1 | grep -v -E "$F" > runs/diag-base-$c.log
  tail -n 30 runs/diag-base-$c.log | grep -E '"tag_leak"|"bad"|"runaway"|"minutes"' -A1 | head -12
done

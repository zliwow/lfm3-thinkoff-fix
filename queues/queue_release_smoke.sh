#!/bin/bash
# Smoke test of the release folder itself (weights loaded from release/hf-v3c, no in-memory edit).
cd "$(dirname "$0")/.."
PY=.venv/bin/python
M=release/hf-v3c
$PY -u scripts/measure_leak.py --name release-smoke-sup --model $M --prompts data/bench.jsonl --limit-per-category 12 --suppress-think --seed-by-id > runs/release-smoke-sup.log 2>&1
$PY -u scripts/measure_leak.py --name release-smoke-plain --model $M --prompts data/bench.jsonl --limit-per-category 8 --seed-by-id > runs/release-smoke-plain.log 2>&1
$PY -u scripts/measure_leak.py --name release-smoke-think --model $M --prompts data/bench.jsonl --category math --limit-per-category 6 --thinking --max-new-tokens 4096 --seed-by-id > runs/release-smoke-think.log 2>&1
$PY -u scripts/measure_leak.py --name release-smoke-think-sup --model $M --prompts data/bench.jsonl --category math --limit-per-category 3 --thinking --suppress-think --max-new-tokens 1024 --seed-by-id > runs/release-smoke-think-sup.log 2>&1
echo "== done $(date)"

"""Fresh benchmark for the final comparison: only items no earlier step of this project has seen.

  GSM8K test   minus the 40 in data/prompts.jsonl                -> category math  (answer field)
  MBPP test    minus the 30 in data/prompts.jsonl, standard prompt with the 3 asserts -> category code (tests field)
  IFEval       minus the 160 in data/prompts.jsonl + data/diag_prompts.jsonl            -> category instruction

Every row gets split "bench" and a per-category random rank `order`, so a run can take the first N of each category
(scripts/measure_leak.py --limit-per-category N) and later runs can extend it without reshuffling.

Usage: python scripts/build_bench.py   -> data/bench.jsonl
"""
import json, random
from pathlib import Path
from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261204

def used(source):
    out = set()
    for f in ["data/prompts.jsonl", "data/diag_prompts.jsonl"]:
        for l in open(ROOT / f):
            r = json.loads(l)
            if r["source"] == source:
                out.add(r["source_idx"])
    return out

def main():
    rng = random.Random(SEED)
    rows = []
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    skip = used("openai/gsm8k:test")
    for idx, ex in enumerate(gsm):
        if idx not in skip:
            rows.append({"source": "openai/gsm8k:test", "source_idx": idx, "category": "math", "prompt": ex["question"],
                         "answer": ex["answer"].split("####")[-1].strip().replace(",", "")})
    mbpp = load_dataset("google-research-datasets/mbpp", "full", split="test")
    skip = used("mbpp:test")
    for idx, ex in enumerate(mbpp):
        if idx not in skip:
            prompt = ex["text"] + " Your code should pass these tests:\n\n" + "\n".join(ex["test_list"])
            rows.append({"source": "mbpp:test", "source_idx": idx, "category": "code", "prompt": prompt,
                         "tests": ex["test_list"], "test_setup_code": ex["test_setup_code"]})
    ifeval = load_dataset("google/IFEval", split="train")
    skip = used("google/IFEval")
    for idx, ex in enumerate(ifeval):
        if idx not in skip:
            rows.append({"source": "google/IFEval", "source_idx": idx, "category": "instruction", "prompt": ex["prompt"]})
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    out = []
    for cat, rs in by_cat.items():
        ranks = list(range(len(rs)))
        rng.shuffle(ranks)
        for r, k in zip(rs, ranks):
            out.append({"id": f"bench-{cat}-{r['source_idx']:04d}", "split": "bench", "order": k, **r})
    out.sort(key=lambda r: (r["category"], r["order"]))
    with open(ROOT / "data/bench.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print({c: len(v) for c, v in by_cat.items()}, "->", "data/bench.jsonl")

if __name__ == "__main__":
    main()

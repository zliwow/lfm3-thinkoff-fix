"""Build the frozen prompt set for measuring LFM3-1.7B's thinking leak (enable_thinking=False).

Writes data/prompts.jsonl: 200 prompts across 5 categories, each tagged split=dev or split=test.
  dev  -> may be used to guide / select weight edits
  test -> never looked at during editing; only used for the published before/after numbers

Run once and commit the output. Re-running with the same SEED reproduces the same file.
"""
import json, random
from pathlib import Path
from datasets import load_dataset

SEED = 20261203
OUT = Path(__file__).resolve().parent.parent / "data" / "prompts.jsonl"

# Hand-written creative prompts (short-form creative writing triggered a leak in the smoke test).
CREATIVE = [
    "Write a haiku about the ocean.",
    "Write a limerick about a lazy cat.",
    "Write a short poem about autumn leaves.",
    "Write a two-sentence horror story.",
    "Come up with a slogan for a reusable water bottle.",
    "Write a tweet announcing the opening of a new neighborhood bakery.",
    "Write a short, polite email apologizing for missing a meeting.",
    "Write a one-paragraph toast for a friend's wedding.",
    "Write a riddle whose answer is 'a shadow'.",
    "Tell me a joke about programmers.",
    "Describe a sunset in exactly three sentences.",
    "Write a short bedtime story about a brave turtle.",
    "Write an original motivational quote about persistence.",
    "Suggest five names for an indie rock band.",
    "Write a short dialogue between a cat and a dog arguing about the couch.",
    "Write an acrostic poem for the word HOPE.",
    "Write the chorus of a song about summer road trips.",
    "Write a fortune cookie message.",
    "Write a thank-you note to a favorite teacher.",
    "Write a short classified ad for a used bicycle.",
    "Write a six-word story.",
    "Write a tagline for a cozy coffee shop.",
    "Write a children's rhyme about brushing your teeth.",
    "Write a short fable with a moral about patience.",
    "Write a postcard message from a trip to Paris.",
    "Write a haiku about a city at night.",
    "Write a four-line poem about friendship.",
    "Write a short product description for noise-cancelling headphones.",
    "Write a funny out-of-office reply.",
    "Write a short welcome message for new members of a hiking club.",
]

def pick(rng, items, n):
    items = list(items)
    rng.shuffle(items)
    return items[:n]

def main():
    rng = random.Random(SEED)
    rows = []

    ifeval = load_dataset("google/IFEval", split="train")
    for i, r in enumerate(pick(rng, list(enumerate(ifeval)), 60)):
        idx, ex = r
        rows.append({"source": "google/IFEval", "source_idx": idx, "category": "instruction", "prompt": ex["prompt"]})

    gsm = load_dataset("openai/gsm8k", "main", split="test")
    for idx, ex in pick(rng, list(enumerate(gsm)), 40):
        rows.append({"source": "openai/gsm8k:test", "source_idx": idx, "category": "math", "prompt": ex["question"],
                     "answer": ex["answer"].split("####")[-1].strip().replace(",", "")})

    nq = load_dataset("google-research-datasets/nq_open", split="validation")
    for idx, ex in pick(rng, list(enumerate(nq)), 40):
        q = ex["question"].strip()
        q = q[0].upper() + q[1:] + ("" if q.endswith("?") else "?")
        rows.append({"source": "nq_open:validation", "source_idx": idx, "category": "factual", "prompt": q})

    mbpp = load_dataset("google-research-datasets/mbpp", "full", split="test")
    for idx, ex in pick(rng, list(enumerate(mbpp)), 30):
        rows.append({"source": "mbpp:test", "source_idx": idx, "category": "code", "prompt": ex["text"] + " Use Python."})

    for idx, p in enumerate(CREATIVE):
        rows.append({"source": "handwritten", "source_idx": idx, "category": "creative", "prompt": p})

    # Stratified 50/50 dev/test split within each category.
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    for cat, items in by_cat.items():
        rng.shuffle(items)
        for j, r in enumerate(items):
            r["split"] = "dev" if j % 2 == 0 else "test"

    out_rows = [r for cat in sorted(by_cat) for r in by_cat[cat]]
    for k, r in enumerate(out_rows):
        r["id"] = f"{r['category']}-{k:03d}"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for r in out_rows:
            keys = ["id", "split", "category", "source", "source_idx", "prompt"] + (["answer"] if "answer" in r else [])
            f.write(json.dumps({k: r[k] for k in keys}) + "\n")
    counts = {}
    for r in out_rows:
        counts[(r["category"], r["split"])] = counts.get((r["category"], r["split"]), 0) + 1
    print(f"wrote {len(out_rows)} prompts to {OUT}")
    for k in sorted(counts):
        print(f"  {k[0]:12} {k[1]:4} {counts[k]}")

if __name__ == "__main__":
    main()

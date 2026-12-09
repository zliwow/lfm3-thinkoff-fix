"""Build data/diag_prompts.jsonl: a larger prompt pool for *diagnosis* (finding where the reasoning mode is decided).

None of these overlap the test split:
  GSM8K train (test prompts come from GSM8K test), MBPP train/validation/prompt (test uses MBPP test),
  NQ-open train (test uses validation), and IFEval prompts NOT already in data/prompts.jsonl.
Weighted toward code/math/instruction, where the leak happens; factual prompts serve as clean negatives.
"""
import json, random
from pathlib import Path
from datasets import load_dataset, concatenate_datasets

SEED = 7
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "diag_prompts.jsonl"

def main():
    rng = random.Random(SEED)
    used_ifeval = {p["source_idx"] for p in map(json.loads, open(ROOT / "data" / "prompts.jsonl"))
                   if p["source"] == "google/IFEval"}
    rows = []

    gsm = load_dataset("openai/gsm8k", "main", split="train")
    for idx in rng.sample(range(len(gsm)), 150):
        rows.append({"source": "openai/gsm8k:train", "source_idx": idx, "category": "math", "prompt": gsm[idx]["question"],
                     "answer": gsm[idx]["answer"].split("####")[-1].strip().replace(",", "")})

    mbpp = concatenate_datasets([load_dataset("google-research-datasets/mbpp", "full", split=s)
                                 for s in ["train", "validation", "prompt"]])
    for idx in rng.sample(range(len(mbpp)), 150):
        rows.append({"source": "mbpp:train+validation+prompt", "source_idx": idx, "category": "code",
                     "prompt": mbpp[idx]["text"] + " Use Python."})

    ifeval = load_dataset("google/IFEval", split="train")
    free = [i for i in range(len(ifeval)) if i not in used_ifeval]
    for idx in rng.sample(free, 100):
        rows.append({"source": "google/IFEval", "source_idx": idx, "category": "instruction", "prompt": ifeval[idx]["prompt"]})

    nq = load_dataset("google-research-datasets/nq_open", split="train")
    for idx in rng.sample(range(len(nq)), 50):
        q = nq[idx]["question"].strip()
        rows.append({"source": "nq_open:train", "source_idx": idx, "category": "factual",
                     "prompt": q[0].upper() + q[1:] + ("" if q.endswith("?") else "?")})

    with OUT.open("w") as f:
        for k, r in enumerate(rows):
            r = {"id": f"diag-{r['category']}-{k:03d}", "split": "diag", **r}
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} diagnosis prompts to {OUT}")

if __name__ == "__main__":
    main()

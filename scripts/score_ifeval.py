"""Score the IFEval prompts in leak runs with the official IFEval checker (vendored in scripts/ifeval_lib).

Scores the user-visible final answer: special tokens removed, and if a think block leaked, only the text after the
last `</think>` (what a chat client that strips reasoning would show). Prompt-level strict and loose accuracy.

Usage: python scripts/score_ifeval.py base dev-l22h7-b0.35 --split dev
"""
import argparse, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import langdetect
langdetect.DetectorFactory.seed = 0  # the IFEval language check is random otherwise
from datasets import load_dataset
from ifeval_lib import utils

ROOT = Path(__file__).resolve().parent.parent

def final_answer(reply):
    text = reply.split("</think>")[-1]
    return re.sub(r"<\|im_end\|>|<think>|</think>", "", text).strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--prompts", default=str(ROOT / "data/prompts.jsonl"))
    args = ap.parse_args()
    ifeval = load_dataset("google/IFEval", split="train")
    prompts = {json.loads(l)["id"]: json.loads(l) for l in open(args.prompts)}
    print(f"{'run':24} {'n':>3} {'strict':>8} {'loose':>8}")
    for name in args.runs:
        rows = [json.loads(l) for l in open(ROOT / "runs" / name / "results.jsonl")]
        rows = [r for r in rows if prompts[r["id"]]["source"] == "google/IFEval"
                and (args.split == "all" or r["split"] == args.split)]
        strict = loose = 0
        for r in rows:
            doc = ifeval[prompts[r["id"]]["source_idx"]]
            inp = utils.InputExample(key=doc["key"], instruction_id_list=doc["instruction_id_list"],
                                     prompt=doc["prompt"], kwargs=doc["kwargs"])
            resp = final_answer(r["reply"])
            strict += utils.test_instruction_following_strict(inp, resp).follow_all_instructions
            loose += utils.test_instruction_following_loose(inp, resp).follow_all_instructions
        n = len(rows)
        print(f"{name:24} {n:3d} {strict:4d} ({strict/n:.0%}) {loose:4d} ({loose/n:.0%})")

if __name__ == "__main__":
    main()

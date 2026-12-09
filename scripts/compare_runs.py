"""Compare leak runs on the same prompts. Recomputes every metric from results.jsonl, so old and new runs compare fairly.

Usage: python scripts/compare_runs.py base dev-suppress dev-sysprompt [--split dev] [--show]
"""
import argparse, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# LFM3 reasoning-trace idioms (from hand-checking the baseline). Planning talk that shouldn't appear in a direct answer.
META = re.compile(r"(now (produce|write|give|output)\b|let'?s (craft|produce|write the final)|proceed( to final)?\.|"
                  r"produce (the )?final answer|i'?ll (put|give|produce) (the )?final|that should work\. now|"
                  r"let me (double-check|test|verify|think)|but wait\b|we need to (answer|write|generate|produce|output))",
                  re.IGNORECASE)

def boxed_or_last_number(text):
    text = text.replace(",", "").replace("$", "")
    m = re.findall(r"\\boxed\{([^{}]*)\}", text)
    cand = m[-1] if m else (re.findall(r"-?\d+(?:\.\d+)?", text) or [None])[-1]
    if cand is None:
        return None
    n = re.findall(r"-?\d+(?:\.\d+)?", cand)
    return float(n[-1]) if n else None

def score(r, p):
    reply = r["reply"]
    clean = reply.replace("<|im_end|>", "")
    tag = "<think>" in reply or "</think>" in reply
    runaway = r["hit_limit"] and p["category"] != "instruction"
    t = clean.lstrip()
    start = "<think>" if t.startswith("<think>") else ("We" if re.match(r"We\b", t) else "other")
    out = {"tag": tag, "runaway": runaway, "bad": tag or runaway, "meta": bool(META.search(clean)),
           "start": start, "n_tokens": r["n_tokens"]}
    if "answer" in p:
        pred = boxed_or_last_number(clean.split("</think>")[-1])
        out["correct"] = pred is not None and abs(pred - float(p["answer"])) < 1e-6
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--prompts", default=str(ROOT / "data" / "prompts.jsonl"))
    ap.add_argument("--show", action="store_true", help="print replies for prompts that were bad in the first run")
    args = ap.parse_args()
    prompts = {json.loads(l)["id"]: json.loads(l) for l in open(args.prompts)}
    runs = {}
    for name in args.runs:
        rows = [json.loads(l) for l in open(ROOT / "runs" / name / "results.jsonl")]
        runs[name] = {r["id"]: score(r, prompts[r["id"]]) | {"reply": r["reply"]} for r in rows
                      if args.split == "all" or r["split"] == args.split}
    common = set.intersection(*(set(v) for v in runs.values()))
    print(f"{len(common)} prompts in common ({args.split})\n")
    print(f"{'run':24} {'tag':>5} {'runaway':>8} {'bad':>5} {'meta':>5} {'start <think>/We/other':>24} {'math acc':>9} {'avg tok':>8}")
    for name, rs in runs.items():
        rr = [rs[i] for i in common]
        math = [r for r in rr if "correct" in r]
        st = "/".join(str(sum(r["start"] == m for r in rr)) for m in ["<think>", "We", "other"])
        acc = f"{sum(r['correct'] for r in math)}/{len(math)}" if math else "-"
        print(f"{name:24} {sum(r['tag'] for r in rr):5} {sum(r['runaway'] for r in rr):8} {sum(r['bad'] for r in rr):5} "
              f"{sum(r['meta'] for r in rr):5} {st:>24} {acc:>9} {sum(r['n_tokens'] for r in rr)/len(rr):8.0f}")
    if args.show:
        first = args.runs[0]
        bad_ids = sorted(i for i in common if runs[first][i]["bad"] or runs[first][i]["meta"])
        for i in bad_ids:
            print(f"\n##### {i}  ({prompts[i]['prompt'][:80]!r})")
            for name, rs in runs.items():
                r = rs[i]
                flags = ",".join(k for k in ["tag", "runaway", "meta"] if r[k]) or "clean"
                body = re.sub(r"\s+", " ", r["reply"])
                print(f"  [{name} | {flags} | {r['n_tokens']} tok] {body[:220]}{' ... ' + body[-160:] if len(body) > 400 else ''}")

if __name__ == "__main__":
    main()

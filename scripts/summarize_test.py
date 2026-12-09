"""Pool the held-out test runs over seeds into the published table.

For each model (base, suppress, edit) and seed, recomputes from results.jsonl: tag leak, runaway, bad (tag or runaway),
math accuracy (GSM8K), IFEval strict and loose (official checker, scored on the text after the last `</think>`),
and average reply length. Pooled numbers are per prompt-sample (prompts x seeds).
For each model vs base: a paired sign-flip permutation test with the prompt as the unit (counts summed over seeds),
because at temperature 0.1 the seeds of one prompt are strongly correlated.

Usage: python scripts/summarize_test.py [--models base suppress l22h7-b0.35] [--seeds 0 1000 2000] [--out results/test_summary]
"""
import argparse, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_runs import score
from score_ifeval import final_answer

ROOT = Path(__file__).resolve().parent.parent

def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return (c - h, c + h)

def perm_p(diffs, iters=20000, seed=0):
    rng = random.Random(seed)
    obs = abs(sum(diffs))
    if obs == 0:
        return 1.0
    hits = sum(abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= obs for _ in range(iters))
    return hits / iters

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["base", "suppress", "l22h7-b0.35"])
    ap.add_argument("--seeds", nargs="+", default=["0", "1000", "2000"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="results/test_summary")
    ap.add_argument("--pattern", default="test-{m}-s{s}", help="run directory name pattern")
    args = ap.parse_args()

    from datasets import load_dataset
    from ifeval_lib import utils
    ifeval = load_dataset("google/IFEval", split="train")
    prompts = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/prompts.jsonl")}

    def ifeval_scores(p, reply):
        doc = ifeval[p["source_idx"]]
        inp = utils.InputExample(key=doc["key"], instruction_id_list=doc["instruction_id_list"],
                                 prompt=doc["prompt"], kwargs=doc["kwargs"])
        resp = final_answer(reply)
        return (utils.test_instruction_following_strict(inp, resp).follow_all_instructions,
                utils.test_instruction_following_loose(inp, resp).follow_all_instructions)

    # per[model][prompt_id][metric] = count over seeds
    per, seed_rows = {}, {}
    for m in args.models:
        per[m] = {}
        for s in args.seeds:
            rows = [json.loads(l) for l in open(ROOT / "runs" / args.pattern.format(m=m, s=s) / "results.jsonl")]
            rows = [r for r in rows if r["split"] == args.split]
            seed_rows.setdefault(m, {})[s] = len(rows)
            for r in rows:
                p = prompts[r["id"]]
                sc = score(r, p)
                d = per[m].setdefault(r["id"], {"tag": 0, "runaway": 0, "bad": 0, "meta": 0, "tokens": 0, "n": 0})
                d["tag"] += sc["tag"]; d["runaway"] += sc["runaway"]; d["bad"] += sc["bad"]; d["meta"] += sc["meta"]
                d["tokens"] += sc["n_tokens"]; d["n"] += 1
                if "correct" in sc:
                    d["math"] = d.get("math", 0) + sc["correct"]
                if p["source"] == "google/IFEval":
                    st, lo = ifeval_scores(p, r["reply"])
                    d["if_strict"] = d.get("if_strict", 0) + st
                    d["if_loose"] = d.get("if_loose", 0) + lo
    common = sorted(set.intersection(*(set(v) for v in per.values())))
    metrics = [("tag", "tag leak", True), ("runaway", "runaway (non-IFEval hit 1024 tokens)", True),
               ("bad", "bad = tag or runaway", True), ("meta", "reasoning idioms visible in reply (diagnostic regex)", True), ("math", "GSM8K correct", False),
               ("if_strict", "IFEval strict", False), ("if_loose", "IFEval loose", False)]
    summary = {"split": args.split, "seeds": args.seeds, "n_prompts": len(common), "models": {}}
    for m in args.models:
        out = {}
        for key, _, _ in metrics:
            ids = [i for i in common if key in per[m][i]]
            k = sum(per[m][i][key] for i in ids)
            n = sum(per[m][i]["n"] for i in ids)
            lo, hi = wilson(k, n)
            out[key] = {"k": k, "n": n, "rate": k / n if n else 0, "ci95": [lo, hi]}
            if m != args.models[0]:
                diffs = [per[m][i][key] - per[args.models[0]][i][key] for i in ids]
                out[key]["vs_base_p"] = perm_p(diffs)
                out[key]["prompts_up"] = sum(d > 0 for d in diffs)
                out[key]["prompts_down"] = sum(d < 0 for d in diffs)
        out["avg_tokens"] = sum(per[m][i]["tokens"] for i in common) / sum(per[m][i]["n"] for i in common)
        summary["models"][m] = out

    lines = [f"Held-out {args.split} split: {len(common)} prompts x {len(args.seeds)} seeds ({', '.join(args.seeds)}), "
             "thinking off, temperature 0.1, top_k 50, repetition penalty 1.1, max 1024 new tokens.", "",
             "| Metric | " + " | ".join(args.models) + " |", "|---|" + "---|" * len(args.models)]
    for key, label, lower_better in metrics:
        cells = []
        for m in args.models:
            o = summary["models"][m][key]
            c = f"{o['k']}/{o['n']} ({o['rate']:.1%})"
            if "vs_base_p" in o:
                c += f", p={o['vs_base_p']:.2f}"
            cells.append(c)
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("| avg reply tokens | " + " | ".join(f"{summary['models'][m]['avg_tokens']:.0f}" for m in args.models) + " |")
    lines += ["", "p = paired sign-flip permutation test vs the first column, prompt as the unit (counts summed over seeds)."]
    text = "\n".join(lines)
    print(text)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(text + "\n")
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))

if __name__ == "__main__":
    main()

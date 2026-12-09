"""Summarize the fresh benchmark (data/bench.jsonl) for several runs, on the prompts every listed run has finished.

Per run: GSM8K accuracy, MBPP pass@1 (unit tests, from runs/<name>/mbpp.jsonl written by score_mbpp.py), IFEval strict
and loose (official checker), leak rates (tag, runaway = hit the token limit on math/code, bad = either) and reply length.
Answers are scored on what a chat client that hides reasoning shows: the text after the last `</think>`. For thinking-on
runs a reply whose reasoning never closes shows nothing, so it scores as a failure.

Comparisons are paired, prompt as the unit: exact two-sided sign test (McNemar) on prompts where the two runs differ.

Usage: python scripts/summarize_bench.py bench-base bench-suppress bench-n22c2-sup bench-n22c2 \
           --labels base "tags blocked" "v2 + blocking" "v2 alone" --pairs 2:1 2:0 --out results/bench_summary
"""
import argparse, json, math, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_runs import score
from score_ifeval import final_answer
from summarize_test import wilson

ROOT = Path(__file__).resolve().parent.parent

def sign_test(up, down):
    n = up + down
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, j) for j in range(min(up, down) + 1)) / 2 ** n
    return min(1.0, 2 * tail)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--pairs", nargs="*", default=[], help="i:j column pairs to compare (0-based), e.g. 2:1")
    ap.add_argument("--prompts", default=str(ROOT / "data/bench.jsonl"))
    ap.add_argument("--out", default="results/bench_summary")
    args = ap.parse_args()
    labels = args.labels or args.runs
    assert len(labels) == len(args.runs)

    from datasets import load_dataset
    from ifeval_lib import utils
    ifeval = load_dataset("google/IFEval", split="train")
    prompts = {json.loads(l)["id"]: json.loads(l) for l in open(args.prompts)}

    per, info = {}, {}
    for name in args.runs:
        d = ROOT / "runs" / name
        cfg = json.loads((d / "config.json").read_text())
        thinking = cfg["thinking"]
        mb = {json.loads(l)["id"]: json.loads(l)["pass"] for l in open(d / "mbpp.jsonl")} if (d / "mbpp.jsonl").exists() else {}
        per[name] = {}
        for r in map(json.loads, open(d / "results.jsonl")):
            p = prompts[r["id"]]
            sc = score(r, p)
            closed = "</think>" in r["reply"]
            row = {"cat": p["category"], "tokens": r["n_tokens"], "limit": int(r["hit_limit"])}
            if thinking:  # reasoning is expected; failures are reasoning that never closes or a think tag after the close
                row["tag"] = int(not closed or "<think>" in r["reply"].split("</think>")[-1])
                row["runaway"] = int(sc["runaway"])
                row["bad"] = int(row["tag"] or row["runaway"])
            else:
                row |= {"tag": int(sc["tag"]), "runaway": int(sc["runaway"]), "bad": int(sc["bad"])}
            shown = final_answer(r["reply"]) if (closed or not thinking) else ""
            if p["category"] == "math":
                row["correct"] = int(sc["correct"] and (closed or not thinking))
            elif p["category"] == "code":
                assert r["id"] in mb, f"{name}: run scripts/score_mbpp.py {name} first"
                row["pass"] = int(mb[r["id"]])
            else:
                doc = ifeval[p["source_idx"]]
                inp = utils.InputExample(key=doc["key"], instruction_id_list=doc["instruction_id_list"],
                                         prompt=doc["prompt"], kwargs=doc["kwargs"])
                row["strict"] = int(utils.test_instruction_following_strict(inp, shown).follow_all_instructions)
                row["loose"] = int(utils.test_instruction_following_loose(inp, shown).follow_all_instructions)
            per[name][r["id"]] = row
        info[name] = {"thinking": thinking, "max_new_tokens": cfg["max_new_tokens"]}

    common = sorted(set.intersection(*(set(v) for v in per.values())))
    by_cat = {c: [i for i in common if prompts[i]["category"] == c] for c in ["math", "code", "instruction"]}
    metrics = [  # key, category, label, higher is better
        ("correct", "math", "GSM8K accuracy", True), ("pass", "code", "MBPP pass@1 (unit tests)", True),
        ("strict", "instruction", "IFEval strict", True), ("loose", "instruction", "IFEval loose", True),
        ("bad", "math", "math: bad reply (tag or runaway)", False), ("bad", "code", "code: bad reply (tag or runaway)", False),
        ("tag", "instruction", "IFEval: tag leak", False),
        ("tag", "math", "math: tag leak", False), ("runaway", "math", "math: runaway", False),
        ("tag", "code", "code: tag leak", False), ("runaway", "code", "code: runaway", False)]
    summary = {"n": {c: len(v) for c, v in by_cat.items()}, "runs": {}, "pairs": {}}
    for name, lab in zip(args.runs, labels):
        out = {"label": lab, **info[name]}
        for key, cat, _, _ in metrics:
            k, n = sum(per[name][i][key] for i in by_cat[cat]), len(by_cat[cat])
            out[f"{cat}/{key}"] = {"k": k, "n": n, "rate": k / n if n else 0, "ci95": list(wilson(k, n))}
        out["tokens"] = {c: sum(per[name][i]["tokens"] for i in v) / max(len(v), 1) for c, v in by_cat.items()}
        summary["runs"][name] = out
    for pr in args.pairs:
        a, b = (args.runs[int(x)] for x in pr.split(":"))
        res = {}
        for key, cat, _, _ in metrics:
            up = sum(per[a][i][key] > per[b][i][key] for i in by_cat[cat])
            down = sum(per[a][i][key] < per[b][i][key] for i in by_cat[cat])
            res[f"{cat}/{key}"] = {"a_only": up, "b_only": down, "p": sign_test(up, down)}
        summary["pairs"][f"{a} vs {b}"] = res

    nm = summary["n"]
    lines = [f"Fresh benchmark, prompts no earlier step used: {nm['math']} GSM8K test, {nm['code']} MBPP test (3 asserts run in a "
             f"sandbox), {nm['instruction']} IFEval. One sample per prompt, temperature 0.1, top_k 50, repetition penalty 1.1. "
             "Scored on the text after the last `</think>`.", "",
             "| | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    for key, cat, lab, _ in metrics:
        lines.append(f"| {lab} | " + " | ".join(
            f"{summary['runs'][r][f'{cat}/{key}']['k']}/{summary['runs'][r][f'{cat}/{key}']['n']} "
            f"({summary['runs'][r][f'{cat}/{key}']['rate']:.1%})" for r in args.runs) + " |")
    lines.append("| avg reply tokens math / code / IFEval | " + " | ".join(
        "/".join(f"{summary['runs'][r]['tokens'][c]:.0f}" for c in ["math", "code", "instruction"]) for r in args.runs) + " |")
    lines.append("| settings | " + " | ".join(
        ("thinking on" if info[r]["thinking"] else "thinking off") + f", max {info[r]['max_new_tokens']} tokens" for r in args.runs) + " |")
    for pr in args.pairs:
        ia, ib = (int(x) for x in pr.split(":"))
        a, b = args.runs[ia], args.runs[ib]
        lines += ["", f"**{labels[ia]} vs {labels[ib]}** (prompts where only one of them succeeds/fails; exact sign test)", "",
                  "| | " + labels[ia] + " only | " + labels[ib] + " only | p |", "|---|---|---|---|"]
        for key, cat, lab, _ in metrics[:7]:
            x = summary["pairs"][f"{a} vs {b}"][f"{cat}/{key}"]
            lines.append(f"| {lab} | {x['a_only']} | {x['b_only']} | {x['p']:.3f} |")
    text = "\n".join(lines)
    print(text)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(text + "\n")
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))

if __name__ == "__main__":
    main()

"""Run HumanEval's hidden tests on the code in each reply (pass@1), in the same sandbox as score_mbpp.py.

Code is taken from the user-visible final answer: the last fenced block that defines the entry-point function, else all fenced
blocks joined, else an unterminated final block, else the raw text. Program = the original prompt (imports, helper functions,
the stub) + the reply's code + the test + `check(entry_point)`. If the reply's code does not define the function it is treated
as a body and appended to the stub. Results go to runs/<name>/mbpp.jsonl (same format as the MBPP scorer).

Usage: python scripts/score_humaneval.py RUN... | --selftest   (selftest: canonical solutions must all pass, empty code must fail)
"""
import argparse, json, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_mbpp import final_answer, run_one

ROOT = Path(__file__).resolve().parent.parent

def extract(reply, entry):
    text = final_answer(reply)
    blocks = re.findall(r"```[ \t]*(?:python3?|py)?[ \t]*\n(.*?)```", text, re.S)
    if blocks:
        defining = [b for b in blocks if re.search(rf"def\s+{re.escape(entry)}\s*\(", b)]
        return defining[-1] if defining else "\n\n".join(blocks)
    m = re.search(r"```[ \t]*(?:python3?|py)?[ \t]*\n(.*)$", text, re.S)
    return m.group(1) if m else text

def program(p, code):
    if re.search(rf"def\s+{re.escape(p['entry_point'])}\s*\(", code):
        return p["he_prompt"] + "\n    pass\n\n" + code
    return p["he_prompt"] + code          # body only

def score(p, code):
    return run_one(program(p, code), "", [p["test"], f"check({p['entry_point']})"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--prompts", default=str(ROOT / "data/humaneval.jsonl"))
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    P = {json.loads(l)["id"]: json.loads(l) for l in open(args.prompts)}
    if args.selftest:
        ps = list(P.values())
        with ThreadPoolExecutor(8) as ex:
            body = list(ex.map(lambda p: score(p, p["canonical_solution"])[0], ps))
            full = list(ex.map(lambda p: score(p, p["he_prompt"] + p["canonical_solution"])[0], ps))
            fenced = list(ex.map(lambda p: score(p, extract(f"Here it is:\n```python\n{p['he_prompt']}{p['canonical_solution']}```\nDone.<|im_end|>", p["entry_point"]))[0], ps))
            empty = list(ex.map(lambda p: score(p, "")[0], ps))
        print(f"canonical as body {sum(body)}/{len(ps)}, as full function {sum(full)}/{len(ps)}, via a fenced reply {sum(fenced)}/{len(ps)}; empty code passes {sum(empty)}")
        return
    for name in args.runs:
        rows = [r for r in map(json.loads, open(ROOT / "runs" / name / "results.jsonl")) if r["id"] in P]
        jobs = [(r, extract(r["reply"], P[r["id"]]["entry_point"])) for r in rows]
        with ThreadPoolExecutor(8) as ex:
            res = list(ex.map(lambda j: score(P[j[0]["id"]], j[1]), jobs))
        with open(ROOT / "runs" / name / "mbpp.jsonl", "w") as f:
            for (r, code), (ok, err) in zip(jobs, res):
                f.write(json.dumps({"id": r["id"], "pass": ok, "error": err, "code": code}) + "\n")
        print(f"{name:32} HumanEval pass@1 {sum(ok for ok, _ in res)}/{len(res)} ({sum(ok for ok, _ in res) / max(len(res), 1):.1%})")

if __name__ == "__main__":
    main()

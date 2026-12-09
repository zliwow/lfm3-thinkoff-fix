"""Run MBPP unit tests on the code in each reply (pass@1), sandboxed.

Code is taken from the user-visible final answer (text after the last `</think>`, special tokens removed): the last fenced
block that defines the tested function, else all fenced blocks joined, else an unterminated final block (replies cut at
the token limit), else the raw text. Program = test_setup_code + code + the 3 asserts.

Each program runs in its own temp dir under `sandbox-exec` (no network, no file writes outside that dir), with stdin
closed, a 10 s wall-clock timeout and a CPU-time limit. Results go to runs/<name>/mbpp.jsonl.

For thinking-on runs, a reply whose reasoning never closes scores as a failure.

Usage: python scripts/score_mbpp.py bench-base bench-edit [--prompts data/bench.jsonl]
"""
import argparse, json, re, resource, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROFILE = """(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath "{dir}") (literal "/dev/null") (literal "/dev/tty"))
"""

def final_answer(reply):
    return re.sub(r"<\|im_end\|>|<think>|</think>", "", reply.split("</think>")[-1])

def extract_code(reply, tests):
    text = final_answer(reply)
    m = re.search(r"assert\s+(?:not\s+)?\(?\s*(?:set\(|math\.isclose\()?\s*([A-Za-z_]\w*)\s*\(", tests[0])
    name = m.group(1) if m else None
    blocks = re.findall(r"```[ \t]*(?:python3?|py)?[ \t]*\n(.*?)```", text, re.S)
    if blocks:
        defining = [b for b in blocks if name and re.search(rf"def\s+{re.escape(name)}\s*\(", b)]
        return defining[-1] if defining else "\n\n".join(blocks)
    m = re.search(r"```[ \t]*(?:python3?|py)?[ \t]*\n(.*)$", text, re.S)
    return m.group(1) if m else text

def limits():
    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))

def run_one(code, setup, tests):
    with tempfile.TemporaryDirectory() as d:
        d = str(Path(d).resolve())
        prog = Path(d) / "prog.py"
        prog.write_text((setup or "") + "\n" + code + "\n\n" + "\n".join(tests) + "\n")
        prof = Path(d) / "sb.sb"
        prof.write_text(PROFILE.format(dir=d))
        try:
            p = subprocess.run(["sandbox-exec", "-f", str(prof), sys.executable, "-I", str(prog)], cwd=d,
                               stdin=subprocess.DEVNULL, capture_output=True, timeout=10, preexec_fn=limits)
            return p.returncode == 0, (p.stderr.decode(errors="replace").strip().splitlines() or [""])[-1][:200]
        except subprocess.TimeoutExpired:
            return False, "timeout"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--prompts", default=str(ROOT / "data/bench.jsonl"))
    args = ap.parse_args()
    prompts = {json.loads(l)["id"]: json.loads(l) for l in open(args.prompts)}
    for name in args.runs:
        rows = [json.loads(l) for l in open(ROOT / "runs" / name / "results.jsonl")]
        rows = [r for r in rows if "tests" in prompts[r["id"]]]
        cfg = ROOT / "runs" / name / "config.json"
        thinking = cfg.exists() and json.loads(cfg.read_text())["thinking"]
        # thinking on: a client that hides reasoning shows nothing if the reasoning never closes
        jobs = [(r, extract_code(r["reply"], prompts[r["id"]]["tests"]) if (not thinking or "</think>" in r["reply"]) else "")
                for r in rows]
        with ThreadPoolExecutor(8) as ex:
            res = list(ex.map(lambda j: run_one(j[1], prompts[j[0]["id"]]["test_setup_code"], prompts[j[0]["id"]]["tests"]), jobs))
        with open(ROOT / "runs" / name / "mbpp.jsonl", "w") as f:
            for (r, code), (ok, err) in zip(jobs, res):
                f.write(json.dumps({"id": r["id"], "pass": ok, "error": err, "code": code}) + "\n")
        n, k = len(res), sum(ok for ok, _ in res)
        print(f"{name:32} MBPP pass@1 {k}/{n} ({k / max(n, 1):.1%})")

if __name__ == "__main__":
    main()

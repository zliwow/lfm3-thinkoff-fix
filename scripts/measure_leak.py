"""Measure how often LFM3-1.7B leaks thinking when enable_thinking=False.

Usage:
  .venv/bin/python scripts/measure_leak.py --name base                      # all 200 prompts
  .venv/bin/python scripts/measure_leak.py --name base-dev --split dev      # dev split only
  .venv/bin/python scripts/measure_leak.py --name edit1 --model ./checkpoints/edit1 --split dev

Leak definitions:
  tag_leak  (headline metric): the reply contains a <think> or </think> token. With thinking off, the
            chat template already closes the think block (`<think></think>`), so any further think
            token in the reply is a leak.
  soft_leak (secondary, review by hand): no tags, but the reply opens with reasoning-style
            meta-commentary ("Okay, so the user wants...", "Let me think...").

Writes runs/<name>/results.jsonl (one row per prompt) and runs/<name>/summary.json.
"""
import argparse, json, math, platform, re, time, zlib
from pathlib import Path
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = "LiquidAI/LFM3-1.7B"
BASE_REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"

SOFT_LEAK = re.compile(
    r"^\s*(?:(?:okay|ok|alright|hmm|so|well)[,.!]?\s+(?:so\s+|let me|let's|the user|i need|i should|i'll|first)"
    r"|(?:let me|let's)\s+(?:think|see|figure|start|break|work)"
    r"|the user\s+(?:is|wants|asked|has|needs)"
    r"|i need to\b|i should\b|first,?\s+i\b|we need to\b)",
    re.IGNORECASE,
)

def start_mode(reply):
    """How the reply opens: '<think>' (re-opens thinking), 'We' (LFM3's reasoning voice), or 'other'."""
    t = reply.lstrip()
    if t.startswith(THINK_OPEN):
        return "<think>"
    return "We" if re.match(r"We\b", t) else "other"

def boxed_or_last_number(text):
    text = text.replace(",", "").replace("$", "")
    m = re.findall(r"\\boxed\{([^{}]*)\}", text)
    cand = m[-1] if m else (re.findall(r"-?\d+(?:\.\d+)?", text) or [None])[-1]
    if cand is None:
        return None
    n = re.findall(r"-?\d+(?:\.\d+)?", cand)
    return float(n[-1]) if n else None

def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))

def rate(rows, key):
    k, n = sum(r[key] for r in rows), len(rows)
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": [round(lo, 4), round(hi, 4)]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="run name; output goes to runs/<name>/")
    ap.add_argument("--model", default=BASE_MODEL, help="HF repo id or local checkpoint dir")
    ap.add_argument("--revision", default=None, help="defaults to the pinned revision for the base model")
    ap.add_argument("--prompts", default=str(ROOT / "data" / "prompts.jsonl"))
    ap.add_argument("--split", choices=["dev", "test", "all"], default="all")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--greedy", action="store_true", help="greedy decoding instead of the model card's sampling")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--system", default=None, help="optional system prompt")
    ap.add_argument("--suppress-think", action="store_true",
                    help="cheap-fix baseline: forbid <think>/</think> tokens during generation")
    ap.add_argument("--steer", default=None,
                    help='hook-based steering at the last prompt position (prefill only), e.g. "22:22:2" (see steer.py)')
    ap.add_argument("--steer-all", default=None,
                    help='like --steer but also applied at every generated position (decode steps), e.g. "22:22:1"')
    ap.add_argument("--thinking", action="store_true",
                    help="regression check with enable_thinking=True: records whether reasoning closes (</think>) and math accuracy")
    ap.add_argument("--category", default=None, help="only prompts of this category (e.g. math)")
    ap.add_argument("--edit", default=None, help="apply an edit file (edits/*.pt) to the loaded weights")
    ap.add_argument("--limit-per-category", type=int, default=None,
                    help="data/bench.jsonl: only rows with order < N in each category")
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    ap.add_argument("--seed-by-id", action="store_true",
                    help="seed each prompt from its id (not its position), so a run can be extended with the same samples")
    ap.add_argument("--resume", action="store_true",
                    help="keep rows already in runs/<name>/results.jsonl and generate only the missing prompts")
    args = ap.parse_args()

    revision = args.revision or (BASE_REVISION if args.model == BASE_MODEL else None)
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, args.dtype)

    tok = AutoTokenizer.from_pretrained(args.model, revision=revision, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=revision, dtype=dtype,
                                                 trust_remote_code=True).to(dev).eval()
    if args.edit:
        from tf_eval import apply_edit
        apply_edit(model, Path(args.edit).resolve())
    think_ids = {tok.convert_tokens_to_ids(THINK_OPEN), tok.convert_tokens_to_ids(THINK_CLOSE)}
    assert all(isinstance(i, int) and i >= 0 for i in think_ids), "think tokens must be single tokens"

    prompts = [json.loads(l) for l in open(args.prompts)]
    if args.split != "all":
        prompts = [p for p in prompts if p["split"] == args.split]
    if args.category:
        prompts = [p for p in prompts if p["category"] == args.category]
    if args.limit_per_category is not None:
        prompts = [p for p in prompts if p["order"] < args.limit_per_category]
    if args.limit:
        prompts = prompts[: args.limit]

    gen_kwargs = dict(max_new_tokens=args.max_new_tokens)
    if args.greedy:
        gen_kwargs.update(do_sample=False, repetition_penalty=1.1)
    else:  # model card "General" settings
        gen_kwargs.update(do_sample=True, temperature=0.1, top_k=50, repetition_penalty=1.1)

    def steer_vecs(spec):
        D = torch.load(ROOT / "probes/base-diag/directions_strat.pt")
        dirs = dict(zip(D["layers"], D["dirs"]))
        H = torch.load(ROOT / "probes/base-diag/hidden.pt")["hidden"]
        yd = torch.tensor([json.loads(l)["top1_reason"] for l in open(ROOT / "probes/base-diag/probe.jsonl")])
        out = []
        for part in spec.split("+"):
            k, l, beta = int(part.split(":")[0]), int(part.split(":")[1]), float(part.split(":")[2])
            gap = float((H[yd, l] @ dirs[l]).mean() - (H[~yd, l] @ dirs[l]).mean())
            out.append((k, (-beta * gap * dirs[l]).to(dev)))
        return out

    if args.steer_all:  # push at the `</think>` position (prefill) AND at every generated position after it
        for k, vec in steer_vecs(args.steer_all):
            def hook_all(_m, _inp, out, vec=vec):
                h = out[0] if isinstance(out, tuple) else out
                h[:, -1, :] += vec.to(h.dtype)  # prefill: last prompt position; decode: the single new position
                return out
            model.model.layers[k - 1].register_forward_hook(hook_all)
        gen_kwargs["steer_all"] = args.steer_all

    if args.steer:  # simulate a weight edit with a forward hook; applied only during prefill, at the `</think>` position
        D = torch.load(ROOT / "probes/base-diag/directions_strat.pt")
        dirs = dict(zip(D["layers"], D["dirs"]))
        H = torch.load(ROOT / "probes/base-diag/hidden.pt")["hidden"]
        yd = torch.tensor([json.loads(l)["top1_reason"] for l in open(ROOT / "probes/base-diag/probe.jsonl")])
        for part in args.steer.split("+"):
            k, l, beta = int(part.split(":")[0]), int(part.split(":")[1]), float(part.split(":")[2])
            gap = float((H[yd, l] @ dirs[l]).mean() - (H[~yd, l] @ dirs[l]).mean())
            vec = (-beta * gap * dirs[l]).to(dev)
            def hook(_m, _inp, out, vec=vec):
                h = out[0] if isinstance(out, tuple) else out
                if h.shape[1] > 1:  # prefill only
                    h[:, -1, :] += vec.to(h.dtype)
                return out
            model.model.layers[k - 1].register_forward_hook(hook)
        gen_kwargs["steer"] = args.steer

    if args.suppress_think:
        gen_kwargs["suppress_tokens"] = sorted(think_ids)

    out_dir = ROOT / "runs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    # settings that must match for rows to be pooled into one run (the prompt subset may grow)
    config = {k: getattr(args, k) for k in ["model", "prompts", "max_new_tokens", "greedy", "seed", "system", "suppress_think",
                                            "steer", "steer_all", "thinking", "edit", "dtype", "seed_by_id"]} | {"revision": revision}
    rows, done = [], set()
    if args.resume and (out_dir / "results.jsonl").exists():
        old = json.loads((out_dir / "config.json").read_text())
        assert old == config, f"--resume with different settings: {old} vs {config}"
        rows = [json.loads(l) for l in open(out_dir / "results.jsonl")]
        done = {r["id"] for r in rows}
        print(f"resuming: {len(done)} rows kept", flush=True)
    (out_dir / "config.json").write_text(json.dumps(config, indent=1))
    t_start = time.time()
    with open(out_dir / "results.jsonl", "a" if done else "w") as f:
        for i, p in enumerate(prompts):
            if p["id"] in done:
                continue
            msgs = ([{"role": "system", "content": args.system}] if args.system else []) + \
                   [{"role": "user", "content": p["prompt"]}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=args.thinking)
            ids = tok(text, return_tensors="pt", add_special_tokens=False).to(dev)
            torch.manual_seed(args.seed + (zlib.crc32(p['id'].encode()) % 2**31 if args.seed_by_id else i))
            t = time.time()
            with torch.no_grad():
                out = model.generate(**ids, **{k: v for k, v in gen_kwargs.items() if k not in ("steer", "steer_all")})
            new = out[0, ids["input_ids"].shape[1]:].tolist()
            reply = tok.decode(new, skip_special_tokens=False)
            leak_pos = next((j for j, x in enumerate(new) if x in think_ids), None)
            clean = tok.decode(new, skip_special_tokens=True)
            row = {
                **{k: p[k] for k in ["id", "split", "category"]},
                "tag_leak": leak_pos is not None,
                "leak_token_pos": leak_pos,
                "soft_leak": leak_pos is None and bool(SOFT_LEAK.match(clean)),
                "start": start_mode(reply),
                "n_tokens": len(new),
                "hit_limit": len(new) >= args.max_new_tokens and tok.eos_token_id not in new,
                "seconds": round(time.time() - t, 2),
                "reply": reply,
            }
            row["runaway"] = row["hit_limit"] and p["category"] != "instruction"  # IFEval can legitimately be long
            row["closed"] = THINK_CLOSE in reply
            row["bad"] = row["tag_leak"] or row["runaway"]
            if "answer" in p:  # GSM8K: score the final answer (after any leaked think block)
                final = re.sub(r"<\|im_end\|>|<think>|</think>", "", reply.split(THINK_CLOSE)[-1])
                pred = boxed_or_last_number(final)
                row["correct"] = pred is not None and abs(pred - float(p["answer"])) < 1e-6
                if args.thinking and THINK_CLOSE not in reply:
                    row["correct"] = False  # reasoning never closed: no answer delivered
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            tags = "TAG" if row["tag_leak"] else ("soft" if row["soft_leak"] else "")
            print(f"[{i+1}/{len(prompts)}] {p['id']:16} {p['split']:4} {row['n_tokens']:5} tok "
                  f"{row['seconds']:6.1f}s {tags}", flush=True)

    summary = {
        "name": args.name, "model": args.model, "revision": revision, "split": args.split,
        "n": len(rows), "gen_kwargs": gen_kwargs, "edit": args.edit, "system": args.system, "dtype": args.dtype, "device": dev,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "python": platform.python_version()},
        "minutes": round((time.time() - t_start) / 60, 1),
        "tag_leak": rate(rows, "tag_leak"),
        "soft_leak": rate(rows, "soft_leak"),
        "hit_limit": rate(rows, "hit_limit"),
        "runaway": rate(rows, "runaway"),
        "closed": rate(rows, "closed"),
        "thinking": args.thinking,
        "bad": rate(rows, "bad"),
        "math_accuracy": rate([r for r in rows if "correct" in r], "correct"),
        "start": {m: sum(r["start"] == m for r in rows) for m in ["<think>", "We", "other"]},
        "by_split": {s: rate([r for r in rows if r["split"] == s], "tag_leak")
                     for s in sorted({r["split"] for r in rows})},
        "by_category": {c: rate([r for r in rows if r["category"] == c], "tag_leak")
                        for c in sorted({r["category"] for r in rows})},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ["tag_leak", "bad", "runaway", "closed", "math_accuracy", "start", "by_split", "by_category", "minutes"]}, indent=2))

if __name__ == "__main__":
    main()

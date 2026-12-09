"""How often the v2 detector neuron fires away from `</think>`, on a run's replies (teacher-forced, thinking off).

The edit only changes layer L's MLP, so the MLP input there is the same with or without it: run the base model, capture
x = MLP input, and compute the neuron's share of the full push, gate(a.x) / gate(1) with gate(z) = silu(k z) * z.

Usage: python scripts/stray_fire.py edits/n22c-b2.pt bench-suppress --category instruction [--prompts data/bench.jsonl]
Writes runs/<run>/stray_<edit>.jsonl: per reply, max share and the number of positions over 5% / 20%.
"""
import argparse, json, sys
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import load, prompt_ids

ROOT = Path(__file__).resolve().parent.parent

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("edit"); ap.add_argument("run")
    ap.add_argument("--category", default=None)
    ap.add_argument("--prompts", default=str(ROOT / "data/bench.jsonl"))
    args = ap.parse_args()
    E = torch.load(ROOT / args.edit)
    a, k, L = E["a"].float(), E["k"], E["layer"]
    gate = lambda z: F.silu(k * z) * z
    ref = float(gate(torch.tensor(1.0)))
    tok, model, dev = load("LiquidAI/LFM3-1.7B")
    P = {json.loads(l)["id"]: json.loads(l) for l in open(args.prompts)}
    cap = {}
    model.model.layers[L].feed_forward.register_forward_pre_hook(lambda m, i: cap.__setitem__("x", i[0][0]))
    rows = [json.loads(l) for l in open(ROOT / "runs" / args.run / "results.jsonl")]
    rows = [r for r in rows if args.category is None or r["category"] == args.category]
    out = ROOT / "runs" / args.run / f"stray_{Path(args.edit).stem}.jsonl"
    allshare = []
    with open(out, "w") as f, torch.no_grad():
        for r in rows:
            pids = prompt_ids(tok, P[r["id"]]["prompt"], dev)["input_ids"]
            rid = tok(r["reply"], add_special_tokens=False)["input_ids"]
            ids = torch.cat([pids, torch.tensor([rid], device=dev)], 1)
            model.model(input_ids=ids)
            sh = (gate(cap["x"].float().cpu() @ a) / ref)
            at_close, reply_sh = float(sh[pids.shape[1] - 1]), sh[pids.shape[1]:].abs()
            allshare.append(reply_sh)
            f.write(json.dumps({"id": r["id"], "at_close": round(at_close, 3), "max": round(float(reply_sh.max()), 4),
                                "n_over5": int((reply_sh > 0.05).sum()), "n_over20": int((reply_sh > 0.2).sum()),
                                "n": len(reply_sh)}) + "\n")
    s = torch.cat(allshare)
    print(f"{args.run} ({len(rows)} replies, {len(s)} reply positions): share mean {s.mean():.5f}, p99 {s.quantile(0.99):.4f}, "
          f"max {s.max():.3f}; positions over 5%: {int((s > 0.05).sum())}, over 20%: {int((s > 0.2).sum())} -> {out.relative_to(ROOT)}")

if __name__ == "__main__":
    main()

"""Hook-based steering test (no weight changes yet): at the `</think>` position of thinking-OFF prompts,
push the residual stream away from the reasoning-mode direction, then read the fast proxy on dev.

  inject at layer k (output of decoder layer k-1), direction r_l from probes/base-diag/directions_strat.pt,
  shift = -beta * gap_l * r_l   where gap_l = mean projection(reasoning starts) - mean projection(answer starts)

Reports per config: reasoning top-1 count, mean p_reason, and KL vs base on prompts that were already clean
(KL close to 0 means clean prompts are left alone).
"""
import json, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import load, prompt_ids, reason_ids

ROOT = Path(__file__).resolve().parent.parent

def main():
    # each config: "k:l:beta" or several joined with "+", e.g. "18:18:1+22:22:1"
    configs = [[tuple(map(float, part.split(":"))) for part in c.split("+")] for c in sys.argv[1:]]
    D = torch.load(ROOT / "probes/base-diag/directions_strat.pt")
    dirs = dict(zip(D["layers"], D["dirs"]))
    rows = [json.loads(l) for l in open(ROOT / "probes/base-diag/probe.jsonl")]
    H = torch.load(ROOT / "probes/base-diag/hidden.pt")["hidden"]
    y = torch.tensor([r["top1_reason"] for r in rows])
    gaps = {l: float((H[y, l] @ r).mean() - (H[~y, l] @ r).mean()) for l, r in dirs.items()}
    clean_proj = {l: (H[~y, l] @ r) for l, r in dirs.items()}

    tok, model, dev = load("LiquidAI/LFM3-1.7B")
    think_id, we_id = reason_ids(tok)
    prompts = [json.loads(l) for l in open(ROOT / "data/prompts.jsonl")]
    prompts = [p for p in prompts if p["split"] == "dev"]
    inputs = [prompt_ids(tok, p["prompt"], dev) for p in prompts]

    shift = {}  # layer index k -> vector added at the last position of decoder layer k-1's output
    def make_hook(k):
        def hook(_m, _inp, out):
            v = shift.get(k)
            if v is None:
                return out
            h = out[0] if isinstance(out, tuple) else out
            if isinstance(v, tuple):  # gated clamp: (direction, theta, beta)
                r, theta, beta = v
                proj = h[:, -1, :].float() @ r
                h[:, -1, :] -= (beta * torch.relu(proj - theta))[:, None].to(h.dtype) * r.to(h.dtype)
            else:
                h[:, -1, :] += v.to(h.dtype)
            return out
        return hook
    for k in range(1, len(model.model.layers) + 1):
        model.model.layers[k - 1].register_forward_hook(make_hook(k))

    @torch.no_grad()
    def run():
        logp = []
        for ids in inputs:
            logp.append(model(**ids).logits[0, -1].float().log_softmax(-1).cpu())
        return torch.stack(logp)

    base = run()
    p_reason_base = base[:, think_id].exp() + base[:, we_id].exp()
    top_base = base.argmax(-1)
    clean = ~((top_base == think_id) | (top_base == we_id))
    print(f"base: top1 reasoning {int((~clean).sum())}/100, mean p_reason {float(p_reason_base.mean()):.3f}")
    print(f"{'config (k:l:beta)':>22} {'top1 reasoning':>15} {'mean p_reason':>14} {'KL clean':>9}  new top1 for prev-reasoning prompts")
    for cfg in configs:
        shift.clear()
        for part in cfg:
            k, l, beta = int(part[0]), int(part[1]), part[2]
            if len(part) == 4:  # clamp mode
                theta = float(torch.quantile(clean_proj[l], part[3]))
                shift[k] = (dirs[l].to(dev), theta, beta)
            else:
                shift[k] = shift.get(k, 0) + (-beta * gaps[l] * dirs[l]).to(dev)
        lp = run()
        shift.clear()
        pr = lp[:, think_id].exp() + lp[:, we_id].exp()
        top = lp.argmax(-1)
        reasoning = (top == think_id) | (top == we_id)
        kl = (base[clean].exp() * (base[clean] - lp[clean])).sum(-1).mean()
        new_tops = {}
        for t in top[~clean].tolist():
            s = tok.decode([t]); new_tops[s] = new_tops.get(s, 0) + 1
        name = "+".join(":".join(f"{x:g}" for x in part) for part in cfg)
        print(f"{name:>22} {int(reasoning.sum()):15d} {float(pr.mean()):14.3f} {float(kl):9.4f}  "
              f"{dict(sorted(new_tops.items(), key=lambda x: -x[1])[:6])}")

if __name__ == "__main__":
    main()

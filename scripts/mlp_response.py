"""How much of a push along the reasoning direction, added to an attention layer's output at `</think>`, survives that
layer's MLP? Adds c*gap*r to self_attn output (last position) and measures the change at the layer output (and at
the final layer) projected on r. Survival 1.0 = MLP leaves it alone; ~0 = MLP cancels it."""
import json, sys, torch
sys.path.insert(0, "scripts")
from probe import load, prompt_ids
tok, model, dev = load("LiquidAI/LFM3-1.7B")
Dd = torch.load("probes/base-diag/directions_strat.pt"); dirs = dict(zip(Dd["layers"], Dd["dirs"]))
Hd = torch.load("probes/base-diag/hidden.pt")["hidden"]
yd = torch.tensor([json.loads(l)["top1_reason"] for l in open("probes/base-diag/probe.jsonl")])
gaps = {l: float((Hd[yd, l] @ r).mean() - (Hd[~yd, l] @ r).mean()) for l, r in dirs.items()}
devp = [json.loads(l) for l in open("data/prompts.jsonl") if json.loads(l)["split"] == "dev"][:40]
inputs = [prompt_ids(tok, p["prompt"], dev)["input_ids"] for p in devp]
state = {"add": None}
def attn_hook(m, a, o):
    if state["add"] is not None:
        o[0][0, -1] += state["add"].to(o[0].dtype)
    return o
cap = {}
@torch.no_grad()
def run(L):
    outs, fin = [], []
    for ids in inputs:
        o = model(input_ids=ids, output_hidden_states=True)
        outs.append(o.hidden_states[L + 1][0, -1].float()); fin.append(o.hidden_states[23][0, -1].float())
    return torch.stack(outs), torch.stack(fin)
for L in [2, 6, 10, 14, 18, 22]:
    r = dirs[L + 1].to(dev); g = gaps[L + 1]
    r23 = dirs[23].to(dev); g23 = gaps[23]
    h = model.model.layers[L].self_attn.register_forward_hook(attn_hook)
    state["add"] = None; b_out, b_fin = run(L)
    res = []
    for c in [-0.5, -2.0]:
        state["add"] = c * g * r
        o_out, o_fin = run(L)
        surv = float(((o_out - b_out) @ r).mean()) / (c * g)
        downstream = float(((o_fin - b_fin) @ r23).mean()) / g23
        res.append(f"c={c:+.1f}: survives layer {surv:+.2f}, reaches idx23 {downstream:+.2f} gap")
    state["add"] = None; h.remove()
    print(f"layer {L:2d} (dir idx {L+1}): " + " | ".join(res))

"""Edit v2: "after `</think>`, stay out of reasoning mode", with a selective trigger. Two rank-1 pieces in one layer.

v1 keyed the push on head 7's 128-dim value vector, where `</think>` is only partly separable (other tokens' read-out had
p99 0.38 against 0.63 for `</think>`), so the head nudged every reply position. v2:

  1. v_proj (KV group g):   W_v[g] += s * e a^T
       a (2048, the layer's normalized attention input): ridge fit, a.x ~ 1 at `</think>` positions, ~ 0 everywhere else
         (prompt and reply tokens, `<think>`, thinking-ON reasoning). The residual stream separates the token far better.
       e (128): the direction in group g's value space that ordinary values use least (smallest eigenvector of E[v v^T]);
         s: the median value norm. So `</think>` carries a strong, otherwise-unused "marker" component s*e.
  2. o_proj, every head h in group g:   W_o[:, h] += (c_h - W_o[:, h] e) e^T     (head h now maps e to c_h)
       target heads: c = -beta * gap * r / (sum gate*att  *  s * mean a.x(</think>))   (same calibration as v1)
       other heads in the group: c_h = 0, so they ignore the marker.

Fit data: replays of base replies whose prompt id hashes to half 0 (crc32 % 2 == 0); half 1 is held out for checking
the trigger's selectivity (and for scripts/tf_eval.py --half 1).

Usage: python scripts/build_edit_v2.py --name v2-b0.35 --layer 22 --heads 7 --beta 0.35
"""
import argparse, json, sys, zlib
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import load, prompt_ids
from tf_eval import build_items

ROOT = Path(__file__).resolve().parent.parent

def half(item_id):
    return zlib.crc32(item_id.encode()) % 2

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--layer", type=int, default=22)
    ap.add_argument("--heads", type=int, nargs="+", default=[7])
    ap.add_argument("--beta", type=float, default=0.35)
    ap.add_argument("--lam", type=float, default=30.0, help="weight of negatives vs positives in the ridge fit")
    ap.add_argument("--mu", type=float, default=1e-4, help="ridge penalty")
    ap.add_argument("--fit-cache", default="probes/v2_fit/stats.pt")
    ap.add_argument("--s-scale", type=float, default=10.0,
                    help="marker size in units of the median value norm; larger = natural e-components matter less")
    ap.add_argument("--dry", action="store_true", help="only report the trigger fit, save nothing")
    args = ap.parse_args()

    tok, model, dev = load("LiquidAI/LFM3-1.7B")
    cfg = model.config
    H, KV, D, HID = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.hidden_size
    group = H // KV
    gs = {h // group for h in args.heads}
    assert len(gs) == 1, "target heads must share one KV group"
    g = gs.pop()
    L = args.layer
    attn = model.model.layers[L].self_attn
    close_id = tok.convert_tokens_to_ids("</think>")

    # ---- collect layer-L attention inputs: Gram matrices on half 0, held-out samples on half 1 -------------------------
    fit_cache = ROOT / args.fit_cache
    if fit_cache.exists():
        S = torch.load(fit_cache)
    else:
        items = build_items(tok)
        cap = {}
        hk = attn.register_forward_pre_hook(lambda m, a, kw: cap.__setitem__("x", kw["hidden_states"][0]), with_kwargs=True)
        Wv = attn.v_proj.weight[g * D:(g + 1) * D].float()
        S = {"G_neg": torch.zeros(HID, HID, dtype=torch.float64), "G_pos": torch.zeros(HID, HID, dtype=torch.float64),
             "b_pos": torch.zeros(HID, dtype=torch.float64), "n_neg": 0, "n_pos": 0,
             "V2": torch.zeros(D, D, dtype=torch.float64), "vnorms": [],
             "held_pos": [], "held_neg": [], "held_neg_kind": [], "fit_pos": [], "fit_neg_sample": []}
        gen = torch.Generator().manual_seed(0)
        done = set()
        with torch.no_grad():
            for it in items:
                key = (it["id"], it["kind"], it["run"])
                if key in done:
                    continue
                done.add(key)
                rid = tok(it["reply"], add_special_tokens=False)["input_ids"]
                if it["kind"] == "on":     # full trace up to the generated </think> plus some answer
                    cut = rid.index(close_id) + 32 if close_id in rid else 768
                    rid = rid[:cut]
                else:
                    rid = rid[:768]
                pids = prompt_ids(tok, it["prompt"], dev, thinking=it["thinking"])["input_ids"]
                ids = torch.cat([pids, torch.tensor([rid], device=dev)], 1)
                model.model(input_ids=ids)
                x = cap["x"].float()
                pos = (ids[0] == close_id)
                xp, xn = x[pos], x[~pos]
                if half(it["id"]) == 0:
                    S["G_pos"] += (xp.T @ xp).cpu().double(); S["b_pos"] += xp.sum(0).cpu().double(); S["n_pos"] += len(xp)
                    S["G_neg"] += (xn.T @ xn).cpu().double(); S["n_neg"] += len(xn)
                    v = xn @ Wv.T
                    S["V2"] += (v.T @ v).cpu().double(); S["vnorms"].append(v.norm(dim=1).cpu())
                    S["fit_pos"].append(xp.cpu())
                    idx = torch.randint(0, len(xn), (min(64, len(xn)),), generator=gen)
                    S["fit_neg_sample"].append(xn[idx.to(xn.device)].cpu())
                else:
                    S["held_pos"].append(xp.cpu()); S["held_neg"].append(xn.cpu().half())
                    S["held_neg_kind"] += [it["kind"]] * len(xn)
        hk.remove()
        for k in ["held_pos", "held_neg", "fit_pos", "fit_neg_sample", "vnorms"]:
            S[k] = torch.cat(S[k])
        fit_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(S, fit_cache)
    print(f"fit positions: {S['n_pos']} </think>, {S['n_neg']} others | held-out: {len(S['held_pos'])} </think>, "
          f"{len(S['held_neg'])} others")

    # ---- trigger a ---------------------------------------------------------------------------------------------------
    A = S["G_pos"] / S["n_pos"] + args.lam * S["G_neg"] / S["n_neg"] + args.mu * torch.eye(HID, dtype=torch.float64)
    a = torch.linalg.solve(A, S["b_pos"] / S["n_pos"]).float()
    def stats(xp, xn, label):
        sp, sn = xp.float() @ a, (xn.float() @ a).abs()
        q = torch.quantile(sn[torch.randperm(len(sn))[:200000]], torch.tensor([0.99, 0.999]))
        print(f"  {label:9} a.x  </think>: mean {sp.mean():.3f} min {sp.min():.3f} | others |a.x|: mean {sn.mean():.4f} "
              f"p99 {q[0]:.3f} p99.9 {q[1]:.3f} max {sn.max():.3f}")
        return sp, sn
    print("trigger read-out (target 1 at </think>, 0 elsewhere):")
    stats(S["fit_pos"], S["fit_neg_sample"], "fit")
    sp, sn = stats(S["held_pos"], S["held_neg"], "held-out")
    kinds = S["held_neg_kind"]
    for k in ["clean", "leaky", "on"]:
        m = torch.tensor([kk == k for kk in kinds])
        if m.any():
            print(f"    held-out {k:5} positions: max |a.x| {sn[m].max():.3f}, share > 0.1: {(sn[m] > 0.1).float().mean():.5f}")
    pos_mean = float(S["fit_pos"].float().mm(a[:, None]).mean())
    if args.dry:
        return

    # ---- marker direction e and scale s ------------------------------------------------------------------------------
    M = S["V2"] / S["n_neg"]
    evals, evecs = torch.linalg.eigh(M)
    e = evecs[:, 0].float()
    s = args.s_scale * float(S["vnorms"].median())
    print(f"value space of group {g}: marker size s {s:.2f}; rms of v.e along least-used direction {evals[0].sqrt():.4f} "
          f"(largest {evals[-1].sqrt():.2f})")

    # ---- write vector (same calibration as v1) -------------------------------------------------------------------------
    Dd = torch.load(ROOT / "probes/base-diag/directions_strat.pt")
    dirs = dict(zip(Dd["layers"], Dd["dirs"]))
    Hd = torch.load(ROOT / "probes/base-diag/hidden.pt")["hidden"]
    yd = torch.tensor([json.loads(l)["top1_reason"] for l in open(ROOT / "probes/base-diag/probe.jsonl")])
    r = dirs[L + 1]
    gap = float((Hd[yd, L + 1] @ r).mean() - (Hd[~yd, L + 1] @ r).mean())
    hs = json.load(open(ROOT / "probes/heads_dev/summary.json"))[str(L)]
    ga = sum(hs[str(h)]["ga"] for h in args.heads)
    c = -args.beta * gap * r / (ga * s * pos_mean)
    print(f"gap {gap:.2f}, sum gate*att {ga:.3f}, mean a.x at </think> {pos_mean:.3f}, |c| {c.norm():.2f}")

    # ---- deltas --------------------------------------------------------------------------------------------------------
    Wv, Wo = attn.v_proj.weight, attn.o_proj.weight
    dv = torch.zeros(Wv.shape)
    dv[g * D:(g + 1) * D] = s * torch.outer(e, a)
    do = torch.zeros(Wo.shape)
    for h in range(g * group, (g + 1) * group):
        m_h = Wo[:, h * D:(h + 1) * D].float().cpu() @ e
        target = c if h in args.heads else torch.zeros_like(c)
        do[:, h * D:(h + 1) * D] = torch.outer(target - m_h, e)
    full = {f"model.layers.{L}.self_attn.v_proj.weight": dv, f"model.layers.{L}.self_attn.o_proj.weight": do}
    eff = {}
    for name, d in full.items():
        W = dict(model.named_parameters())[name].float().cpu()
        e_ = (W + d).to(torch.bfloat16).float() - W
        eff[name] = e_
        nz = d.abs().sum(1) > 0
        print(f"  {name.split('.', 3)[-1]:26} |delta| {d.norm():.3f} vs |W| {W.norm():.2f} (touched rows/cols block); "
              f"bf16 rounding error {(e_ - d).norm() / d.norm():.1%}")
    out = ROOT / "edits" / f"{args.name}.pt"
    torch.save({"full_deltas": eff, "a": a, "e": e, "s": s, "c": c, "group": g, "layer": L, "args": vars(args)}, out)
    print(f"saved {out.relative_to(ROOT)}")

if __name__ == "__main__":
    main()

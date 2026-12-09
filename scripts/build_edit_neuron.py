"""Edit v2 (neuron form): push out of reasoning mode only AT the `</think>` position, which predicts the first reply token.

Why: 90% of bad thinking-off replies start with `<think>` or "We"; replies that start otherwise are ~1% bad. v1 pushed at
every reply position (all of them attend to `</think>`) and flipped the top-1 token at 11% of positions in clean replies.

How: repurpose the least-used neuron i of layer L's SwiGLU MLP (L = 22, an attention layer: MLP output adds straight to
the residual stream at hidden index L+1) as a `</think>` detector:
    act_i = silu(k * a.x) * (a.x)        x = the MLP input (ffn_norm of the residual)
    w1[i] = k*a,  w3[i] = a,  w2[:, i] = u / (silu(k*m) * m),  u = -beta * gap * r,  m = mean a.x at `</think>`
a is a ridge read-out (a.x ~ 1 at `</think>`, ~ 0 elsewhere). The product makes stray read-outs count roughly squared,
so a 10% false read-out gives under 1% of the push. Equivalent to the hook test `--steer 23:23:beta` at `</think>`.

Usage: python scripts/build_edit_neuron.py --name n22-b2 --beta 2 [--neuron N]
"""
import argparse, json, sys, zlib
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import load, prompt_ids
from tf_eval import build_items

ROOT = Path(__file__).resolve().parent.parent

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--layer", type=int, default=22)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--k", type=float, default=8.0, help="gate sharpness")
    ap.add_argument("--lam", type=float, default=100.0)
    ap.add_argument("--mu", type=float, default=1e-4)
    ap.add_argument("--neuron", type=int, default=None, help="neuron to repurpose (default: least used)")
    ap.add_argument("--ablate-only", action="store_true", help="save an edit that only zeroes the neuron (cost check)")
    ap.add_argument("--fit-cache", default=None)
    args = ap.parse_args()
    L = args.layer
    fit_cache = ROOT / (args.fit_cache or f"probes/neuron_fit_l{L}/stats.pt")

    tok, model, dev = load("LiquidAI/LFM3-1.7B")
    mlp = model.model.layers[L].feed_forward
    HID, I = mlp.w1.in_features, mlp.w1.out_features
    close_id = tok.convert_tokens_to_ids("</think>")

    if fit_cache.exists():
        S = torch.load(fit_cache)
    else:
        items = build_items(tok)
        cap = {}
        hk = mlp.register_forward_pre_hook(lambda m, a: cap.__setitem__("x", a[0][0]))
        S = {"G_neg": torch.zeros(HID, HID, dtype=torch.float64), "G_pos": torch.zeros(HID, HID, dtype=torch.float64),
             "b_pos": torch.zeros(HID, dtype=torch.float64), "n_neg": 0, "n_pos": 0,
             "act2": torch.zeros(I, dtype=torch.float64), "actmax": torch.zeros(I), "n_all": 0,
             "fit_pos": [], "held_pos": [], "held_neg": [], "held_kind": []}
        done = set()
        with torch.no_grad():
            for it in items:
                key = (it["id"], it["kind"], it["run"])
                if key in done:
                    continue
                done.add(key)
                rid = tok(it["reply"], add_special_tokens=False)["input_ids"]
                if it["kind"] == "on":
                    rid = rid[:rid.index(close_id) + 32] if close_id in rid else rid[:768]
                else:
                    rid = rid[:768]
                pids = prompt_ids(tok, it["prompt"], dev, thinking=it["thinking"])["input_ids"]
                ids = torch.cat([pids, torch.tensor([rid], device=dev)], 1)
                model.model(input_ids=ids)
                x = cap["x"].float()
                act = F.silu(x @ mlp.w1.weight.float().T) * (x @ mlp.w3.weight.float().T)
                S["act2"] += (act ** 2).sum(0).cpu().double(); S["n_all"] += len(x)
                S["actmax"] = torch.maximum(S["actmax"], act.abs().max(0).values.cpu())
                pos = ids[0] == close_id
                xp, xn = x[pos], x[~pos]
                if zlib.crc32(it["id"].encode()) % 2 == 0:
                    S["G_pos"] += (xp.T @ xp).cpu().double(); S["b_pos"] += xp.sum(0).cpu().double(); S["n_pos"] += len(xp)
                    S["G_neg"] += (xn.T @ xn).cpu().double(); S["n_neg"] += len(xn)
                    S["fit_pos"].append(xp.cpu())
                else:
                    S["held_pos"].append(xp.cpu()); S["held_neg"].append(xn.cpu().half()); S["held_kind"] += [it["kind"]] * len(xn)
        hk.remove()
        for k in ["fit_pos", "held_pos", "held_neg"]:
            S[k] = torch.cat(S[k])
        fit_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(S, fit_cache)

    # ---- which neuron to repurpose ------------------------------------------------------------------------------------
    w2n = mlp.w2.weight.float().norm(dim=0).cpu()
    imp = (S["act2"] / S["n_all"]).sqrt().float() * w2n
    order = imp.argsort()
    i = args.neuron if args.neuron is not None else int(order[0])
    print(f"layer {L} MLP: {I} neurons, contribution rms*|w2| median {imp.median():.4f}; least used: "
          + ", ".join(f"#{int(j)} {imp[j]:.2e} (max |act| {S['actmax'][j]:.3f})" for j in order[:5]) + f" -> using #{i}")

    # ---- trigger --------------------------------------------------------------------------------------------------------
    A = S["G_pos"] / S["n_pos"] + args.lam * S["G_neg"] / S["n_neg"] + args.mu * torch.eye(HID, dtype=torch.float64)
    a = torch.linalg.solve(A, S["b_pos"] / S["n_pos"]).float()
    m = float((S["fit_pos"].float() @ a).mean())
    a = a / m                                            # so mean a.x at </think> (fit half) is exactly 1
    gate = lambda z: F.silu(args.k * z) * z
    sp = S["held_pos"].float() @ a
    sn = S["held_neg"].float() @ a
    g_on, g_off = gate(sp), gate(sn)
    ref = float(gate(torch.tensor(1.0)))
    print(f"held-out read-out a.x: </think> mean {sp.mean():.3f} min {sp.min():.3f}; others |a.x| mean {sn.abs().mean():.4f} "
          f"p99 {sn.abs().quantile(0.99):.3f} max {sn.abs().max():.3f}")
    print(f"held-out neuron output as a share of the full push: </think> mean {g_on.mean()/ref:.2f} min {g_on.min()/ref:.2f}; "
          f"others mean {g_off.abs().mean()/ref:.5f} p99 {g_off.abs().quantile(0.99)/ref:.4f} max {g_off.abs().max()/ref:.3f}")
    for kd in ["clean", "leaky", "on"]:
        msk = torch.tensor([x == kd for x in S["held_kind"]])
        if msk.any():
            print(f"   {kd:5} positions: max share {g_off[msk].abs().max()/ref:.3f}, positions over 5%: {int((g_off[msk].abs()/ref > 0.05).sum())}/{int(msk.sum())}")

    # ---- write ----------------------------------------------------------------------------------------------------------
    Dd = torch.load(ROOT / "probes/base-diag/directions_strat.pt")
    dirs = dict(zip(Dd["layers"], Dd["dirs"]))
    Hd = torch.load(ROOT / "probes/base-diag/hidden.pt")["hidden"]
    yd = torch.tensor([json.loads(l)["top1_reason"] for l in open(ROOT / "probes/base-diag/probe.jsonl")])
    r = dirs[L + 1]
    gap = float((Hd[yd, L + 1] @ r).mean() - (Hd[~yd, L + 1] @ r).mean())
    u = -args.beta * gap * r
    new_w1, new_w3 = args.k * a, a
    # Every LFM3 layer RMS-normalizes its MLP output (post_ffn_norm) before adding it to the residual, so a raw u in w2
    # arrives scaled by weight/rms and partly renormalized. Pre-divide by the norm weight and calibrate the scale on real
    # thinking-off prompt ends (fit half) until the shift delivered at the layer output matches u along r.
    col = u / ref / model.model.layers[L].post_ffn_norm.weight.float().cpu().clamp_min(1e-2)
    new_w2, scale = col, 1.0
    if args.ablate_only:
        new_w1, new_w3, new_w2 = mlp.w1.weight[i].float().cpu(), mlp.w3.weight[i].float().cpu(), torch.zeros(HID)
    if not args.ablate_only:
        diag = [json.loads(l) for l in open(ROOT / "data/diag_prompts.jsonl")]
        calib = [d for d in diag if zlib.crc32(d["id"].encode()) % 2 == 0][:120]
        layer = model.model.layers[L]
        capo = {}
        hk = layer.register_forward_hook(lambda m, i_, o: capo.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0, -1].float().cpu()))
        def outputs():
            with torch.no_grad():
                res = []
                for d in calib:
                    model.model(**prompt_ids(tok, d["prompt"], dev)); res.append(capo["h"])
            return torch.stack(res)
        base_h = outputs()
        Wp = {n: w for n, w in mlp.named_parameters()}
        saved = {n: w.detach().clone() for n, w in Wp.items()}
        target = float(u @ r)
        for it in range(5):
            with torch.no_grad():
                Wp["w1.weight"][i] = new_w1.to(Wp["w1.weight"].dtype).to(dev)
                Wp["w3.weight"][i] = new_w3.to(Wp["w3.weight"].dtype).to(dev)
                Wp["w2.weight"][:, i] = (scale * col).to(Wp["w2.weight"].dtype).to(dev)
            dlt = outputs() - base_h
            got = float((dlt @ r).mean())
            cos = float(torch.nn.functional.cosine_similarity(dlt, u[None], dim=1).mean())
            print(f"  calibration {it}: w2 scale {scale:.2f} -> delivered along r {got:+.2f} (target {target:+.2f}), "
                  f"cos(delivered, u) {cos:.2f}, p10 along r {float((dlt @ r).quantile(0.9)):+.2f}")
            if abs(got / target - 1) < 0.03:
                break
            scale *= target / got
        with torch.no_grad():
            for n, w in Wp.items():
                w.copy_(saved[n])
        hk.remove()
        new_w2 = scale * col
    p = f"model.layers.{L}.feed_forward"
    full = {}
    for name, rows, new in [(f"{p}.w1.weight", True, new_w1), (f"{p}.w3.weight", True, new_w3), (f"{p}.w2.weight", False, new_w2)]:
        W = dict(model.named_parameters())[name].float().cpu()
        d = torch.zeros_like(W)
        if rows:
            d[i] = new - W[i]
        else:
            d[:, i] = new - W[:, i]
        full[name] = d
    print(f"gap {gap:.2f} at hidden idx {L+1}; push |u| {u.norm():.2f}; neuron #{i}: |w1| {new_w1.norm():.2f} |w3| {new_w3.norm():.2f} "
          f"|w2| {new_w2.norm():.2f} (old {mlp.w1.weight[i].float().norm():.2f}, {mlp.w3.weight[i].float().norm():.2f}, {w2n[i]:.3f})")
    out = ROOT / "edits" / f"{args.name}.pt"
    torch.save({"full_deltas": full, "neuron": i, "a": a, "u": u, "k": args.k, "layer": L, "args": vars(args)}, out)
    print(f"saved {out.relative_to(ROOT)}")

if __name__ == "__main__":
    main()

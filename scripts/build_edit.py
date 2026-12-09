"""Build the weight edit: "after `</think>`, stay out of reasoning mode", as rank-1 o_proj updates on one KV group's heads.

For heads h in the chosen layer (sharing KV head g):
    o_proj.weight[:, h*D:(h+1)*D] += u_h  w^T
  w   (in KV head g's value space): ridge fit so that  w . v(</think>) ~ 1  and  w . v(any other token) ~ 0,
      with extra weight on v(<think>) so the edit stays silent during real reasoning (thinking ON).
  u_h = -beta * gap * r / sum_h(gate*att)   r = reasoning-mode direction at the layer's output (hidden idx layer+1)
So a reply position that attends to `</think>` with the usual weight gets about -beta*gap*r added, like the hook test.

Then: fast proxy on dev (thinking off), safety proxy on diag prompts with thinking ON, value-selectivity report.
With --save, writes checkpoints/<name>/ (full model) and edits/<name>.pt (only the deltas).
"""
import argparse, json, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import load, prompt_ids, reason_ids, probe

ROOT = Path(__file__).resolve().parent.parent

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--layer", type=int, default=18)
    ap.add_argument("--heads", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--beta", type=float, default=1.5)
    ap.add_argument("--lam-other", type=float, default=1.0, help="ridge weight on other tokens' values (per sample, scaled)")
    ap.add_argument("--lam-open", type=float, default=20.0, help="extra weight on <think> values")
    ap.add_argument("--mu", type=float, default=1e-3)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    tok, model, dev = load("LiquidAI/LFM3-1.7B")
    cfg = model.config
    H, KV, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    group = H // KV
    kv = {h // group for h in args.heads}
    assert len(kv) == 1, "heads must share one KV head"
    g = kv.pop()
    attn = model.model.layers[args.layer].self_attn
    close_id, open_id = tok.convert_tokens_to_ids("</think>"), tok.convert_tokens_to_ids("<think>")

    # --- value vectors for the ridge fit -------------------------------------------------------------------
    vals = torch.load(ROOT / "probes/heads_dev/values.pt")
    Vt = vals["v_think"][args.layer][:, g]          # (N, D) values at </think>
    Vo = vals["v_other"][args.layer][:, g]          # (M, D) values at random other positions
    # <think> values: replay diag prompts thinking OFF (<think> is at p-1) and ON (<think> is last)
    cap = {}
    h_ = attn.register_forward_pre_hook(lambda m, a, kw: cap.__setitem__("x", kw["hidden_states"]), with_kwargs=True)
    diag = [json.loads(l) for l in open(ROOT / "data/diag_prompts.jsonl")][:150]
    Vk = []
    with torch.no_grad():
        for i, p in enumerate(diag):
            ids = prompt_ids(tok, p["prompt"], dev, thinking=(i % 2 == 1))["input_ids"]
            model(input_ids=ids)
            v = attn.v_proj(cap["x"]).view(1, ids.shape[1], KV, D)[0, :, g].float().cpu()
            pos = (ids[0] == open_id).nonzero().flatten().cpu()
            Vk.append(v[pos])
    h_.remove()
    Vk = torch.cat(Vk)

    A = Vt.T @ Vt + args.lam_other * (len(Vt) / len(Vo)) * (Vo.T @ Vo) * 10 \
        + args.lam_open * (len(Vt) / len(Vk)) * (Vk.T @ Vk) + args.mu * torch.eye(D) * len(Vt)
    w = torch.linalg.solve(A, Vt.T @ torch.ones(len(Vt)))
    st, so, sk = Vt @ w, Vo @ w, Vk @ w
    print(f"read-out w.v:  </think> mean {st.mean():.3f} (sd {st.std():.3f})  | other mean {so.mean():.4f} "
          f"p99 |.| {so.abs().quantile(0.99):.3f} max {so.abs().max():.3f}  | <think> mean {sk.mean():.4f} max |.| {sk.abs().max():.3f}")

    # --- write vector -----------------------------------------------------------------------------------------
    Dd = torch.load(ROOT / "probes/base-diag/directions_strat.pt")
    dirs = dict(zip(Dd["layers"], Dd["dirs"]))
    Hd = torch.load(ROOT / "probes/base-diag/hidden.pt")["hidden"]
    yd = torch.tensor([json.loads(l)["top1_reason"] for l in open(ROOT / "probes/base-diag/probe.jsonl")])
    li = args.layer + 1
    r = dirs[li]
    gap = float((Hd[yd, li] @ r).mean() - (Hd[~yd, li] @ r).mean())
    hs = json.load(open(ROOT / "probes/heads_dev/summary.json"))[str(args.layer)]
    ga = sum(hs[str(h)]["ga"] for h in args.heads)
    u = -args.beta * gap * r / ga
    print(f"layer {args.layer} heads {args.heads} (kv {g}): sum gate*att {ga:.3f}, gap {gap:.2f}, |u| {u.norm():.1f}")

    devp = [json.loads(l) for l in open(ROOT / "data/prompts.jsonl")]
    devp = [p for p in devp if p["split"] == "dev"]
    trace = {"phase": None, "before": {"attn": [], "gate": []}, "after": {"attn": [], "gate": []}}
    def t_attn(m, a, o):
        if trace["phase"]:
            trace[trace["phase"]]["attn"].append(o[0][0, -1].float().cpu())
    def t_pre(m, a, kw):
        if trace["phase"]:
            trace[trace["phase"]]["gate"].append(torch.sigmoid(m.gate_proj(kw["hidden_states"][0, -1]).float()).cpu())
    hk1 = attn.register_forward_hook(t_attn); hk2 = attn.register_forward_pre_hook(t_pre, with_kwargs=True)
    trace["phase"] = "before"
    _, H_before = probe(tok, model, dev, devp, save_hidden=True)
    trace["phase"] = None

    # --- apply ----------------------------------------------------------------------------------------------
    W = attn.o_proj.weight
    deltas = {}
    with torch.no_grad():
        for h in args.heads:
            d = torch.outer(u, w).to(W.dtype).to(W.device)
            before = W[:, h * D:(h + 1) * D].clone()
            W[:, h * D:(h + 1) * D] += d
            eff = (W[:, h * D:(h + 1) * D].float() - before.float())
            deltas[h] = eff.cpu()
            rel = (eff - d.float()).norm() / d.float().norm()
            print(f"  head {h}: |delta| {eff.norm():.3f} vs |W block| {before.float().norm():.2f}; bf16 rounding error {rel:.1%}")

    # --- fast checks ----------------------------------------------------------------------------------------
    think_id, we_id = reason_ids(tok)
    trace["phase"] = "after"
    rows, H_after = probe(tok, model, dev, devp, save_hidden=True)
    trace["phase"] = None; hk1.remove(); hk2.remove()
    d_attn = (torch.stack(trace["after"]["attn"]) - torch.stack(trace["before"]["attn"])) @ r
    gates = torch.stack(trace["before"]["gate"])[:, args.heads]
    print(f"at </think>: attention-output push {float(d_attn.mean()) / gap:+.2f} gap (intended {-args.beta * float(st.mean()):+.2f}); "
          f"gates of edited heads at </think>: {[round(float(x), 2) for x in gates.mean(0)]}")
    msg = []
    for L in range(args.layer + 1, H_after.shape[1]):
        if L in dirs:
            rL = dirs[L]; gapL = float((Hd[yd, L] @ rL).mean() - (Hd[~yd, L] @ rL).mean())
            msg.append(f"idx{L}:{float(((H_after[:, L] - H_before[:, L]) @ rL).mean()) / gapL:+.2f}")
    print("push actually delivered at </think> (mean change in projection / gap): " + " ".join(msg))
    base_rows = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "probes/base-dev/probe.jsonl")}
    print(f"dev thinking OFF: top1 reasoning {sum(r['top1_reason'] for r in rows)}/100 (base 20), "
          f"mean p_reason {sum(r['p_reason'] for r in rows)/100:.3f} (base 0.175)")
    on_rows, _ = probe(tok, model, dev, diag[:100], thinking=True)
    base_on = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "probes/base-diag-on/probe.jsonl")}
    d_on = sum(abs(r["p_reason"] - base_on[r["id"]]["p_reason"]) for r in on_rows) / len(on_rows)
    print(f"diag thinking ON: top1 reasoning {sum(r['top1_reason'] for r in on_rows)}/100 "
          f"(base {sum(base_on[r['id']]['top1_reason'] for r in on_rows)}), mean |change in p_reason| {d_on:.4f}")

    if args.save:
        (ROOT / "edits").mkdir(exist_ok=True)
        torch.save({"layer": args.layer, "heads": args.heads, "param": f"model.layers.{args.layer}.self_attn.o_proj.weight",
                    "head_dim": D, "deltas": deltas, "w": w, "u": u, "args": vars(args)}, ROOT / "edits" / f"{args.name}.pt")
        out = ROOT / "checkpoints" / args.name
        model.save_pretrained(out)
        tok.save_pretrained(out)
        print(f"saved edits/{args.name}.pt and {out}")

if __name__ == "__main__":
    main()

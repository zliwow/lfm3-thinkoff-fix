"""Edit v3: at the first reply position of a thinking-OFF prompt, lower the logits of `We` and `<think>` by B nats,
but only when the model is about to open with reasoning.

Why (bench, tags blocked): replies that open with "We" run to the token limit 94% of the time on code (368/391) and 20%
on math (140/695); replies that open any other way almost never do (code 18%, math <1%). IFEval replies do not open with
"We" at all. v2 pushed a mean-difference "reasoning" direction into layer 22 (spills 6 tokens through layer 23's conv,
moves every logit) with one fixed size: too weak for code prompts with tests, and a cost on IFEval.

How: one neuron i of the LAST layer's MLP (layer 23; its output only reaches the logits of its own position):
    act_i = silu(k * (q.x - theta * a.x)) * (a.x)
    a.x ~ 1 at `</think>` directly after `<think>` (the empty think block), ~ 0 elsewhere (`</think>` after real reasoning
        is a fitted negative, so thinking-on is left alone)
    q.x ~ 1 when `We`/`<think>` is about to open the reply as reasoning, ~ 0 for other prompts AND for prompts whose
        correct reply starts with "We" (translations, "repeat this sentence": data/dev2_prompts.jsonl, legit_we), ~ 0 at
        other positions. a.x doubles as the bias the MLP does not have: the neuron stays off until q.x > theta.
    w2[:, i] = the MLP-output direction that lowers logit(We) and logit(<think>) and leaves the tokens that actually open
        replies where they were (constrained least squares through post_ffn_norm and embedding_norm weights), scaled on
        real prompt ends until at-risk prompts get -B.
Neuron i is the one whose removal changes the output distribution least (linearized KL through both norms).

Usage: python scripts/build_edit_v3.py --name v3-b8 --B 8            (first run collects stats: ~10 min)
       python scripts/build_edit_v3.py --survey                      (only print first-token margins by category)
       python scripts/build_edit_v3.py --name v3-ablate --ablate-only   (placebo: neuron i zeroed, nothing written)
"""
import argparse, json, random, sys, zlib
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import load, prompt_ids
from tf_eval import build_items

ROOT = Path(__file__).resolve().parent.parent
L = 23
TOPK = 256

def half(pid):
    return zlib.crc32(pid.encode()) % 2          # 0 = fit, 1 = held out

def dev_prompts():
    rows = [r for r in map(json.loads, open(ROOT / "data/prompts.jsonl")) if r["split"] == "dev"]
    rows += [json.loads(l) for l in open(ROOT / "data/diag_prompts.jsonl")]
    rows += [json.loads(l) for l in open(ROOT / "data/dev2_prompts.jsonl")]
    return rows

class Taps:
    """MLP input x, MLP output m (before post_ffn_norm) and the final residual h (before embedding_norm), last forward."""
    def __init__(self, model):
        self.c = {}
        lay = model.model.layers[L]
        self.hooks = [lay.feed_forward.register_forward_pre_hook(lambda m, a: self.c.__setitem__("x", a[0][0].float())),
                      lay.feed_forward.register_forward_hook(lambda m, a, o: self.c.__setitem__("m", o[0].float())),
                      model.model.embedding_norm.register_forward_pre_hook(lambda m, a: self.c.__setitem__("h", a[0][0].float()))]
    def remove(self):
        for h in self.hooks:
            h.remove()

def collect(tok, model, dev, T_ids):
    open_id, close_id = tok.convert_tokens_to_ids("<think>"), tok.convert_tokens_to_ids("</think>")
    mlp, lay = model.model.layers[L].feed_forward, model.model.layers[L]
    HID, I = mlp.w1.in_features, mlp.w1.out_features
    W1, W3, W2 = mlp.w1.weight.float(), mlp.w3.weight.float(), mlp.w2.weight.float()
    g, w = lay.post_ffn_norm.weight.float(), model.model.embedding_norm.weight.float()
    eps = lay.post_ffn_norm.variance_epsilon
    E = model.lm_head.weight
    taps = Taps(model)
    Z = lambda *s: torch.zeros(*s, dtype=torch.float64)
    S = {"G_neg": Z(HID, HID), "n_neg": 0, "G_on": Z(HID, HID), "n_on": 0, "imp": Z(I), "act2": Z(I), "n_imp": 0,
         "psum": Z(E.shape[0]), "n_p": 0, "first": [], "held_neg": [], "held_kind": [], "on_close": [], "mid_close": []}
    rng = random.Random(0)

    def importance(pos):
        x, m, h = taps.c["x"][pos], taps.c["m"][pos], taps.c["h"][pos]
        act = F.silu(x @ W1.T) * (x @ W3.T)
        D = W2 * act[None, :]
        s = torch.rsqrt((m * m).mean() + eps)
        D = g[:, None] * (D * s - m[:, None] * (m @ D)[None, :] * s ** 3 / HID)
        s = torch.rsqrt((h * h).mean() + eps)
        D = w[:, None] * (D * s - h[:, None] * (h @ D)[None, :] * s ** 3 / HID)
        z = (E @ (w * h * s).to(E.dtype)).float()
        top = z.topk(TOPK)
        p = top.values.softmax(0)
        dz = E[top.indices].float() @ D
        kl = 0.5 * ((p[:, None] * dz ** 2).sum(0) - (p[:, None] * dz).sum(0) ** 2)
        S["imp"] += kl.cpu().double(); S["act2"] += (act ** 2).cpu().double(); S["n_imp"] += 1

    def negatives(ids, fit, kind, skip):
        x = taps.c["x"]
        keep = torch.ones(len(x), dtype=torch.bool, device=x.device)
        keep[skip] = False
        xn = x[keep]
        if fit:
            S["G_neg"] += (xn.T @ xn).cpu().double(); S["n_neg"] += len(xn)
        else:
            sub = xn[::3].cpu().half()
            S["held_neg"].append(sub); S["held_kind"] += [kind] * len(sub)

    with torch.no_grad():
        prompts = dev_prompts()
        for n, p in enumerate(prompts):
            fit = half(p["id"]) == 0
            ids = prompt_ids(tok, p["prompt"], dev)["input_ids"]
            logits = model.lm_head(model.model(input_ids=ids).last_hidden_state[0, -1]).float()
            last = ids.shape[1] - 1
            assert ids[0, last] == close_id and ids[0, last - 1] == open_id
            lp = logits.log_softmax(0)
            top = lp.topk(20)
            S["first"].append({"id": p["id"], "category": p["category"], "fit": fit, "x": taps.c["x"][last].cpu(),
                               "lp_T": lp[T_ids].cpu(), "top_ids": top.indices.cpu(), "top_lp": top.values.cpu()})
            if fit:
                pr = lp.exp().cpu().double(); pr[T_ids] = 0
                S["psum"] += pr / pr.sum(); S["n_p"] += 1
            negatives(ids, fit, "prompt", [last])
            importance(last)
            if n % 3 == 0:        # thinking-on prompt end (`<think>`) is a negative too
                ids = prompt_ids(tok, p["prompt"], dev, thinking=True)["input_ids"]
                model.model(input_ids=ids)
                negatives(ids, fit, "prompt_on", [])
            if n % 200 == 0:
                print(f"  prompts {n}/{len(prompts)}", flush=True)
        items, done = build_items(tok), set()
        for n, it in enumerate(items):
            key = (it["id"], it["kind"], it["run"])
            if key in done:
                continue
            done.add(key)
            fit = half(it["id"]) == 0
            pids = prompt_ids(tok, it["prompt"], dev, thinking=it["thinking"])["input_ids"]
            rid = tok(it["reply"], add_special_tokens=False)["input_ids"][:768]
            ids = torch.cat([pids, torch.tensor([rid], device=dev)], 1)
            model.model(input_ids=ids)
            P = pids.shape[1]
            row = ids[0]
            closes = (row == close_id).nonzero().flatten().tolist()
            pos_idx = [c for c in closes if row[c - 1] == open_id]
            for c in closes:
                if c not in pos_idx:
                    S["on_close" if it["kind"] == "on" else "mid_close"].append((taps.c["x"][c].cpu(), fit))
                    if it["kind"] == "on" and fit:
                        xc = taps.c["x"][c][None]
                        S["G_on"] += (xc.T @ xc).cpu().double(); S["n_on"] += 1
            negatives(ids, fit, it["kind"], pos_idx)
            for pos in rng.sample(range(P, len(row)), min(8, len(row) - P)):
                importance(pos)
            if n % 100 == 0:
                print(f"  replies {n}/{len(items)}", flush=True)
    taps.remove()
    S["held_neg"] = torch.cat(S["held_neg"])
    return S

def first_entry(tok, model, dev, taps, p, T_ids):
    ids = prompt_ids(tok, p["prompt"], dev)["input_ids"]
    lp = model.lm_head(model.model(input_ids=ids).last_hidden_state[0, -1]).float().log_softmax(0)
    top = lp.topk(20)
    return {"id": p["id"], "category": p["category"], "fit": half(p["id"]) == 0, "x": taps.c["x"][-1].cpu(),
            "lp_T": lp[T_ids].cpu(), "top_ids": top.indices.cpu(), "top_lp": top.values.cpu()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=None)
    ap.add_argument("--B", type=float, default=8.0, help="nats taken off logit(We) and logit(<think>) for at-risk prompts")
    ap.add_argument("--k", type=float, default=16.0, help="gate sharpness of the We neuron")
    ap.add_argument("--B-think", type=float, default=6.0, help="nats taken off logit(<think>) at every empty think block (second neuron); met by 90% of prompts")
    ap.add_argument("--theta", type=float, default=0.4, help="the neuron stays off until the reasoning read-out q.x passes this")
    ap.add_argument("--lam", type=float, default=100.0, help="detector a: weight of other positions")
    ap.add_argument("--lam-q", type=float, default=10.0, help="read-out q: weight of other positions (target 0)")
    ap.add_argument("--mu", type=float, default=1e-4)
    ap.add_argument("--ridge", type=float, default=1e-2, help="write direction: norm penalty relative to cross-talk")
    ap.add_argument("--neuron", type=int, default=None)
    ap.add_argument("--spare", nargs="*", default=[], help="categories whose replies may keep opening with We (read-out target 0), "
                    "e.g. math: there the We opening is worked reasoning that usually finishes, and removing it cost accuracy (v3-b8, dev2)")
    ap.add_argument("--no-q", action="store_true", help="fixed push at every empty think block (no reasoning read-out)")
    ap.add_argument("--ablate-only", action="store_true")
    ap.add_argument("--survey", action="store_true")
    ap.add_argument("--cache", default="probes/v3/stats.pt")
    args = ap.parse_args()

    tok, model, dev = load("LiquidAI/LFM3-1.7B")
    we = tok("We", add_special_tokens=False)["input_ids"]
    assert len(we) == 1, we
    T_ids = [we[0], tok.convert_tokens_to_ids("<think>")]
    cache = ROOT / args.cache
    if cache.exists():
        S = torch.load(cache)
    else:
        S = collect(tok, model, dev, T_ids)
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(S, cache)
    have = {f["id"] for f in S["first"]}
    missing = [p for p in dev_prompts() if p["id"] not in have]
    if missing:                                   # prompts added to the dev files after the stats were collected
        taps = Taps(model)
        with torch.no_grad():
            S["first"] += [first_entry(tok, model, dev, taps, p, T_ids) for p in missing]
        taps.remove()
        torch.save(S, cache)
        print(f"added {len(missing)} new prompts to the stats")
    first = S["first"]
    mlp, lay = model.model.layers[L].feed_forward, model.model.layers[L]
    HID, I = mlp.w1.in_features, mlp.w1.out_features

    # ---- survey: how strongly does each kind of prompt want to open with We / <think>? -------------------------------
    def margin(f):   # the stronger of We and <think> against the best other token
        other = max(float(v) for i, v in zip(f["top_ids"].tolist(), f["top_lp"].tolist()) if i not in T_ids)
        return float(f["lp_T"].max()) - other
    print("first reply token, thinking off (margin = best of logit(We), logit(<think>) minus the best other token):")
    for cat in sorted({f["category"] for f in first}):
        fs = [f for f in first if f["category"] == cat]
        M = torch.tensor([margin(f) for f in fs])
        pT = torch.stack([f["lp_T"] for f in fs]).exp()
        q_ = lambda v, x: float(v.quantile(x)) if len(v) else float("nan")
        pos = M[M > 0]
        print(f"  {cat:11} n={len(fs):4} leads {int((M > 0).sum()):4} | mean P(We) {pT[:, 0].mean():.3f} P(<think>) {pT[:, 1].mean():.3f} | "
              f"margin p10 {q_(M, .1):+.1f} p50 {q_(M, .5):+.1f} p90 {q_(M, .9):+.1f} max {M.max():+.1f} | when leading: p50 {q_(pos, .5):.1f} p90 {q_(pos, .9):.1f} p99 {q_(pos, .99):.1f}")
    if args.survey:
        return

    # ---- neuron: least change in the output distribution when removed -----------------------------------------------
    imp = (S["imp"] / S["n_imp"]).float()
    w2n = mlp.w2.weight.float().norm(dim=0).cpu()
    rms = (S["act2"] / S["n_imp"]).sqrt().float() * w2n
    order = imp.argsort()
    i = args.neuron if args.neuron is not None else int(order[0])
    i2 = next(int(j) for j in order if int(j) != i)          # second neuron: the <think> guard
    rank_rms = {int(j): r for r, j in enumerate(rms.argsort().tolist())}
    print(f"layer {L} MLP, removal KL (linearized, {S['n_imp']} positions): median {imp.median():.2e}, lowest: "
          + ", ".join(f"#{int(j)} {imp[j]:.1e} (rms rank {rank_rms[int(j)]})" for j in order[:5]) + f" -> using #{i} (We) and #{i2} (<think>)")
    p = f"model.layers.{L}.feed_forward"
    params = dict(model.named_parameters())
    def save(neurons, extra):      # neurons: [(index, new_w1, new_w3, new_w2)]
        full = {}
        for name, rows, k_ in [(f"{p}.w1.weight", True, 1), (f"{p}.w3.weight", True, 2), (f"{p}.w2.weight", False, 3)]:
            W = params[name].float().cpu()
            dlt = torch.zeros_like(W)
            for nr in neurons:
                if rows:
                    dlt[nr[0]] = nr[k_] - W[nr[0]]
                else:
                    dlt[:, nr[0]] = nr[k_] - W[:, nr[0]]
            full[name] = dlt
        out = ROOT / "edits" / f"{args.name}.pt"
        torch.save({"full_deltas": full, "neuron": i, "layer": L, "T_ids": T_ids, "args": vars(args), **extra}, out)
        print(f"saved {out.relative_to(ROOT)}")
    if args.ablate_only:
        save([(j, mlp.w1.weight[j].float().cpu(), mlp.w3.weight[j].float().cpu(), torch.zeros(HID)) for j in (i, i2)], {})
        return

    # ---- detector a: the empty think block --------------------------------------------------------------------------------
    eye = torch.eye(HID, dtype=torch.float64)
    Xp = torch.stack([f["x"] for f in first if f["fit"]]).double()
    Xh = torch.stack([f["x"] for f in first if not f["fit"]]).float()
    Gn = S["G_neg"] / S["n_neg"]
    A = Xp.T @ Xp / len(Xp) + args.lam * Gn + args.mu * eye
    if S["n_on"]:
        A += args.lam * S["G_on"] / S["n_on"]
    a = torch.linalg.solve(A, Xp.mean(0)).float()
    a = a / float((Xp.float() @ a).mean())
    sp, sn = Xh @ a, S["held_neg"].float() @ a
    print(f"detector a, held out: empty think block a.x mean {sp.mean():.3f} p1 {sp.quantile(0.01):.3f} min {sp.min():.3f}; "
          f"other positions |a.x| p99 {sn.abs().quantile(0.99):.3f} max {sn.abs().max():.3f}")

    # ---- read-out q: is the reply about to open as reasoning? -----------------------------------------------------------
    def label(f):      # 1 = at risk, 0 = safe or a legitimate "We", None = in between (left out of the fit)
        if f["category"] == "legit_we" or f["category"] in args.spare:
            return 0.0
        m = margin(f)
        return 1.0 if m > -1 else (0.0 if m < -4 else None)
    if args.no_q:
        q, theta = torch.zeros(HID), 0.0
        w1_new = args.k * a
    else:
        fitf = [(f, label(f)) for f in first if f["fit"] and label(f) is not None]
        groups = {"risk": [f for f, y in fitf if y == 1],
                  "safe": [f for f, y in fitf if y == 0 and f["category"] != "legit_we" and f["category"] not in args.spare],
                  "legit": [f for f, y in fitf if f["category"] == "legit_we"]}
        for c in args.spare:
            groups[f"spare {c}"] = [f for f, y in fitf if f["category"] == c]
        Aq, bq = args.lam_q * Gn + args.mu * eye, torch.zeros(HID, dtype=torch.float64)
        for nm, fs in groups.items():                   # each group counts the same, whatever its size
            X = torch.stack([f["x"] for f in fs]).double()
            Aq += X.T @ X / len(X)
            if nm == "risk":
                bq += X.mean(0)
        q = torch.linalg.solve(Aq, bq).float()
        q = q / float((torch.stack([f["x"] for f in groups["risk"]]).float() @ q).mean())
        theta = args.theta
        w1_new = args.k * (q - theta * a)
        print(f"read-out q (fit: {', '.join(f'{k} {len(v)}' for k, v in groups.items())}), held out q.x:")
        for cat in sorted({f["category"] for f in first}):
            for nm, sel in [("at risk", lambda f: label(f) == 1), ("not at risk", lambda f: label(f) != 1)]:
                fs = [f for f in first if not f["fit"] and f["category"] == cat and sel(f)]
                if fs:
                    v = torch.stack([f["x"] for f in fs]).float() @ q
                    print(f"   {cat:11} {nm:11} n={len(fs):4} mean {v.mean():+.2f} p10 {v.quantile(.1):+.2f} p90 {v.quantile(.9):+.2f} | over theta: {int((v > theta).sum())}")
        qn = S["held_neg"].float() @ q
        print(f"   other positions: |q.x| p99 {qn.abs().quantile(.99):.3f} max {qn.abs().max():.3f}")
    gate = lambda xq, xa: F.silu(args.k * (xq - theta * xa)) * xa if not args.no_q else F.silu(args.k * xa) * xa
    ref = float(gate(torch.tensor(1.0), torch.tensor(1.0)))
    stray = gate(S["held_neg"].float() @ q, sn).abs() / ref
    print(f"neuron output away from the empty think block, as a share of a full push: mean {stray.mean():.5f} p99 {stray.quantile(.99):.4f} "
          f"max {stray.max():.3f}; over 5%: {int((stray > 0.05).sum())}/{len(stray)}")
    for nm in ["on_close", "mid_close"]:
        xs = [x for x, fit in S[nm] if not fit]
        if xs:
            X = torch.stack(xs).float()
            sh = gate(X @ q, X @ a).abs() / ref
            print(f"   {nm} (`</think>` after real reasoning, held out, n={len(xs)}): a.x mean {(X @ a).mean():+.3f}, share mean {sh.mean():.3f} max {sh.max():.3f}")

    # ---- write direction, solved in MLP-output space (what post_ffn_norm rations is the norm of that vector) -------------
    E = model.lm_head.weight.float().cpu().double()
    wn = (model.model.embedding_norm.weight.float() * lay.post_ffn_norm.weight.float()).cpu().double()
    pbar = S["psum"] / S["n_p"]
    keep = pbar.topk(3000).indices
    wk = pbar[keep] / pbar[keep].sum() + 1.0 / len(keep)
    wk = wk / wk.sum()
    ebar = (wk[:, None] * E[keep]).sum(0)
    Fk, Ft = (E[keep] - ebar) * wn, (E[T_ids] - ebar) * wn          # logit shift of token t per unit of c: F_t . c
    Ak = (wk[:, None] * Fk).T @ Fk
    Ak += args.ridge * Ak.diag().mean() * eye
    def solve_dir(C, rhs):         # least cross-talk + norm subject to C c = rhs
        AiC = torch.linalg.solve(Ak, C.T)
        c_ = AiC @ torch.linalg.solve(C @ AiC, rhs)
        cmin = C.T @ torch.linalg.solve(C @ C.T, rhs)
        cross = Fk @ c_
        return (c_ / c_.norm()).float(), float((wk * cross ** 2).sum().sqrt()), float(cross[:50].abs().max()), float(c_.norm() / cmin.norm())
    dd = lambda *v: torch.tensor(v, dtype=torch.float64)
    col, x_rms, x_max, x_len = solve_dir(Ft, dd(-1.0, -1.0))                       # We neuron: both targets down
    print(f"We direction: per nat taken off, the 3000 commonest openers move rms {x_rms:.3f} nats (max over the 50 commonest {x_max:.2f}); "
          f"length {x_len:.2f}x the shortest possible")
    col2, x_rms, x_max, x_len = solve_dir(Ft, dd(0.0, -1.0))                       # <think> guard: We must not move
    print(f"<think> direction: openers move rms {x_rms:.3f} nats per nat (max {x_max:.2f}); length {x_len:.2f}x the shortest possible")
    k2 = 8.0
    ref2 = float(F.silu(torch.tensor(k2)))

    # ---- calibrate the sizes on real prompt ends (fit half) -----------------------------------------------------------
    byid = {pr["id"]: pr for pr in dev_prompts()}
    rng = random.Random(1)
    risk_fit = [f for f in first if f["fit"] and label(f) == 1]
    calib = rng.sample(risk_fit, min(150, len(risk_fit)))
    calib2 = rng.sample([f for f in first if f["fit"]], 150)
    heldf = [f for f in first if not f["fit"]]
    Wp = dict(mlp.named_parameters())
    saved = {n: w.detach().clone() for n, w in Wp.items()}
    notT = torch.ones(E.shape[0], dtype=torch.bool); notT[T_ids] = False

    def first_logits(fs):
        out = []
        with torch.no_grad():
            for f in fs:
                ids = prompt_ids(tok, byid[f["id"]]["prompt"], dev)["input_ids"]
                out.append(model.lm_head(model.model(input_ids=ids).last_hidden_state[0, -1]).float().cpu())
        return torch.stack(out)
    def odds(z):      # log-odds of each target against everything that is not a target
        return z[:, T_ids] - z[:, notT].logsumexp(1, keepdim=True)
    def put(j, w1_, w3_, w2_):
        with torch.no_grad():
            Wp["w1.weight"][j] = w1_.to(Wp["w1.weight"].dtype).to(dev)
            Wp["w3.weight"][j] = w3_.to(Wp["w3.weight"].dtype).to(dev)
            Wp["w2.weight"][:, j] = w2_.to(Wp["w2.weight"].dtype).to(dev)
    def install(s1, s2):
        if s1 is not None:
            put(i, w1_new, a, s1 * col / ref)
        if s2 is not None:
            put(i2, k2 * a, a, s2 * col2 / ref2)
    def restore():
        with torch.no_grad():
            for n, w in Wp.items():
                w.copy_(saved[n])
    def collateral(z0, z1):   # change among the non-target tokens only: KL of renormalized distributions, top-1 flips
        p0, p1 = z0[:, notT].log_softmax(1), z1[:, notT].log_softmax(1)
        return float((p0.exp() * (p0 - p1)).sum(1).mean()), float((p0.argmax(1) != p1.argmax(1)).float().mean())
    def calibrate(what, fs, column, target, inst, stat=lambda v: float(v.mean())):
        z0 = first_logits(fs)
        o0 = odds(z0)
        scale, hist = 1.0, []
        for it in range(10):
            inst(scale)
            z1 = first_logits(fs)
            restore()
            sh = odds(z1) - o0
            got = stat(sh[:, column])
            hist.append((scale, got))
            kl, flip = collateral(z0, z1)
            print(f"  {what} calibration {it}: w2 scale {scale:.3f} -> log-odds We {float(sh[:, 0].mean()):+.2f} <think> {float(sh[:, 1].mean()):+.2f} "
                  f"(target {target:+.2f}, weakest {float(sh[:, column].max()):+.2f}); other tokens: KL {kl:.4f}, top-1 flips {flip:.1%}")
            if abs(got / target - 1) < 0.03:
                break
            if len(hist) >= 2 and hist[-1][1] != hist[-2][1]:          # secant step
                (s0, g0), (s1, g1) = hist[-2], hist[-1]
                scale = max(0.2 * s1, min(5 * s1, s1 + (target - g1) * (s1 - s0) / (g1 - g0)))
            else:
                scale *= max(0.2, min(5.0, target / got)) if got < 0 else 2.0
        return scale
    scale = calibrate("We neuron, at-risk prompts", calib, 0, -args.B, lambda s_: install(s_, None))
    scale2 = calibrate("<think> guard, all prompts (90th pct)", calib2, 1, -args.B_think, lambda s_: install(None, s_), stat=lambda v: float(v.quantile(0.9)))

    # ---- held-out check, by category ------------------------------------------------------------------------------------
    z0h = first_logits(heldf)
    install(scale, scale2)
    z1h = first_logits(heldf)
    restore()
    o0h, o1h = odds(z0h), odds(z1h)
    d = o1h - o0h
    cats = [f["category"] for f in heldf]
    top0, top1 = z0h.argmax(1), z1h.argmax(1)
    print("held-out prompts, first reply token, both neurons (after = log-odds against every non-target token, with the edit):")
    for cat in sorted(set(cats)):
        m = torch.tensor([cc == cat for cc in cats])
        kl, flip = collateral(z0h[m], z1h[m])
        print(f"  {cat:11} n={int(m.sum()):4} top-1 We {int((top0[m] == T_ids[0]).sum()):3} -> {int((top1[m] == T_ids[0]).sum()):3}, <think> {int((top0[m] == T_ids[1]).sum()):3} -> "
              f"{int((top1[m] == T_ids[1]).sum()):3} | shift We {d[m, 0].mean():+.2f} <think> {d[m, 1].mean():+.2f} | after: We p90 {o1h[m, 0].quantile(.9):+.1f} max {o1h[m, 0].max():+.1f}, "
              f"<think> max {o1h[m, 1].max():+.1f} | other tokens: KL {kl:.4f}, flips {flip:.1%}")
    for cat in ["code", "math"]:        # what at-risk replies will open with instead
        m = torch.tensor([cc == cat for cc in cats]) & ((top0 == T_ids[0]) | (top0 == T_ids[1]))
        z0n, z1n = z0h[m].clone(), z1h[m].clone()
        z0n[:, T_ids] = -1e9
        cnt = lambda t: ", ".join(f"{tok.decode([j])!r} {n}" for j, n in zip(*[x.tolist() for x in t.unique(return_counts=True)]) if n >= max(3, 0.02 * len(t)))
        print(f"  {cat}: {int(m.sum())} prompts led by We/<think>. Runner-up before: {cnt(z0n.argmax(1))} | top-1 with the edit: {cnt(z1n.argmax(1))}")
    print(f"neurons #{i} (We): |w1| {w1_new.norm():.2f} |w3| {a.norm():.2f} |w2| {scale / ref:.3f}; #{i2} (<think>): |w1| {(k2 * a).norm():.2f} |w2| {scale2 / ref2:.3f} "
          f"(old #{i}: {saved['w1.weight'][i].float().norm():.2f}, {saved['w3.weight'][i].float().norm():.2f}, {w2n[i]:.3f})")
    if args.name:
        save([(i, w1_new, a, scale * col / ref), (i2, k2 * a, a, scale2 * col2 / ref2)],
             {"a": a, "q": q, "theta": theta, "col": col, "col2": col2, "scale": scale, "scale2": scale2, "k": args.k, "k2": k2, "B": args.B,
              "neuron2": i2})

if __name__ == "__main__":
    main()

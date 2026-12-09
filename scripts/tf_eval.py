"""Teacher-forced evaluation of weight edits (no sampling noise, minutes instead of hours).

Replays the base model's own replies (thinking OFF unless noted) and compares next-token distributions of base vs edit:
  clean   replies with no tag, no hit limit, no reasoning idioms: damage = KL(base || edit) per token, top-1 flip rate,
          change in log-likelihood of the base's own good reply (should be ~0)
  on      thinking-ON traces (GSM8K): same damage numbers over the reasoning; must stay ~0
  leaky   replies that leaked a tag or ran away: change in log-likelihood of the leaky reply (negative = edit pushes away
          from it), and at each `<think>`/`</think>` the base emitted mid-reply, the change in log p(tag)
  first   P(<think>) + P("We") at the last prompt position, for prompts whose base reply was leaky vs clean

Base results are cached in probes/tf_base/ (top-64 log-probs per position; KL uses a tail bucket for the rest).
Edit files: v1 format {param, head_dim, deltas: {head: (hidden, head_dim)}} or {full_deltas: {param: tensor}}.

Usage: python scripts/tf_eval.py edits/l22h7-b0.35.pt edits/v2-a.pt [--rebuild]
"""
import argparse, json, random, sys, zlib
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import load, prompt_ids, reason_ids
from compare_runs import META

ROOT = Path(__file__).resolve().parent.parent
K = 64
# (run, prompts file, thinking, split filter) -- dev/diag only; the test split is never used for building edits
SOURCES = [("base", "data/prompts.jsonl", False, "dev"),
           ("ifeval-base-diag100", "data/diag_prompts.jsonl", False, None),
           ("ifeval-base-diag100-s1000", "data/diag_prompts.jsonl", False, None),
           ("ifeval-base-diag100-s2000", "data/diag_prompts.jsonl", False, None),
           ("diag-base-math", "data/diag_prompts.jsonl", False, None),
           ("diag-base-code", "data/diag_prompts.jsonl", False, None),
           ("diag-base-factual", "data/diag_prompts.jsonl", False, None),
           ("think-base-math30", "data/diag_prompts.jsonl", True, None)]
MAX = {"clean": 256, "leaky": 768, "on": 512}
N_CLEAN = 160

def build_items(tok):
    open_id, close_id = tok.convert_tokens_to_ids("<think>"), tok.convert_tokens_to_ids("</think>")
    items, seen = [], set()
    for run, pfile, thinking, split in SOURCES:
        path = ROOT / "runs" / run / "results.jsonl"
        if not path.exists():
            print(f"  (skipping {run}: not generated yet)")
            continue
        prompts = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / pfile)}
        for l in open(path):
            r = json.loads(l)
            if split and r["split"] != split:
                continue
            p = prompts[r["id"]]
            if thinking:
                kind = "on"
            else:
                runaway = r["hit_limit"] and p["category"] != "instruction"
                tag = "<think>" in r["reply"] or "</think>" in r["reply"]
                if tag or runaway:
                    kind = "leaky"
                elif not r["hit_limit"] and not META.search(r["reply"]):
                    kind = "clean"
                else:
                    continue
            key = (r["id"], kind)
            if kind != "leaky" and key in seen:      # clean/on: one reply per prompt; leaky: keep every seed's leak
                continue
            seen.add(key)
            items.append({"id": r["id"], "run": run, "kind": kind, "prompt": p["prompt"], "thinking": thinking,
                          "reply": r["reply"]})
    rng = random.Random(0)
    clean = [it for it in items if it["kind"] == "clean"]
    rng.shuffle(clean)
    items = [it for it in items if it["kind"] != "clean"] + clean[:N_CLEAN]
    for it in items:
        rid = tok(it["reply"], add_special_tokens=False)["input_ids"]
        if it["kind"] == "leaky":
            tags = [i for i, t in enumerate(rid) if t in (open_id, close_id)]
            cut = min(MAX["leaky"], (tags[0] + 1) if tags else MAX["leaky"])
            it["tag_pos"] = [i for i in tags if i < cut]
        else:
            cut = MAX[it["kind"]]
        it["reply_ids"] = rid[:cut]
    return items

@torch.no_grad()
def reply_logp(model, tok, dev, it):
    """log-probs (float32, cpu) for predicting each reply token: rows = positions p-1 .. T-2."""
    pids = prompt_ids(tok, it["prompt"], dev, thinking=it["thinking"])["input_ids"]
    ids = torch.cat([pids, torch.tensor([it["reply_ids"]], device=dev)], 1)
    p = pids.shape[1]
    h = model.model(input_ids=ids).last_hidden_state[0, p - 1: ids.shape[1] - 1]
    return model.lm_head(h).float().log_softmax(-1).cpu(), ids[0, p:].cpu()

def apply_edit(model, path, sign=1.0):
    E = torch.load(path)
    params = dict(model.named_parameters())
    saved = {}
    if "full_deltas" in E:
        todo = E["full_deltas"].items()
    else:
        D = E["head_dim"]
        full = torch.zeros_like(params[E["param"]], dtype=torch.float32, device="cpu")
        for h, d in E["deltas"].items():
            full[:, h * D:(h + 1) * D] = d
        todo = [(E["param"], full)]
    with torch.no_grad():
        for name, d in todo:
            W = params[name]
            saved[name] = W.detach().clone()
            W.copy_((W.float() + sign * d.to(W.device)).to(W.dtype))
    def undo():
        with torch.no_grad():
            for name, w in saved.items():
                params[name].copy_(w)
    return undo

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("edits", nargs="*")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--half", type=int, choices=[0, 1], default=None,
                    help="only prompts whose crc32(id) %% 2 equals this (v2 fits its trigger on half 0)")
    args = ap.parse_args()
    tok, model, dev = load("LiquidAI/LFM3-1.7B")
    think_id, we_id = reason_ids(tok)
    cache = ROOT / "probes/tf_base/cache.pt"
    if cache.exists() and not args.rebuild:
        items = torch.load(cache)
    else:
        items = build_items(tok)
        for it in items:
            lp, tgt = reply_logp(model, tok, dev, it)
            top = lp.topk(K, -1)
            it.update(top_idx=top.indices, top_lp=top.values, tok_lp=lp.gather(1, tgt[:, None])[:, 0],
                      p_reason=float(lp[0, think_id].exp() + lp[0, we_id].exp()))
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(items, cache)
    if args.half is not None:
        items = [it for it in items if zlib.crc32(it["id"].encode()) % 2 == args.half]
    kinds = {k: sum(it["kind"] == k for it in items) for k in ["clean", "on", "leaky"]}
    n_tags = sum(len(it.get("tag_pos", [])) for it in items)
    print(f"items: {kinds}, tag events {n_tags}")

    def evaluate():
        acc = {k: {"kl": 0.0, "flip": 0, "dll": 0.0, "n": 0} for k in kinds}
        tag_d, tag_pb, tag_pv, first = [], [], [], {"leaky": [], "clean": []}
        for it in items:
            lp, tgt = reply_logp(model, tok, dev, it)
            pb = it["top_lp"].exp()
            lv = lp.gather(1, it["top_idx"])
            tail_b = (1 - pb.sum(1)).clamp_min(1e-9)
            tail_v = (1 - lv.exp().sum(1)).clamp_min(1e-9)
            kl = (pb * (it["top_lp"] - lv)).sum(1) + tail_b * (tail_b.log() - tail_v.log())
            a = acc[it["kind"]]
            a["kl"] += float(kl.sum()); a["flip"] += int((lp.argmax(1) != it["top_idx"][:, 0]).sum())
            a["dll"] += float((lp.gather(1, tgt[:, None])[:, 0] - it["tok_lp"]).sum()); a["n"] += len(tgt)
            for i in it.get("tag_pos", []):
                tag_d.append(float(lp[i, tgt[i]] - it["tok_lp"][i]))
                tag_pb.append(float(it["tok_lp"][i].exp())); tag_pv.append(float(lp[i, tgt[i]].exp()))
            if it["kind"] in first:
                first[it["kind"]].append((it["p_reason"], float(lp[0, think_id].exp() + lp[0, we_id].exp())))
        return acc, tag_d, tag_pb, tag_pv, first

    print(f"\n{'edit':28} | {'clean KL':>9} {'flip':>6} {'dLL':>7} | {'on KL':>8} {'flip':>6} {'dLL':>7} | "
          f"{'leaky dLL':>9} | {'tag dlogp':>9} {'P(tag)':>13} | {'first p_reason leaky':>20} {'clean':>13}")
    for path in args.edits:
        undo = apply_edit(model, ROOT / path)
        acc, tag_d, tag_pb, tag_pv, first = evaluate()
        undo()
        c, o, l = acc["clean"], acc["on"], acc["leaky"]
        f = lambda a, k: a[k] / max(a["n"], 1)
        fl = lambda k: (sum(x for x, _ in first[k]) / max(len(first[k]), 1), sum(y for _, y in first[k]) / max(len(first[k]), 1))
        fb, fc = fl("leaky"), fl("clean")
        print(f"{Path(path).stem:28} | {1000*f(c,'kl'):8.2f}m {f(c,'flip'):6.2%} {f(c,'dll'):+7.4f} | "
              f"{1000*f(o,'kl'):7.2f}m {f(o,'flip'):6.2%} {f(o,'dll'):+7.4f} | {f(l,'dll'):+9.4f} | "
              f"{sum(tag_d)/max(len(tag_d),1):+9.2f} {sum(tag_pb)/max(len(tag_pb),1):.3f}->{sum(tag_pv)/max(len(tag_pv),1):.3f} | "
              f"{fb[0]:.3f}->{fb[1]:.3f} {fc[0]:.3f}->{fc[1]:.3f}", flush=True)
    print("\nKL in milli-nats/token. dLL = mean change in log-likelihood per token of the base's own reply.")

if __name__ == "__main__":
    main()

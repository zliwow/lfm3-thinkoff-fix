"""Which attention heads look back at the `</think>` token from reply positions?

Replays dev prompts (thinking OFF) + their baseline replies (runs/base) through the model and, for each full-attention
layer, recomputes per-head attention weights and sigmoid output gates from the captured self_attn inputs.

Per head it reports: mean attention from reply positions to `</think>` (overall and by distance), mean gate, and
gate*attention (the factor a rank-1 o_proj edit keyed on `</think>`'s value vector would be scaled by).
Also saves value vectors at `</think>` and a sample of other positions (for fitting the edit's read-out vector).

Usage: python scripts/heads.py [--layers 2 6 10 14 18 22] [--max-reply 512]
"""
import argparse, json, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import load, prompt_ids

ROOT = Path(__file__).resolve().parent.parent

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[2, 6, 10, 14, 18, 22])
    ap.add_argument("--max-reply", type=int, default=512)
    ap.add_argument("--run", default="base")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--out", default="heads_dev")
    args = ap.parse_args()

    tok, model, dev = load("LiquidAI/LFM3-1.7B")
    mod = sys.modules[type(model).__module__]
    rope = mod.apply_rotary_pos_emb
    close_id = tok.convert_tokens_to_ids("</think>")
    open_id = tok.convert_tokens_to_ids("<think>")

    prompts = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/prompts.jsonl")}
    runs = [json.loads(l) for l in open(ROOT / "runs" / args.run / "results.jsonl")]
    runs = [r for r in runs if r["split"] == args.split]

    captured = {}
    def pre_hook(layer_idx):
        def fn(_m, _args, kwargs):
            captured[layer_idx] = (kwargs["hidden_states"].detach(), kwargs["position_embeddings"])
        return fn
    for l in args.layers:
        model.model.layers[l].self_attn.register_forward_pre_hook(pre_hook(l), with_kwargs=True)

    H, KV, D = model.config.num_attention_heads, model.config.num_key_value_heads, model.config.head_dim
    group = H // KV
    stats = {l: {"att": torch.zeros(H), "att_near": torch.zeros(H), "att_far": torch.zeros(H), "gate": torch.zeros(H),
                 "ga": torch.zeros(H), "n": 0, "n_near": 0, "n_far": 0, "self_att": torch.zeros(H), "self_gate": torch.zeros(H)}
             for l in args.layers}
    v_think = {l: [] for l in args.layers}
    v_other = {l: [] for l in args.layers}
    g = torch.Generator().manual_seed(0)

    with torch.no_grad():
        for r in runs:
            p_ids = prompt_ids(tok, prompts[r["id"]]["prompt"], dev)["input_ids"]
            reply_ids = tok(r["reply"], add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            seq = torch.cat([p_ids, reply_ids[:, : args.max_reply]], dim=1)
            p = p_ids.shape[1] - 1
            assert int(seq[0, p]) == close_id
            model(input_ids=seq)
            T = seq.shape[1]
            for l in args.layers:
                attn = model.model.layers[l].self_attn
                x, (cos, sin) = captured[l]
                shp = (1, T, -1, D)
                q = attn.q_norm(attn.q_proj(x).view(shp)).transpose(1, 2)
                k = attn.k_norm(attn.k_proj(x).view(shp)).transpose(1, 2)
                v = attn.v_proj(x).view(shp).transpose(1, 2)            # (1, KV, T, D)
                q, k = rope(q, k, cos, sin)
                k = k.repeat_interleave(group, dim=1)
                scores = (q.float() @ k.float().transpose(2, 3)) * attn.scaling
                scores = scores + torch.triu(torch.full((T, T), float("-inf"), device=dev), 1)
                a = scores.softmax(-1)[0]                               # (H, T, T)
                gate = torch.sigmoid(attn.gate_proj(x).float())[0].T    # (H, T)
                col = a[:, p + 1:, p]                                   # attention from reply positions to </think>
                gt = gate[:, p + 1:]
                st = stats[l]
                st["att"] += col.sum(1).cpu(); st["gate"] += gt.sum(1).cpu(); st["ga"] += (col * gt).sum(1).cpu()
                st["n"] += col.shape[1]
                near, far = col[:, :64], col[:, 64:]
                st["att_near"] += near.sum(1).cpu(); st["n_near"] += near.shape[1]
                st["att_far"] += far.sum(1).cpu(); st["n_far"] += far.shape[1]
                st["self_att"] += a[:, p, p].cpu(); st["self_gate"] += gate[:, p].cpu()
                v_think[l].append(v[0, :, p].float().cpu())             # (KV, D)
                idx = torch.randint(0, T, (24,), generator=g)
                idx = idx[(seq[0, idx.to(seq.device)] != close_id).cpu()]
                v_other[l].append(v[0][:, idx.to(dev)].float().cpu().transpose(0, 1))  # (n, KV, D)

    out = ROOT / "probes" / args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"v_think": {l: torch.stack(v) for l, v in v_think.items()},
                "v_other": {l: torch.cat(v) for l, v in v_other.items()}}, out / "values.pt")
    summary = {}
    print(f"{len(runs)} replies replayed. Columns: mean attention to </think> from reply positions (all / first 64 / later),")
    print("mean gate at reply positions, mean gate*attention, and at the </think> position itself: self-attention, gate.\n")
    for l in args.layers:
        st = stats[l]
        att, near, far = st["att"] / st["n"], st["att_near"] / st["n_near"], st["att_far"] / max(st["n_far"], 1)
        gate, ga = st["gate"] / st["n"], st["ga"] / st["n"]
        sa, sg = st["self_att"] / len(runs), st["self_gate"] / len(runs)
        summary[l] = {h: {"att": float(att[h]), "near": float(near[h]), "far": float(far[h]), "gate": float(gate[h]),
                          "ga": float(ga[h]), "self_att": float(sa[h]), "self_gate": float(sg[h])} for h in range(H)}
        order = sorted(range(H), key=lambda h: -float(ga[h]))[:5]
        print(f"layer {l:2d} top heads by gate*att: " + "  ".join(
            f"h{h}(att {att[h]:.2f}/{near[h]:.2f}/{far[h]:.2f} gate {gate[h]:.2f} ga {ga[h]:.3f} | self {sa[h]:.2f},{sg[h]:.2f})" for h in order))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

if __name__ == "__main__":
    main()

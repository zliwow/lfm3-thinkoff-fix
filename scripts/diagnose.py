"""Find where (which layer) LFM3 decides to reason despite `<think></think>`.

Inputs (from probe.py --save-hidden):
  probes/<off>/  thinking OFF: residual stream at the last prompt position (after `</think>`)
  probes/<on>/   thinking ON (optional): residual stream at the last prompt position (after `<think>`)

For each layer:
  r_l  = mean(h | reasoning start) - mean(h | answer start), computed on half A of the prompts
  AUC  = how well projecting onto r_l separates reasoning vs answer starts on held-out half B
  on_pos = where thinking-ON states sit along r_l: 0 = like clean thinking-off answers, 1 = like leakers
Saves unit directions to probes/<off>/directions.pt.

Usage: python scripts/diagnose.py --off base-diag --on base-diag-on
"""
import argparse, json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent

def auc(y, s):
    """P(score of a random positive > score of a random negative), ties counted half."""
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).float().mean()
    eq = (pos[:, None] == neg[None, :]).float().mean()
    return float(gt + 0.5 * eq)

def load(name):
    d = ROOT / "probes" / name
    rows = [json.loads(l) for l in open(d / "probe.jsonl")]
    h = torch.load(d / "hidden.pt")
    assert [r["id"] for r in rows] == h["ids"]
    return rows, h["hidden"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--off", required=True)
    ap.add_argument("--on", default=None)
    args = ap.parse_args()

    rows, H = load(args.off)                       # H: (N, L+1, d)
    y = torch.tensor([r["top1_reason"] for r in rows])
    n = len(rows)
    half_a = torch.arange(n) % 2 == 0
    half_b = ~half_a
    print(f"{n} prompts, {int(y.sum())} reasoning starts ({int(y[half_a].sum())} in A, {int(y[half_b].sum())} in B)")
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], [0, 0])
        by_cat[r["category"]][0] += r["top1_reason"]; by_cat[r["category"]][1] += 1
    print("reasoning starts by category:", {k: f"{a}/{b}" for k, (a, b) in by_cat.items()})

    Hon = None
    if args.on:
        rows_on, Hon = load(args.on)
        assert [r["id"] for r in rows_on] == [r["id"] for r in rows]

    dirs = []
    print(f"\n{'layer':>5} {'AUC(B)':>7} {'sep/sd':>7} {'|diff|/|h|':>10} {'on_pos':>7}")
    for l in range(H.shape[1]):
        h = H[:, l]
        mu1, mu0 = h[half_a & y].mean(0), h[half_a & ~y].mean(0)
        diff = mu1 - mu0
        r = diff / diff.norm()
        dirs.append(r)
        s = h @ r
        sd = s[half_b].std()
        sep = (s[half_b & y].mean() - s[half_b & ~y].mean()) / sd
        line = f"{l:5d} {auc(y[half_b], s[half_b]):7.3f} {float(sep):7.2f} {float(diff.norm() / h.norm(dim=1).mean()):10.3f}"
        if Hon is not None:
            s_on = Hon[:, l] @ r
            c0, c1 = s[~y].mean(), s[y].mean()
            line += f" {float((s_on.mean() - c0) / (c1 - c0)):7.2f}"
        print(line)
    torch.save({"layers": list(range(H.shape[1])), "dirs": torch.stack(dirs)}, ROOT / "probes" / args.off / "directions.pt")
    print(f"\nsaved directions to probes/{args.off}/directions.pt")

if __name__ == "__main__":
    main()

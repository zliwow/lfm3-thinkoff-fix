"""Build the release folder: the original LiquidAI/LFM3-1.7B files at the pinned revision, with exactly one tensor changed.

  release/<name>/model.safetensors   original weights + the edit (only model.layers.22.self_attn.o_proj.weight differs)
  release/<name>/wsp_edit.safetensors  the edit alone: exact bf16-effective delta for each edited head slice + its rank-1 factors
  all other repo files (config, tokenizer, chat template, custom code, LICENSE) copied unchanged from the pinned revision

Checks: every other tensor is bit-identical to the original; the edited tensor is bit-identical to the tested checkpoint.

Usage: python scripts/make_release.py --edit edits/l22h7-b0.35.pt --checkpoint checkpoints/l22h7-b0.35 --name LFM3-1.7B-nothink-fix
"""
import argparse, hashlib, shutil
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
BASE, REV = "LiquidAI/LFM3-1.7B", "f382538cba9c99c6706a608e91c567c7b530b751"

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edit", required=True)
    ap.add_argument("--checkpoint", required=True, help="the checkpoint that was evaluated, to verify bit-identity")
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    src = Path(snapshot_download(BASE, revision=REV, ignore_patterns=["assets/*", ".eval_results/*", "README.md"]))
    out = ROOT / "release" / args.name
    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.name not in ("model.safetensors", ".gitattributes"):
            shutil.copyfile(f, out / f.name)

    E = torch.load(ROOT / args.edit)
    param, D = E["param"], E["head_dim"]
    with safe_open(src / "model.safetensors", "pt") as s:
        meta = s.metadata()
        tensors = {k: s.get_tensor(k) for k in s.keys()}
    W = tensors[param]
    new = W.float().clone()
    for h, d in E["deltas"].items():
        new[:, h * D:(h + 1) * D] += d
    new = new.to(W.dtype)
    with safe_open(ROOT / args.checkpoint / "model.safetensors", "pt") as s:
        tested = s.get_tensor(param)
        assert torch.equal(new, tested), "rebuilt tensor differs from the evaluated checkpoint"
        n_diff = [k for k in s.keys() if k != param and not torch.equal(s.get_tensor(k), tensors[k])]
    assert not n_diff, f"evaluated checkpoint differs from base in other tensors: {n_diff[:5]}"
    changed = (new != W)
    print(f"{param}: {int(changed.sum())} of {W.numel()} entries changed, all in columns "
          f"{sorted({int(c) // D for c in changed.any(0).nonzero().flatten()})} (head slices of {D})")
    tensors[param] = new
    save_file(tensors, out / "model.safetensors", metadata=meta)

    edit_t = {}
    for h, d in E["deltas"].items():
        exact = (new[:, h * D:(h + 1) * D].float() - W[:, h * D:(h + 1) * D].float())
        edit_t[f"head{h}.delta"] = exact.contiguous()
    edit_t["u"] = E["u"].float().contiguous()
    edit_t["w"] = E["w"].float().contiguous()
    save_file(edit_t, out / "wsp_edit.safetensors", metadata={
        "base_model": BASE, "base_revision": REV, "param": param, "heads": ",".join(map(str, E["deltas"])),
        "head_dim": str(D), "apply": "W = (W.float() + delta placed at columns head*head_dim:(head+1)*head_dim).to(bfloat16)",
        "rank1": "delta ~= outer(u, w) before bf16 rounding"})

    with safe_open(out / "model.safetensors", "pt") as s:
        same = sum(torch.equal(s.get_tensor(k), tensors[k]) for k in s.keys())
        print(f"release model.safetensors: {same}/{len(tensors)} tensors read back identical; metadata {s.metadata()}")
    for f in sorted(out.iterdir()):
        ident = (src / f.name).exists() and f.name != "model.safetensors" and sha256(f) == sha256(src / f.name)
        print(f"  {f.name:28} {f.stat().st_size:>12,}  {'unchanged from base' if ident else 'NEW/CHANGED'}")
    print(f"sha256 model.safetensors {sha256(out / 'model.safetensors')}")

if __name__ == "__main__":
    main()

"""Build the release folder for a full_deltas edit (v3/v3c): the original LiquidAI/LFM3-1.7B files at the pinned
revision, with only the edited tensors changed in model.safetensors.

  release/<name>/model.safetensors     original weights + the edit
  release/<name>/wsp_edit.safetensors  the edit alone: old and new values of every changed row/column, plus the design vectors
  every other file (config, tokenizer, chat template, generation config, custom code, LICENSE) copied unchanged

Checks: every other tensor is bit-identical to the original; the edited tensors are bit-identical to what the
evaluation harness produced in memory (tf_eval.apply_edit on MPS, bf16).

Usage: python scripts/make_release_v3.py --edit edits/v3c-b8.pt --name hf-v3c
"""
import argparse, hashlib, json, shutil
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
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    src = Path(snapshot_download(BASE, revision=REV, ignore_patterns=["assets/*", ".eval_results/*", "README.md"]))
    out = ROOT / "release" / args.name
    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.name not in ("model.safetensors", ".gitattributes"):
            shutil.copyfile(f, out / f.name)

    E = torch.load(ROOT / args.edit)
    with safe_open(src / "model.safetensors", "pt") as s:
        meta = dict(s.metadata() or {})
        tensors = {k: s.get_tensor(k) for k in s.keys()}
    mps = torch.backends.mps.is_available()
    edit_t, summary = {}, {}
    for full_name, d in E["full_deltas"].items():
        key = full_name if full_name in tensors else full_name.removeprefix("model.")
        W = tensors[key]
        assert W.dtype == torch.bfloat16 and W.shape == d.shape, (key, W.dtype, W.shape, d.shape)
        new = (W.float() + d).to(W.dtype)
        if mps:  # the evaluated model was edited in memory on MPS: confirm the rounding is the same
            on_mps = (W.to("mps").float() + d.to("mps")).to(W.dtype).cpu()
            assert torch.equal(new, on_mps), f"{key}: CPU and MPS edits differ"
        changed = new != W
        rows = changed.any(1).nonzero().flatten().tolist()
        cols = changed.any(0).nonzero().flatten().tolist()
        if len(rows) <= len(cols):
            axis, idx = "rows", rows
            old_s, new_s = W[rows].float(), new[rows].float()
        else:
            axis, idx = "cols", cols
            old_s, new_s = W[:, cols].float(), new[:, cols].float()
        outside = changed.clone()
        if axis == "rows": outside[rows] = False
        else: outside[:, cols] = False
        assert not outside.any()
        edit_t[f"{key}.old"] = old_s.contiguous()
        edit_t[f"{key}.new"] = new_s.contiguous()
        summary[key] = {"axis": axis, "index": idx, "entries_changed": int(changed.sum()), "entries_total": W.numel()}
        print(f"{key}: {int(changed.sum())} of {W.numel()} entries changed, {axis} {idx}")
        tensors[key] = new
    for k in ("a", "q", "col", "col2"):
        if k in E:
            edit_t[f"design.{k}"] = E[k].float().cpu().contiguous()
    meta_out = meta | {"modified_from": f"{BASE}@{REV}",
                       "modification": "weight-space edit v3c: MLP neurons %d and %d of layer %d repurposed; tensors changed: %s. "
                                       "This file was changed from the original; see README.md." %
                                       (E["neuron"], E["neuron2"], E["layer"], ", ".join(summary))}
    save_file(tensors, out / "model.safetensors", metadata=meta_out)
    save_file(edit_t, out / "wsp_edit.safetensors", metadata={
        "base_model": BASE, "base_revision": REV, "changed": json.dumps(summary),
        "apply": "for each tensor T: T[rows] = <T>.new (or T[:, cols] = <T>.new), cast to bfloat16; <T>.old holds the original values",
        "neurons": json.dumps({"we_neuron": E["neuron"], "think_guard_neuron": E["neuron2"], "layer": E["layer"],
                               "k": E["k"], "k2": E["k2"], "theta": E["theta"], "B": E["B"]}),
        "build_args": json.dumps(E["args"])})

    with safe_open(src / "model.safetensors", "pt") as s0, safe_open(out / "model.safetensors", "pt") as s1:
        assert set(s0.keys()) == set(s1.keys())
        diff = [k for k in s0.keys() if not torch.equal(s0.get_tensor(k), s1.get_tensor(k))]
        print(f"release model.safetensors: {len(list(s1.keys()))} tensors, differing from base: {diff}")
        assert sorted(diff) == sorted(summary)
    for f in sorted(out.iterdir()):
        ident = (src / f.name).exists() and f.name != "model.safetensors" and sha256(f) == sha256(src / f.name)
        print(f"  {f.name:28} {f.stat().st_size:>12,}  {'unchanged from base' if ident else 'NEW/CHANGED'}")
    print(f"sha256 model.safetensors {sha256(out / 'model.safetensors')}")
    print(f"sha256 base  model.safetensors {sha256(src / 'model.safetensors')}")

if __name__ == "__main__":
    main()

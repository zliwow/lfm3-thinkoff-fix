"""A do-nothing control edit: one MLP neuron in layer 0 has its output weights scaled by 1 + 2^-6 (about one bfloat16 step).
Functionally negligible, but in bfloat16 any change re-rolls sampling wherever two tokens are nearly tied, so a run with this
edit shows how much a benchmark score moves when nothing meaningful changed (same seed, same prompts).
Usage: python scripts/make_jitter_edit.py [--neuron 0] [--name jitter]
"""
import argparse
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--neuron", type=int, default=0)
ap.add_argument("--name", default="jitter")
args = ap.parse_args()
model = AutoModelForCausalLM.from_pretrained("LiquidAI/LFM3-1.7B", revision="f382538cba9c99c6706a608e91c567c7b530b751",
                                             dtype=torch.bfloat16, trust_remote_code=True)
name = "model.layers.0.feed_forward.w2.weight"
W = dict(model.named_parameters())[name].detach().float()
d = torch.zeros_like(W)
d[:, args.neuron] = W[:, args.neuron] * 2 ** -6
new = (W + d).to(torch.bfloat16).float()
print(f"{name} column {args.neuron}: {int((new != W).sum())} of {W.shape[0]} entries change after bfloat16 rounding; "
      f"relative change of the column {float((new - W)[:, args.neuron].norm() / W[:, args.neuron].norm()):.4f}")
torch.save({"full_deltas": {name: d}, "note": "do-nothing control"}, ROOT / "edits" / f"{args.name}.pt")
print(f"saved edits/{args.name}.pt")

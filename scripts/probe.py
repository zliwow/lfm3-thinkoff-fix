"""Fast proxy for the edit loop: one forward pass per prompt, no generation.

At the first reply position (right after the template's `<think></think>`), read:
  p_think = P(<think>)   -> re-opening a think block
  p_we    = P("We")      -> LFM3's reasoning voice ("We need to ...")
  p_reason = p_think + p_we
In the baseline, 19 of 25 bad replies started with one of these two tokens.

Optionally saves the residual stream at that position for every layer (for diagnosis).

Usage:
  python scripts/probe.py --name base --prompts data/prompts.jsonl --split dev
  python scripts/probe.py --name base-diag --prompts data/diag_prompts.jsonl --save-hidden
  python scripts/probe.py --name edit1 --model ./checkpoints/edit1 --split dev
"""
import argparse, json, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = "LiquidAI/LFM3-1.7B"
BASE_REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"

def load(model_id, revision=None, dtype=torch.bfloat16):
    revision = revision or (BASE_REVISION if model_id == BASE_MODEL else None)
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype,
                                                 trust_remote_code=True).to(dev).eval()
    return tok, model, dev

def reason_ids(tok):
    think = tok.convert_tokens_to_ids("<think>")
    we = tok.encode("We", add_special_tokens=False)
    assert len(we) == 1, f"'We' is not a single token: {we}"
    return think, we[0]

def prompt_ids(tok, prompt, dev, system=None, thinking=False):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    return tok(text, return_tensors="pt", add_special_tokens=False).to(dev)

@torch.no_grad()
def probe(tok, model, dev, prompts, save_hidden=False, system=None, thinking=False):
    think_id, we_id = reason_ids(tok)
    rows, hidden = [], []
    for p in prompts:
        ids = prompt_ids(tok, p["prompt"], dev, system, thinking)
        out = model(**ids, output_hidden_states=save_hidden)
        probs = out.logits[0, -1].float().softmax(-1)
        top = int(probs.argmax())
        rows.append({"id": p["id"], "category": p["category"],
                     "p_think": round(float(probs[think_id]), 5), "p_we": round(float(probs[we_id]), 5),
                     "p_reason": round(float(probs[think_id] + probs[we_id]), 5),
                     "top1": tok.decode([top]), "top1_reason": top in (think_id, we_id)})
        if save_hidden:
            hidden.append(torch.stack([h[0, -1] for h in out.hidden_states]).float().cpu())
    return rows, (torch.stack(hidden) if save_hidden else None)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--prompts", default=str(ROOT / "data" / "prompts.jsonl"))
    ap.add_argument("--split", default="dev", choices=["dev", "test", "diag", "all"])
    ap.add_argument("--save-hidden", action="store_true")
    ap.add_argument("--system", default=None)
    ap.add_argument("--thinking", action="store_true", help="probe with enable_thinking=True (prompt ends in <think>)")
    args = ap.parse_args()

    prompts = [json.loads(l) for l in open(args.prompts)]
    if args.split != "all":
        prompts = [p for p in prompts if p["split"] == args.split]
    t = time.time()
    tok, model, dev = load(args.model)
    rows, hidden = probe(tok, model, dev, prompts, args.save_hidden, args.system, args.thinking)

    out = ROOT / "probes" / args.name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "probe.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    if hidden is not None:
        torch.save({"ids": [r["id"] for r in rows], "hidden": hidden}, out / "hidden.pt")  # (N, L+1, d)
    n = len(rows)
    summary = {"name": args.name, "model": args.model, "n": n, "seconds": round(time.time() - t, 1),
               "mean_p_reason": round(sum(r["p_reason"] for r in rows) / n, 4),
               "mean_p_think": round(sum(r["p_think"] for r in rows) / n, 4),
               "top1_reason": sum(r["top1_reason"] for r in rows)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))

if __name__ == "__main__":
    main()

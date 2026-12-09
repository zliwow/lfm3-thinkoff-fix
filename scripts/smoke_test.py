"""Smoke test: load LFM3-1.7B on Apple Silicon, generate with thinking off, report speed/memory/leaks."""
import time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "LiquidAI/LFM3-1.7B"
REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"  # pin: remote code + weights
dev = "mps" if torch.backends.mps.is_available() else "cpu"

t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16, trust_remote_code=True).to(dev).eval()
print(f"loaded on {dev} in {time.time()-t0:.1f}s, params={sum(p.numel() for p in model.parameters())/1e9:.2f}B")

prompts = [
    "What is a Renault Twingo? Answer in one sentence.",
    "What is the capital of Australia?",
    "Give me three tips for sleeping better.",
    "Write a haiku about rain.",
    "If a train leaves at 3pm and travels 2 hours, what time does it arrive?",
]
total_new, total_t, leaks = 0, 0.0, 0
for p in prompts:
    text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, return_tensors="pt").to(dev)
    t = time.time()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=256, do_sample=True, temperature=0.1, top_k=50,
                             repetition_penalty=1.1)
    if dev == "mps": torch.mps.synchronize()
    dt = time.time() - t
    new = out[0, ids["input_ids"].shape[1]:]
    reply = tok.decode(new, skip_special_tokens=False)
    leaked = ("<think>" in reply) or ("</think>" in reply)
    leaks += leaked
    total_new += len(new); total_t += dt
    print(f"\n--- {p}\n[{len(new)} tok, {len(new)/dt:.1f} tok/s, leak={leaked}] {reply[:300]!r}")

print(f"\nAvg decode: {total_new/total_t:.1f} tok/s | leaks: {leaks}/{len(prompts)}")
if dev == "mps":
    print(f"MPS memory: {torch.mps.driver_allocated_memory()/1e9:.2f} GB")

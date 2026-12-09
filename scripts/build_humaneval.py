"""HumanEval (164 problems) as a second, untouched code benchmark in a different prompt format from MBPP: the model gets a function
signature + docstring to complete, and no test cases in the prompt. Nothing in this project used HumanEval before (v3c was built
and chosen before this file existed). Writes data/humaneval.jsonl in the format measure_leak.py reads.
"""
import json
from pathlib import Path
from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
ds = load_dataset("openai/openai_humaneval", split="test")
rows = []
for i, ex in enumerate(ds):
    prompt = ("Complete the following Python function. Reply with the complete function in a Python code block.\n\n"
              f"```python\n{ex['prompt'].rstrip()}\n```")
    rows.append({"id": f"he-code-{i:04d}", "split": "he", "category": "code", "order": i, "source": "humaneval", "source_idx": i,
                 "task_id": ex["task_id"], "prompt": prompt, "he_prompt": ex["prompt"], "entry_point": ex["entry_point"],
                 "test": ex["test"], "canonical_solution": ex["canonical_solution"]})
out = ROOT / "data/humaneval.jsonl"
out.write_text("".join(json.dumps(r) + "\n" for r in rows))
print(f"{len(rows)} prompts -> {out.relative_to(ROOT)}")

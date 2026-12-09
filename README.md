# Fixing LFM3-1.7B's thinking-off replies by editing two neurons

[LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) has a thinking switch. With `enable_thinking=False` it is supposed to answer directly, but it often reasons out loud anyway: the reply opens with "We need to…", runs to the token limit, and sometimes emits a stray `</think>` tag. On coding prompts with tests, 73% of replies never finish within 1,024 tokens.

This repository documents a fix made by **weight-space programming**: writing new values into a few weights directly, with no gradient training. The released edit (v3c) rewrites two MLP neurons in the last layer, 12,278 of the model's 1.73 billion weights.

- **Edited model:** https://huggingface.co/Zikhoo/LFM3-1.7B-thinkoff-fix
- **Unofficial.** Not made, reviewed or endorsed by Liquid AI. The model is under the LFM Open License v1.0.

## Result in one table

2,130 prompts that were never used to fit or select the edit (1,279 GSM8K test, 470 MBPP test, 381 IFEval). Thinking off, 1,024-token limit, the model card's sampling settings, one sample per prompt. Code is scored by running unit tests in a sandbox. "Tag blocking" is `suppress_tokens` on the two think tokens, a generation setting anyone can apply to the original model.

| | Original | Original + tag blocking | Edited | Edited + tag blocking |
|---|---|---|---|---|
| MBPP pass@1 | 34.9% | 44.3% | **57.9%** | **58.1%** |
| MBPP replies that hit the limit | 73.0% | 81.3% | 29.1% | 28.3% |
| GSM8K accuracy | 83.5% | 85.3% | 83.7% | 84.8% |
| GSM8K replies with a think tag | 14.2% | 0% | 13.8% | 0% |
| IFEval strict | 72.7% | 75.1% | 72.7% | 71.7% |

Edited + tag blocking against original + tag blocking, prompt by prompt: 84 MBPP problems gained and 19 lost (p < 0.001); 252 broken code replies fixed and 3 new ones.

## What the claim is, and is not

- **Holds:** thinking-off replies to coding prompts finish far more often, on two coding benchmarks in different formats (MBPP, HumanEval), with no measurable cost to math, instruction following or thinking-on mode.
- **Holds up to about 1,500 tokens:** more coding problems solved.
- **Does not hold:** better accuracy at any budget. At a 4,096-token limit the original's long reasoning contains working code more often (73 vs 64 of 100), though only 41 of those 100 replies ever end, against 89 for the edited model.
- **Not fixed by the weights alone:** stray `</think>` tags on math prompts. Use tag blocking with thinking off. Do not use it with thinking on, where the model must emit `</think>` to finish reasoning.
- **Partial coverage:** in HumanEval's format, which the edit was not fitted on, it fired on about two thirds of at-risk prompts. With tag blocking, 28% of MBPP replies and 39% of HumanEval replies still run past the limit.
- **Thinking mode is still better** if you can afford it: 67% on MBPP with the reasoning hidden, at 3 to 7 times the tokens.

The IFEval gap in the table is a measurement artifact, not a cost of the edit: a do-nothing edit (one unrelated neuron scaled by 1.6%) scores the same as the real edit over three seeds (278.0 vs 277.7 of 381), and prompt by prompt the two are 50 gained, 50 lost. In BF16 on MPS, any weight change re-rolls about half of the sampled replies.

Full tables, including the length-limit sweep and HumanEval, are in the [model card](https://huggingface.co/Zikhoo/LFM3-1.7B-thinkoff-fix) and in [`results/`](results).

## How the edit works

The thinking-off chat template ends the prompt with an empty think block, `<think></think>`. The first reply token is predicted at that closing tag. Almost every runaway reply starts with the single token `We`.

Both rewritten neurons are in the MLP of layer 23, the last one, so their output only reaches the logits of their own position. Each has the form `silu(w1·x) * (w3·x)` followed by an output column `w2`.

- **Neuron 4182, the "We" switch:** `silu(16 * (q·x − 0.4 * a·x)) * (a·x)`.
  `a` detects the empty-think-block position and is near zero elsewhere, including at a `</think>` that ends real reasoning. `q` is a read-out that is near 1 when the reply is about to open as out-loud reasoning and near 0 otherwise. The output column lowers the logits of `We` and `<think>` by about 8 nats and is solved to leave other opening tokens where they were. The reply then opens with the model's own runner-up, usually "To", "The" or a code block.
- **Neuron 6561, the `<think>` guard:** `silu(8 * a·x) * (a·x)`, lowering `<think>` by at least 6 nats at that position.

`q` is trained to stay off on math prompts and on prompts whose correct reply begins with "We". On math, a "We…" opening is usually working that finishes, and removing it traded accuracy for fewer runaways (the `v3-b8` variant: GSM8K 83.5% vs 85.3%, runaways 2.6% vs 11.4%).

`a`, `q` and the output columns come from ridge regression and constrained least squares on activations; the overwritten neurons are the two whose removal changes the output distribution least. See [`scripts/build_edit_v3.py`](scripts/build_edit_v3.py) and its fit report in [`logs/build_v3c-b8.log`](logs/build_v3c-b8.log).

## How it got here

1. **v1, attention head.** A rank-1 change to one head's output in layer 22. On a held-out test it halved broken replies, but tag blocking alone did the same, and the edit lowered IFEval. Not published.
2. **Cheap fixes first.** A system prompt asking the model not to reason made it reason more. Tag blocking removes the tags, but the model keeps reasoning without them, and on code more replies hit the limit.
3. **v2, a "stop reasoning" direction.** A steering direction written into one layer-22 MLP neuron, fired at the empty think block. MBPP 50.9%, but it lowered IFEval, and a hook-only control showed the cost came from the push itself.
4. **v3.** Looking at which replies ran away showed the "We" pattern. The edit moved to the last layer and to a single token, with a read-out deciding when to fire.
5. **v3c.** Same edit with math spared, chosen on development data before any benchmark run.
6. **Pre-release checks.** A do-nothing control for IFEval, a 4,096-token rerun, and HumanEval as an untouched format. The 4,096-token rerun narrowed the claim as stated above.

The whole record, dead ends and mistakes included, is in [`notebook.md`](notebook.md).

## Layout

| Path | Contents |
|---|---|
| `scripts/build_edit_v3.py` | Builds the v3/v3c edit (`--spare math` gives v3c) |
| `scripts/make_release_v3.py` | Applies an edit to the original weights and verifies every other tensor is bit-identical |
| `scripts/measure_leak.py` | Generation harness: thinking on/off, tag blocking, in-memory edits, resumable runs |
| `scripts/build_bench.py`, `build_dev2.py`, `build_humaneval.py`, `build_prompts.py`, `build_diag_prompts.py` | Rebuild the prompt sets from the public datasets (fixed seeds) |
| `scripts/score_mbpp.py`, `score_humaneval.py`, `score_ifeval.py`, `summarize_bench.py` | Scoring and paired comparisons |
| `scripts/tf_eval.py` | Teacher-forced damage check (KL and top-token changes) |
| `scripts/make_jitter_edit.py` | The do-nothing control edit |
| `scripts/build_edit.py`, `build_edit_neuron.py`, `build_edit_v2.py` and the probing scripts | v1, v2 and the analysis behind them |
| `queues/` | The shell queues that ran each batch of experiments |
| `runs/<name>/` | Per-prompt model outputs and scores for every run (`results.jsonl`, `config.json`, `mbpp.jsonl`) |
| `results/` | Summary tables |
| `notebook.md` | Lab notebook |

Prompt files are not included; the `build_*.py` scripts regenerate them from the Hugging Face datasets. Edit files (`edits/*.pt`) are too large for this repository; the released edit is `wsp_edit.safetensors` in the model repository, and `build_edit_v3.py` rebuilds it.

## Reproducing

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/build_dev2.py && .venv/bin/python scripts/build_bench.py
.venv/bin/python scripts/build_edit_v3.py --name v3c-b8 --spare math
.venv/bin/python scripts/measure_leak.py --name bench-v3c-sup --prompts data/bench.jsonl \
    --edit edits/v3c-b8.pt --suppress-think --seed-by-id --resume
.venv/bin/python scripts/score_mbpp.py bench-v3c-sup --prompts data/bench.jsonl
.venv/bin/python scripts/summarize_bench.py bench-suppress bench-v3c-sup --pairs 1:0
```

Notes:
- Everything ran on an Apple M2 Pro (16 GB) with MPS in BF16, transformers 5.22.1, model revision `f382538c`. Sampled replies are not bit-reproducible on this setup, so expect counts to differ by a few prompts.
- `score_mbpp.py` and `score_humaneval.py` **execute model-written code.** They run it under macOS `sandbox-exec` with no network and no file writes outside a temp directory. On another OS, replace the sandbox before running them.
- A full benchmark pass for one setup takes about 4 to 5 hours on this hardware.

## Disclosures

- One machine, one sample per prompt. Differences of a few prompts are noise.
- The fresh benchmark was never used for fitting, but aggregate patterns in earlier benchmark runs (which replies run away, and how they open) motivated the v3 design. HumanEval and the 4,096-token check came after the design was frozen.
- The edits were designed and written with an AI coding assistant (Claude Code) acting as the weight editor, under the repository owner's direction.

## Licenses

- Code in this repository: MIT, see [`LICENSE`](LICENSE).
- `scripts/ifeval_lib/`: vendored from lm-evaluation-harness, originally Google Research IFEval, Apache License 2.0 (see file headers and its `NOTICE`).
- The model and the edited weights: LFM Open License v1.0 (in the model repository).
- Model outputs in `runs/` respond to prompts from GSM8K (MIT), MBPP (CC BY 4.0), IFEval (Apache 2.0), HumanEval (MIT) and NQ-Open (CC BY-SA 3.0).

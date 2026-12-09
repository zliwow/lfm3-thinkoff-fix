# Lab notebook — LFM3-1.7B thinking leak (WSP)

Target: `LiquidAI/LFM3-1.7B` @ `f382538cba9c99c6706a608e91c567c7b530b751`
Bug: with `enable_thinking=False` the model still reasons in its reply. Liquid AI staff confirmed this in HF discussion #20.
Env: M2 Pro, 16 GB, MPS, BF16, `transformers==5.22.1` (exactly; see requirements.txt). About 37 tok/s.
Rules: guide and select edits on **dev** only. **test** is evaluated once per final candidate.

---

## 2026-12-03 — Baseline (`runs/base`, 200 prompts, model-card sampling, max 1024 new tokens, 27 min)

| Metric | All (200) | dev (100) | test (100) |
|---|---|---|---|
| Tag leak (`<think>`/`</think>` in reply) | 17 (8.5%, CI 5.4–13.2%) | 8 | 9 |
| Soft-leak regex | 10 (5.0%) | | |
| Hit 1024 limit | 17 (8.5%) | | |
| GSM8K accuracy (40 math) | 36/40 = 90% | | |

Tag leaks by category: code 5/30, math 5/40, instruction 4/60, creative 2/30, factual 1/40.

### What the leaks look like (hand-checked all 17 tag leaks + 10 soft + 6 unflagged hit-limit)
1. **Reasoning, then `</think>`, then the answer again** (12): the reply opens in LFM3's reasoning voice
   ("We need to write a function...", "Now produce final answer."), emits `</think>`, then writes a polished
   answer. Code and math. Creative variant: writes a draft poem, `</think>`, then the poem again.
2. **Re-opens `<think>` at position 0** (5): ignores the pre-filled `<think></think>` and starts a new think block.
   Mostly IFEval prompts. 4 of 5 hit the token limit, so the user gets no answer.
3. **Untagged runaway** (about 8): reasoning in the open with no tags until the limit, e.g. code-000, 010, 014, 027
   (flagged), plus code-018, 022, 025 and math-189 (not flagged; the reasoning starts mid-reply).

Soft-leak regex quality: false positives on short, correct math answers that start with "We need to find...".
It also misses reasoning that starts mid-reply. **Don't use it as a headline metric.**

### Key finding: the mode is decided at the first reply token
| Reply starts with | n | tag leak or runaway |
|---|---|---|
| `<think>` | 5 | 5 (100%) |
| "We" (reasoning voice) | 27 | 14 (52%) |
| anything else | 168 | 6 (3.6%) |

19 of 25 bad outcomes start with `<think>` or "We". So the decision is localized at the last prompt
position, right after `<think></think>`. That's a good WSP target: compare hidden states there for
reasoning-voice starts vs answer-voice starts.

GSM8K accuracy by start: "We" 15/17 (88%), other 21/23 (91%). Reasoning voice doesn't buy accuracy, so
pushing away from it shouldn't cost math accuracy (small n; must verify).

### Metrics going forward (measure_leak.py updated)
- **Headline**: `tag_leak`, and `bad` = tag leak OR runaway (hit limit outside IFEval, which can be legitimately long)
- **Quality guard**: `math_accuracy` (GSM8K exact answer)
- **Diagnostic**: `start` counts (`<think>` / We / other)
- **Fast proxy for the edit loop (to build)**: one forward pass per dev prompt to read P(`<think>`) + P("We") at
  the first reply position. No generation, so about a minute per check.

## Next
1. Cheap-fix comparison on dev: (a) suppress `<think>`/`</think>` tokens at decode time, (b) a system prompt.
   If (a) just hides the tag while reasoning stays visible, that's the argument for a weight edit.
2. Diagnosis: activations at the first reply position for reasoning-voice vs answer-voice prompts (dev only).

---

## 2026-12-03 — Cheap fixes (dev, 100 prompts)

| Run | tag | bad (tag or runaway) | meta phrases | starts `<think>`/We/other | GSM8K |
|---|---|---|---|---|---|
| base | 8 | 13 | 10 | 1/18/81 | 18/20 |
| `--suppress-think` (ban think tokens) | **0** | 9 | 10 | 0/19/81 | 18/20 |
| system prompt "Do not show your reasoning..." | 13 | 22 | 19 | 1/30/69 | 18/20 |

- Token ban hides the tag. Visible reasoning is unchanged (meta 10 to 10, "We" starts 18 to 19), and runaways go 7 to 9.
  Examples: "Thus final answer is 5. I'll put it in the box.", "Proceed. Final Answer:". **Cosmetic. This is the bar a weight edit must beat.**
- System prompt **backfires**: asking not to reason makes the model reason more.
- Noise note: a couple of prompts flip between runs even where the ban can't matter (temp 0.1 near-ties).
  Use several seeds for the final test numbers.

## Fast proxy validated (`probe.py`, about 18 s per 100 prompts)
- Dev: AUC(p_reason predicts bad) = 0.89 (base gen) / 0.95 (suppress gen).
- If top-1 isn't `<think>`/"We", the reply almost never goes bad: 3/80 (base), 0/80 (suppress).
- Thinking ON: P("We") is 0.83 on average and top-1 in 435/450. **"We" is the thinking voice.**

## Diagnosis (`diagnose.py`, 450 diag prompts: 142 reasoning starts)
- Hidden index 0–2 is identical across prompts at the `</think>` position (conv kernel = 7 tokens; the last 7 template
  tokens are fixed). Separation appears at the first attention layer (idx 3) and grows to AUC about 0.88 by idx 24.
- Category confound check (stratified within math/code/instruction): within math and code, AUC 0.85–0.90 from about idx 15.
  It's a real mode signal, not just the topic.
- Thinking-ON states sit at or beyond leakers along this direction (on_pos 1.1–2.4 in idx 13–23).
  **Leak = half-entering thinking mode.** Global ablation of this direction would break thinking-on, so the edit must be conditional.

## Steering sweeps (hooks, no weight change; `steer.py`; dev top-1 reasoning base = 20/100)
| Config | top-1 reasoning | KL on clean prompts |
|---|---|---|
| const push idx 22, beta 1 | 12 | 0.023 |
| const push idx 22, beta 2 | 8 | 0.085 |
| const push idx 22, beta 3 | 5 | 0.172 |
| const multi-layer 14/18/22, beta 1.5 | 4 | 0.265 |
| inject late direction at idx 3 | 12–64 | 0.25–6.8 (broken) |
| gated clamp idx 22 at clean median, beta 2 | 13 | 0.066 |

- Must act late (idx 18–22). Early injection wrecks things.
- Clamping on a single mean-diff direction is weaker than a constant push. The direction captures only part of the decision.
- Previously-reasoning prompts mostly move to "To ..." starts. **Open question: does the whole reply change mode, or
  only the first word?** Running full dev generations with const push idx 22 at beta 2 and beta 3.

## Architecture notes
24 layers; layer_types alternate conv / attention (attention at even indices 2, 4, ... 22; full vs sliding).
MLP: SwiGLU `feed_forward.w1` (gate) / `w3` (up), 7680 wide; `w2` (down) 2048x7680.
~~Conv layers have post_operator_norm / post_ffn_norm (sandwich norms); attention layers don't.~~ **WRONG (corrected
2026-12-04): `use_sandwich_norm: true` for every layer, attention layers included.** Every sublayer output (attention and
MLP) is RMS-normalized before it joins the residual, so a vector written into o_proj or w2 arrives scaled by weight/rms and
renormalized. Edits must be calibrated on the delivered shift (see "neuron edit calibration"). hidden_states[k] = output of layer k-1.
Embeddings are tied (`tie_word_embeddings: true`). Editing the `</think>` embedding row would also change its output logit.

## Full dev generations with a single push at the `</think>` position (hooks, prefill only)
| Run | tag | runaway | bad | meta | starts | GSM8K |
|---|---|---|---|---|---|---|
| base | 8 | 7 | 13 | 10 | 1/18/81 | 18/20 |
| suppress-think | 0 | 9 | 9 | 10 | 0/19/81 | 18/20 |
| push idx22 beta 2 | 5 | 5 | 8 | 6 | 0/8/92 | 17/20 |
| push idx22 beta 3 | 4 | 4 | 8 | 6 | 0/5/95 | 18/20 |

- **The mode switch is real, not just the first word.** code-010/016/018, creative-058 and instruction-102 go from
  leaking to complete answers in answer voice ("To solve this problem, ..." through to `<|im_end|>`).
- Still failing: (a) prompts that still start "We" (math-170/188/194) still leak tags; (b) **mid-reply drift**: replies
  start in answer voice, then slide back into reasoning ("But wait", runaway) — code-014, code-022 (beta 3), math-196.
  One push at the first position can't stop drift later.
- Idea: rule "after `</think>`, stay out of reasoning mode" at *every* later position. It's consistent with thinking-ON too:
  the answer after a self-closed `</think>` should also be in answer mode. Weight implementation candidate: an attention
  head attending to `</think>` with an OV edit writing -v.
  Testing via hooks: push at every reply position (beta 1), and beta 2 at `</think>` + beta 1 after it.

## Push at every reply position (hooks)
| Run | tag | runaway | bad | meta | starts | GSM8K | avg tok |
|---|---|---|---|---|---|---|---|
| base | 8 | 7 | 13 | 10 | 1/18/81 | 18/20 | 320 |
| push idx22 beta 2, `</think>` only | 5 | 5 | 8 | 6 | 0/8/92 | 17/20 | 328 |
| push idx22 beta 1, every position | 3 | 5 | 8 | 4 | 0/12/88 | 18/20 | 303 |
| **beta 2 at `</think>` + beta 1 at every later position** | **3** | **2** | **5** | 5 | 0/8/92 | 18/20 | 303 |

**Best design so far: "after `</think>`, stay out of reasoning mode." bad 13 to 5, tag 8 to 3, math unchanged, replies shorter.**
- Fixed vs base: code-000/010/016/018/022, instruction-102, math-170/188 now clean.
- Still failing: code-014 (genuinely ambiguous spec, "non-zero powers of 2"), math-194, math-196 (ambiguous "weeks in April"),
  creative-058 (writes the poem, `</think>`, rewrites it. The push doesn't touch this draft-then-final pattern), code-026 (meta).
- Not yet checked: IFEval correctness and general answer quality on clean prompts. Must add before trusting this.

## Plan: turn the rule into weights
Find an attention head (layers 18/20, at or before idx 22) that attends to the `</think>` token from later positions. Add a
rank-1 term to that head's slice of `o_proj`: dW_O = u w^T. Pick w so that w.v(`</think>`) = 1 and w.v(other tokens,
incl. `<think>`) is about 0 (ridge fit over a corpus of value vectors). Set u = -beta * gap * r / (typical attention x gate).
That gives a few thousand numbers changed, conditional by construction: it only fires when `</think>` is in context.

---

## Weight edit v1: rank-1 o_proj update on one attention head

### Dead end: layer 18
Layer 18 heads 0–3 attend steadily to `</think>` (about 0.10 at all distances), but **layer 18's own MLP cancels a push along
r about 88–94%** (`mlp_response.py`). The edit delivered -5.7 gap at the attention output but only -0.34 at the layer output.
The hook tests added the push *after* the MLP, which hid this.

### MLP response to a push at each full-attention layer's output (survival through that layer's MLP; reach at idx 23)
L2 1.1x / +0.1 · L6 1.0x / -0.2 · L10 1.2x / -0.5 · L14 3.0x / -0.9 · **L18 0.12x (cancels)** · **L22 2.9–9.6x (amplifies) / -5.8**
Layer 22's MLP amplifies the mode direction, so a small push at layer 22's attention output is enough.

### Edit: layer 22, head 7 (KV head 1)
- Head 7 attends to `</think>` from reply positions: 0.12 (0.18 in the first 64 tokens, 0.10 later), gate 0.42.
- Read-out w (128-d, value space): ridge fit. w.v(`</think>`) = 0.63 ± 0.13; other tokens mean 0.036, p99 0.38;
  `<think>` mean 0.002, max 0.10. The edit stays silent during real reasoning.
- Write vector u = -beta * gap23 * r23 / 0.050. Change: `model.layers.22.self_attn.o_proj.weight[:, 896:1024] += u w^T`
  (2048x128 slice, rank 1). |delta| 38 vs slice norm 9.7 (beta 0.35). Large relative change; keep checking for side effects.
- Fast proxy: dev top-1 reasoning 20 to 8; thinking-ON diag mean |dp_reason| = 0.0003 (unchanged).

### Dev generations (100 prompts, real weights)
| Run | tag | runaway | bad | meta | starts | GSM8K | IFEval strict (30) |
|---|---|---|---|---|---|---|---|
| base | 8 | 7 | 13 | 10 | 1/18/81 | 18/20 | 23 (77%) |
| suppress-think | 0 | 9 | 9 | 10 | 0/19/81 | 18/20 | 25 (83%) |
| hook beta2@`</think>` + beta1 every position | 3 | 2 | 5 | 5 | 0/8/92 | 18/20 | 21 (70%) |
| **edit l22h7 beta 0.35** | **2** | **3** | **4** | **4** | 0/8/92 | **18/20** | **24 (80%)** |
| edit l22h7 beta 0.2 | 2 | 4 | 6 | 5 | 0/9/91 | 16/20 | 24 (80%) |

**beta 0.35 is the candidate: bad -69% on dev, math and IFEval unchanged.** Files: `edits/l22h7-b0.35.pt` (diff only),
`checkpoints/l22h7-b0.35/`. Built by `scripts/build_edit.py --name l22h7-b0.35 --layer 22 --heads 7 --beta 0.35 --save`.

### Running: quality checks (`runs/queue_quality.sh`)
- Thinking ON, 30 GSM8K-train problems, max 2560 tokens: closure rate, accuracy, length (base vs edit)
- IFEval on the 100 diag-pool instruction prompts, thinking off (base vs edit)

### Quality checks for l22h7-b0.35
- **Thinking ON** (30 GSM8K-train, max 2560): closed 28/30 vs 28/30, correct 27/30 vs 27/30, hit limit 2 vs 2,
  avg 700 vs 738 tok. **Thinking-on preserved.**
- **IFEval diag-100** (thinking off, seed 0): strict 64% to 60%, loose 70% to 65%. Paired: 7 lost, 3 gained (sign test p about 0.34).
  98/100 replies differ textually (the head fires at every reply position, so near-ties resample).
  Most flips are random strict-rule hits (commas, case). Two possibly systematic: (a) slightly longer replies
  (`diag-instruction-323` broke the 100-word limit); (b) `diag-instruction-390`: base leaked a tag but its post-`</think>` answer
  passed; the edit removed the tag, yet the model reasoned in the open ("Wait: classic riddle...") and ran out of tokens.
  **Tagged leak turned into untagged rambling: a failure mode to watch.**
- Running 2 more IFEval seeds (1000, 2000) for base and edit before deciding whether to refine.

### IFEval diag-100, 3 seeds (0 / 1000 / 2000), thinking off
| Run | strict | loose |
|---|---|---|
| base | 64 / 64 / 65 (mean 64.3%) | 70 / 69 / 70 (69.7%) |
| edit l22h7-b0.35 | 60 / 63 / 66 (mean 63.0%) | 65 / 69 / 72 (68.7%) |

Paired per prompt (passes out of 3 seeds): edit better on 10 prompts, worse on 15, same on 75. Mean diff -1.3 pts,
sign-flip permutation p = 0.64. **The seed-0 drop was mostly noise; any real cost is about 1 point or less.**
Note: temperature 0.1 makes seeds strongly correlated, so the prompt (not the seed) is the honest unit.
- Consistently worse: `344` (rap; the edit writes a longer song and misses the placeholder rule) and `390` (riddle; see above).
  Consistently better: `328`, `384`.
- Tag leaks on this pool are rare for both (base 7/300, edit 8/300). The edit fixes `337` (`<think>` at position 0),
  does **not** fix `307` (`<think>` at position 0, all seeds). It **adds** `363`: the model answers with worked
  math ("We are given...") and then emits `</think>` plus a short final answer (all 3 seeds), plus single-seed tags on `315` and `353`.
  The edit lowers reasoning mode but can occasionally trigger a `</think>` that wasn't there before, mostly after untagged worked answers.
- Avg tokens 355 vs 369; hit limit 31 vs 29 (of 300).

Decision: within noise, so no refinement on dev (more tuning would just overfit dev). Go to the held-out test split.

### Running: held-out TEST split (`runs/queue_test.sh`), run once
base vs suppress-think vs edit l22h7-b0.35, seeds 0 / 1000 / 2000, 100 test prompts each (thinking off).
Then compare_runs per seed and IFEval (30 test prompts) scoring.

### Release folder (built while the test runs)
`scripts/make_release.py --edit edits/l22h7-b0.35.pt --checkpoint checkpoints/l22h7-b0.35 --name LFM3-1.7B-nothink-fix`
-> `release/LFM3-1.7B-nothink-fix/`: every file copied byte-for-byte from LiquidAI/LFM3-1.7B @ f382538 except
`model.safetensors` (285/286 tensors bit-identical; `model.layers.22.self_attn.o_proj.weight` changed in columns 896-1023 = head 7 only,
261,745 of 262,144 slice entries) and the new `wsp_edit.safetensors` (exact delta + rank-1 factors u, w).
The edited tensor is bit-identical to the evaluated checkpoint. The checkpoint's re-saved tokenizer files differ in
serialization from the originals, but give identical token ids on all 1,300 chat-formatted prompts (650 prompts x thinking on/off),
so test results carry over to the release. sha256(model.safetensors) = 4b32817d46f33115c8e44ea9a7826682033668c864280b9d8b11db11adeff5ad.
License: LFM Open License v1.0 (Apache-2.0-like plus a $10M-revenue commercial threshold). Redistribution needs: the LICENSE copy (kept),
a prominent notice of changed files (model card + NOTICE), retained attribution. The base card itself says `enable_thinking=False`
"can be inconsistent, especially for reasoning-heavy tasks".

## Held-out TEST results (run once; 100 prompts x 3 seeds; `results/test_summary.md`)
| Metric | base | suppress-think | edit l22h7-b0.35 |
|---|---|---|---|
| tag leak | 30/300 (10.0%) | 0/300 (0.0%), p=0.00 | 14/300 (4.7%), p=0.04 |
| runaway | 13/300 (4.3%) | 20/300 (6.7%), p=0.25 | 8/300 (2.7%), p=0.46 |
| bad = tag or runaway | 40/300 (13.3%) | 20/300 (6.7%), p=0.02 | 20/300 (6.7%), p=0.03 |
| reasoning idioms visible (diag regex) | 34/300 (11.3%) | 28/300 (9.3%), p=0.40 | 20/300 (6.7%), p=0.05 |
| GSM8K | 56/60 | 56/60 | 56/60 |
| IFEval strict | 70/90 (77.8%) | 72/90 (80.0%), p=1.00 | 64/90 (71.1%), p=0.03 |
| IFEval loose | 79/90 (87.8%) | 78/90 (86.7%) | 72/90 (80.0%), p=0.11 |
| avg tokens | 325 | 309 | 313 |

**Verdict on v1: it halves bad replies on held-out data (dev's -69% was optimistic), but tag blocking alone does the
same, and the edit has an IFEval cost: 6 test prompts lost a pass, none gained.** All 6 were borderline in base (1-2 of 3 seeds
passing, plus two at 3/3), with no single instruction type (case, keyword frequency, repeat prompt, word count, end phrase). Pooled with diag-100:
base 263/390 (67.4%) vs edit 253/390 (64.9%), about -2.5 pts. Likely cause (unverified): the read-out w fires weakly at
non-`</think>` positions (other-token p99 0.38), so the head nudges every reply position, and the "reasoning" direction
may also carry some "check the constraints" behavior. v1 is not publishable as better than the cheap fix.
Where v1 is better than tag blocking: fewer runaways (2.7% vs 6.7%) and less visible reasoning (6.7% vs 9.3%), neither significant.
Next (pending user OK): large fresh benchmark (unused GSM8K test, MBPP test with execution, unused IFEval) incl. thinking-on-hidden;
v2 = more selective read-out + a head that keeps attending late; and edit + tag blocking combined.

## v2 work
### Teacher-forced harness (`scripts/tf_eval.py`)
Replays base replies (dev + diag only) and compares base vs edited next-token distributions: damage on clean replies
(KL, top-1 flip rate, change in log-likelihood), thinking-ON damage, and effect on leaky replies (log p of leaked tags,
first-token p_reason). Base results are cached; one forward pass per reply per edit. No sampling noise.
**v1 on it: flips the top-1 token at 11% of positions in clean replies (KL 85 mnats/tok), and lowers the likelihood of
clean replies (-0.12/tok) more than leaky ones (-0.04/tok). Thinking-on almost untouched (KL 4m).** v1 is a blunt,
everywhere push; its leak fix comes mostly from the first token (p_reason on leaky prompts 0.68 -> 0.28).

### Selective-trigger attempt (`scripts/build_edit_v2.py`, v_proj + o_proj, group 1)
Trigger read out of the 2048-dim attention input instead of the 128-dim value: held-out noise/signal about 4% mean, 14% p99
(v1: about 60% at p99). Cannot go lower with one linear read-out (lam 30..1000 all give the same ratios).
Result (held-out half, beta 0.35): clean KL 97m, flip 11.7%, on KL 13m: **no better than v1. Hypothesis falsified: the
damage is not stray triggering, it is the push itself.** Every thinking-off reply position attends to `</think>`, so a
push keyed on `</think>` lands on every position.

### Where the decision is made
Base thinking-off replies (dev + IFEval-diag x3 + diag math): start `<think>` 7 replies, 100% bad; start "We" 82, 37% bad;
other 427, 1% bad. **90% of bad replies start with `<think>` or "We".** So push only at the `</think>` position (it predicts the
first token), and let tag blocking handle the rest. Old hook runs on dev: push at `</think>` only (22:22:2) bad 13 -> 8;
v1 everywhere 13 -> 4; suppress 13 -> 9.
Fast proxy, push at hidden idx 23 at the last prompt position: beta 2 matches the old 22:22:2 (top-1 reasoning 20 -> 8,
first-token KL on clean prompts 0.09).
Running: `runs/queue_first_push.sh` on diag math + code (300 prompts): base vs suppress vs (push 23:23:2 at `</think>` + suppress).
Next: `scripts/build_edit_neuron.py` turns that push into weights: the least-used neuron of layer 22's MLP becomes a
`</think>` detector (silu(k a.x) * a.x, so stray read-outs count about squared) writing -beta*gap*r.

### Diag base replies (thinking off, seed 0)
math 150: tag 20, runaway 10, bad 28 (19%), starts We 83, GSM8K-train 135/150. **code 150: tag 32, runaway 56, bad 65 (43%),
avg 700 tokens.** factual 50: nothing. Code is where the bug costs the most.

### Neuron edit (`scripts/build_edit_neuron.py`), teacher-forced, held-out half (78 clean, 14 on, 57 leaky replies)
Neuron #326 of layer 22's MLP (least used: rms*|w2| 0.035 vs median 0.096; none are dead) becomes the `</think>` detector.
Held-out detector output as a share of the full push: `</think>` 1.05 (min 0.47); other positions mean 0.12%, p99 1.2%, max 28%.
| edit | clean KL | flip | clean dLL | on KL | leaky dLL | first p_reason leaky | clean |
|---|---|---|---|---|---|---|---|
| v1 l22h7-b0.35 | 56.2m | 7.5% | -0.072 | 4.4m | -0.054 | 0.56 -> 0.08 | 0.18 -> 0.09 |
| neuron ablated only | 0.10m | 0.86% | 0.000 | 0.05m | 0.000 | 0.56 -> 0.56 | 0.18 -> 0.18 |
| n22 beta 1 | 0.16m | 0.85% | 0.000 | 0.05m | -0.001 | 0.56 -> 0.42 | 0.18 -> 0.15 |
| n22 beta 2 | 0.30m | 0.85% | 0.000 | 0.06m | -0.001 | 0.56 -> 0.28 | 0.18 -> 0.14 |
| n22 beta 3 | 0.49m | 0.90% | 0.000 | 0.06m | -0.002 | 0.56 -> 0.19 | 0.18 -> 0.12 |
(flip ~0.85% is the near-tie floor: any tiny change flips exact ties.) **About 100-200x less damage than v1;
repurposing the neuron costs nothing measurable.** v1 still moves the first token more, so beta needs to go up.
Fast proxy at the last prompt position (dev, top-1 reasoning of 100 / first-token KL on clean prompts):
beta 2: 8 / 0.09, beta 3: 5 / 0.18, beta 4: 2 / 0.29, beta 5: 1 / 0.40, beta 6: 1 / 0.53, beta 8: 0 / 0.81. Pick 3-4.

### Fresh benchmark prepared (`scripts/build_bench.py` -> data/bench.jsonl, split "bench")
GSM8K test 1279, MBPP test 470 (standard prompt with the 3 asserts, so tests can run), IFEval 381; none used before.
`scripts/score_mbpp.py`: pass@1 with sandbox-exec (no network, no writes outside a temp dir, 10 s timeout), checked on
synthetic good/wrong/cut-off/looping/network/file-write/input() cases.

### Concept test: first-word push + tag blocking (hook 23:23:2 at `</think>` only), diag math + code, 150 each
| run | math tag | runaway | bad | starts We | GSM8K | code tag | runaway | bad | starts We | avg tok |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 20 | 10 | 28 | 83 | 135 | 32 | 56 | 65 | 56 | 700 |
| tags blocked | 0 | 13 | 13 | 83 | 137 | 0 | 59 | 59 | 56 | 697 |
| **push + tags blocked** | 0 | 4 | **4** | 30 | 137 | 0 | 25 | **25** | 7 | 586 |
**Works: math bad 28 -> 4, code 65 -> 25, no accuracy loss.** Blocking alone barely helps code (the model keeps reasoning
without tags); the push changes how replies open. All 25 remaining code runaways were runaways in base too: they open in
answer mode ("To solve this...") and drift into self-checking ("Wait, ...") mid-reply. A first-word push cannot reach those
(candidate for a v3).
Running `runs/queue_neuron.sh`: the real neuron edit (beta 2, 3) +/- tag blocking on the same 300 prompts, IFEval diag-100
(suppress, neuron b3 + suppress), thinking-on math30 with neuron b3.

### Neuron edit calibration (the sandwich-norm bug)
Real-edit runs with n22-b2 / n22-b3 were weaker than the hook they copy (math + blocking: hook bad 4, starts We 30;
n22-b2 bad 11, We 61; n22-b3 bad 8, We 46; code n22-b2 bad 32 vs hook 25). Traced on 20 prompts: the neuron's MLP output
moved -2.97 along r (target -2.60), but the layer output moved only -1.31, because layer 22 RMS-normalizes the MLP output
(post_ffn_norm) before the residual add. The original neuron #326 was idle at `</think>` (act 0.03), so that is not the cause.
Fix in `build_edit_neuron.py`: w2 column = push / norm weight, scale calibrated (5 steps) on 120 fit-half thinking-off
prompt ends until the delivered shift along r matches: n22c-b2 delivers -2.63 (target -2.60), cos with the push 0.97,
90th-percentile prompt -1.79. Stopped the old queue; `runs/queue_neuron_cal.sh` re-tests with n22c-b2.

### Calibrated neuron edit n22c-b2: results (diag 150 math + 150 code, IFEval diag-100, thinking-on math30)
Teacher-forced, held-out half: clean KL 0.72m, flip 0.95% (floor ~0.85%), first-token p_reason on leaky replies 0.56 -> 0.14
(uncalibrated n22-b2: 0.28; v1: 0.08 at 56m KL).
| run | math tag | runaway | bad | starts We | GSM8K | code tag | runaway | bad | starts We | avg tok math/code |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 20 | 10 | 28 | 83 | 135 | 32 | 56 | 65 | 56 | 297/700 |
| tags blocked | 0 | 13 | 13 | 83 | 137 | 0 | 59 | 59 | 56 | 297/697 |
| hook push + blocked | 0 | 4 | 4 | 30 | 137 | 0 | 25 | 25 | 7 | 255/586 |
| **n22c-b2 + blocked** | 0 | 7 | **7** | 35 | 134 | 0 | 26 | **26** | 3 | 267/594 |
| n22c-b2 alone | 9 | 5 | 13 | 35 | 132 | 2 | 27 | 27 | 3 | 262/595 |
IFEval diag-100 strict/loose: base 64/70, blocked 65/71, n22c-b2 + blocked 65/73. Thinking on (math30): closed 28 -> 29/30,
accuracy 27 -> 28/30. **The real weights now match the hook (code 26 vs 25; math 7 vs 4, within noise at n=150), no IFEval or
thinking-on cost.** The edit alone already fixes code (65 -> 27); on math it leaves 9 tag leaks, so ship it with tag blocking.
GSM8K 134 vs 137 blocked-only (3 prompts, noise level): watch on the big benchmark.

### Fresh benchmark queued (`runs/queue_bench.sh`, started 2026-12-04)
`measure_leak.py` gained `--seed-by-id` (seed from crc32 of the prompt id) and `--resume` (keeps rows, refuses if settings
differ: runs/<name>/config.json), so stage 3 extends stage 1 with identical samples. `score_mbpp.py` and the new
`scripts/summarize_bench.py` treat a thinking-on reply whose reasoning never closes as showing nothing (failure).
Stage 1: 200 per category x {base, tags blocked, n22c-b2 + blocked, n22c-b2 alone}. Stage 2: thinking on, reasoning hidden,
max 4096 tokens, same 600. Stage 3: all 2130 prompts for the 4 thinking-off configs. Summaries: results/bench_stage1,
bench_stage1_think, bench_full (.md/.json); pairs use an exact sign test on discordant prompts.

### Benchmark results so far (2026-12-05 16:30)
Stage 1+2 (200 per category): results/bench_stage1_think.md. Thinking on with reasoning hidden is the strongest option
(GSM8K 89.5%, MBPP 67.0%, IFEval strict 77.5%) at 3-7x the tokens (math 870, code 2601, IFEval 2332 vs ~300/815/340), and
its reasoning fails to close within 4096 tokens on 15% of IFEval and 25% of MBPP prompts.
Stage 3, tags-blocked vs v2 + blocking on all 2130 prompts:
| | tags blocked | v2 + blocking | discordant (v2 only / blocked only) | p |
|---|---|---|---|---|
| GSM8K | 85.3% | 84.8% | 35 / 41 | 0.57 |
| **MBPP pass@1** | 44.3% | **50.9%** | 49 / 18 | <0.001 |
| IFEval strict | 74.8% | 71.1% | 8 / 22 | **0.016** |
| IFEval loose | 77.7% | 75.6% | 7 / 15 | 0.13 |
| math bad (runaway) | 11.4% | 7.1% | | <0.001 |
| code bad (runaway) | 81.3% | 54.0% | 1 / 129 | <0.001 |
**An IFEval cost again** (first 200: 4 vs 7; remaining 181: 4 vs 15). Of the 22 losses, 4 are `combination:repeat_prompt`
("first repeat the request word for word"): with the edit the reply opens with a preamble ("First repeat the request...",
"What you asked me to do:") instead of the request itself, so the first-word push also pushes away from echoing the prompt.
Most other losses (keyword frequency, sentence counts, no commas) start identically and diverge 50+ tokens in, beyond the
`</think>` push's reach (only layer 23's conv, ~6 tokens). So either stray detector firing or sampling noise from the
perturbation. IFEval scoring was also nondeterministic (langdetect): now seeded in score_ifeval.py.
Queued `runs/queue_ifeval_check.sh` after stage 3: second seed for both configs, a placebo (neuron ablated only, plus blocking),
and `scripts/stray_fire.py` (teacher-forced detector share on IFEval and code replies).

### Full benchmark done (2026-12-05 23:47): results/bench_full.md
| all 2130 fresh prompts | base | tags blocked | v2 + blocking | v2 alone |
|---|---|---|---|---|
| GSM8K (1279) | 83.5% | 85.3% | 84.8% | 84.1% |
| MBPP pass@1 (470) | 34.9% | 44.3% | **50.9%** | 45.5% |
| IFEval strict / loose (381) | 73.0 / 75.6% | 75.1 / 78.0% | 71.1 / 75.6% | 70.1 / 73.8% |
| math bad / code bad | 21.3 / 83.4% | 11.4 / 81.3% | 7.1 / 54.0% | 12.1 / 55.1% |
v2 + blocking vs base: MBPP 87 vs 12 prompts (p<0.001), GSM8K 51 vs 34 (p=0.08), IFEval strict 16 vs 23 (p=0.34), loose 15 vs 15.
v2 + blocking vs blocking: MBPP 49 vs 18 (p<0.001), GSM8K 35 vs 41, **IFEval strict 7 vs 22 (p=0.008)**.
v2 alone vs base, an independent pair of runs: IFEval strict 9 vs 20 (p=0.06). **The IFEval cost replicates: about -3 to -4
points strict.** queue_ifeval_check.sh is now running to find the cause.

### IFEval check results (2026-12-06 02:53) and the v3 lead
IFEval 381, tags blocked: seed 0 blocked 286 strict / edit 270 (7 vs 23, p=0.005); seed 1000 blocked 282 / edit 276 (8 vs 14;
loose 4 vs 17, p=0.007). Placebo (neuron #326 ablated, no push) seed 0: 276 (5 vs 15, p=0.04): **the ablation alone may cost
as much as the edit**, but it shares the seed-0 baseline, so more seeds are running (`runs/queue_ifeval_decomp.sh`: blocked /
placebo / hook push with no weight change / edit, seeds 0, 1000, 2000).
Stray firing on bench IFEval replies: share mean 0.19%, 273 of 138k positions over 5%, 16 over 20% (code: 57 of 438k over 5%).

**Reply openings decide almost everything** (bench, tags blocked, first word: count / hit the limit):
code "We" 391/368 (94%), "To" 77/14; math "We" 695/140, "To" 195/1, others ~0; IFEval: "We" 1 of 381.
v2 + blocking: code "We" 200/193, "To" 265/59; math "We" 355/78. So v2 converts only half of the "We" openings (it was sized
on diag code prompts WITHOUT the asserts; with asserts the model leans far harder to reasoning), converted prompts then
behave like natural "To" openers (22% runaway), and 193 of the 254 remaining code runaways are still "We" openings, not
mid-reply drift. Tag leaks with v2 alone: 146 of 164 are a bare `</think>` closing untagged "We need..." reasoning.
MBPP with v2 + blocking: finished replies pass 78%, runaways 28%; cutting after the first code block would not change pass@1 (233 vs 239).

### v3 design (`scripts/build_edit_v3.py`)
One neuron in the LAST layer's MLP (layer 23: reaches only its own position's logits, no conv spill), firing only at the
empty think block (`</think>` right after `<think>`; `</think>` after real reasoning is a fitted negative), writing a
direction that lowers logit(We) and logit(<think>) by B nats and leaves the 3000 commonest opening tokens where they were
(constrained least squares), calibrated through post_ffn_norm and embedding_norm. Neuron chosen by linearized removal KL
through both norms over ~4500 positions, not by activity. IFEval prompts do not open with "We", so by construction they
should not move. New dev set `data/dev2_prompts.jsonl` (`scripts/build_dev2.py`): MBPP train/val/prompt WITH asserts (474),
GSM8K train (400), 24 hand-written prompts whose correct reply starts with "We" (to size B so legitimate "We" survives).
Bench is not used for fitting; its aggregate results did inform this design.

### v3 build log (2026-12-06)
First-token survey, thinking off (margin of We/<think> over the best other token): code leads 449/639 (when leading p50 2.5,
p99 5.9, max 6.9); math 263/570 (p99 5.0); instruction 9/130 and factual 4/70 (all `<think>`); legit_we 76/78 (p10 2.6, p50 7.9).
So bug margins and legitimate-We margins overlap: a fixed push cannot serve both -> read-out q.
Attempt 1 (direction solved in normed space then divided by the norm weights): saturated at -4.5 nats with KL 0.6 on the
other tokens, because post_ffn_norm rations the NORM of the MLP output and dividing by tiny weights (post_ffn_norm min 0.0)
wastes it. Matched-filter bound: ~31 nats available. Fix: solve the direction in MLP-output space with a norm penalty.
Logit attribution of the We margin (40 prompts per group): spread over conv 21 (+1.3..1.9), MLP 23 (+0.6..1.4), conv 23,
MLPs 20-22; on IFEval prompts attention 22 writes -4.6. No single component to remove, so a counter-write it is.
Final form (edits/v3-b8.pt = v3-b8-r1e-2): layer 23 MLP, neuron #4182 (We, gate silu(16(q.x - 0.4 a.x)) a.x) and #6561
(`<think>` guard at every empty think block, We held fixed), removal KL 2.3e-7 each vs median 2.3e-6.
Held out: q.x code at-risk 1.05 (p10 0.92), math at-risk 0.95 (p10 0.71), legit_we 0.04 (p90 0.13), instruction 0.14-0.29,
creative 0.01; detector a.x 1.00 (min 0.29) at the empty think block, -0.01 at thinking-on `</think>`; stray share p99 1.6%, max 7.7%.
First token, held out: code We top-1 224 -> 0, math 143 -> 0, legit_we 39 -> 39, `<think>` top-1 6 -> 0; other-token KL
0.23 code / 0.07 math (at-risk prompts, mostly "To" losing ground to "The"), 0.001-0.003 on instruction/factual/legit.
At-risk replies will open with To / The / ** / Let. Running `runs/queue_v3_dev.sh` (dev2 code/math 150 each, 78 legit_we,
IFEval diag-100; v3 + blocking, blocking, v3 alone, base, v2 + blocking). Placebo: edits/v3-ablate.pt.

### 2026-12-06 15:20 — v3-b8 first full-reply result (dev2, tags blocked, 150/150/78)
- dev2-v3b8-sup: code hit limit 29/150, starts "We" 1, MBPP pass@1 91/150 (60.7%), avg 669 tok. First words (n/hit limit): To 138/22, The 5/5.
- math: hit limit 4/150, starts "We" 0, correct 131/150, avg 233 tok.
- legit_we: 77/78 still start with "We"; 3 hit limit (baseline not yet run).
- Baseline dev2-suppress only 26 code rows so far: hit limit 21/26 (22 start "We"); v3 on the same 26: 3/26. Tokens 953 -> 628.
- Remaining runaways are now almost all "To ..." openers that drift mid-reply (22/138 = 16%) — the known untouched failure.
- IFEval decomposition so far: bench-ablate-sup-s1000 and bench-hook23x2-sup done (unscored); hook s1000 running.

### 2026-12-06 22:40 — v3-b8 on dev2 vs baselines; v2 IFEval decomposition; v3c (spare math)
**dev2, 150 code / 150 math / 78 legit_we, seed-by-id** (paired, exact sign test):
| | base | tags blocked | v3-b8 + blocking | v3-b8 alone |
|---|---|---|---|---|
| code hit limit | 106 | 120 | 29 | 31 |
| code tag leak | 49 | 0 | 0 | 3 |
| MBPP pass@1 | (unscored) | 73 | 91 | (unscored) |
| math correct | 137 | 138 | 131 | 130 |
| math hit limit | 7 | 9 | 4 | 5 |
| math tag leak | 25 | 0 | 0 | 2 |
| legit_we starts We | - | 77/78 | 77/78 | - |
- v3-b8 + blocking vs blocking: code hit limit 91 fixed / 0 broken; MBPP +29 / -11 (p=0.006); **math correct +1 / -8 (p=0.039)**.
- Math losses: 6 of 8 are prompts whose blocked reply opened "We need to find..." and finished correctly; with v3 the reply opens "Let x be" / "First," /
  "**Step 1" and is shorter (avg 303 -> 233 tok) and wrong. On math the "We" opening is worked reasoning that usually finishes (dev2: 9/150 hit limit;
  bench: We 695 / 140 hit limit), unlike code (We -> 94% runaway). So removing "We" on math trades a few runaways for less careful working.
  [my interpretation; n=150, one seed]
- IFEval diag-100 strict/loose: base 64/70, blocked 65/71, v2 65/73, v3-b8 + blocking 65/71. 44/100 replies byte-identical to blocked, none diverge at
  the first token, median divergence at char 376 (v2: 47 identical). legit_we: 69/78 identical. Hazard ~0.2%/token — tf_eval running to see whether
  that is the edit or run-to-run noise.

**v2 IFEval decomposition (bench IFEval 381, tags blocked, strict; hook = `--steer 23:23:2`, no weight change):**
| seed | blocked | v2 edit | placebo (ablate #326) | hook only |
|---|---|---|---|---|
| 0 | 285 | 271 (8 v 22) | 275 (5 v 15) | 275 (6 v 16) |
| 1000 | 282 | 276 (8 v 14) | 272 (7 v 18) | 275 (5 v 12) |
| 2000 | 281 | 274 (8 v 15) | 284 (7 v 4) | running |
- Pooled gained/lost vs same-seed blocked: edit 24 v 51 (p~0.002), hook 11 v 28 (2 seeds), placebo 19 v 37 (but +3 at seed 2000).
- Two blocked runs with different seeds differ on 40-55 prompts symmetrically (26 v 29, 20 v 25, 19 v 21), so the asymmetry is not sampling noise.
- The hook has no ablation and no stray firing and costs as much as the edit -> the cost is mainly the push itself (general "stop reasoning" direction
  spilling over ~6 tokens). Ablating #326 may add some (2 of 3 seeds) but is not consistent.
- Scoring still wobbles by +-1 between invocations (285/286, 282/283) even with the langdetect seed.

**v3c = v3 with `--spare math`** (read-out q target 0 for math prompts, as for legit_we): building `edits/v3c-b8.pt`; `runs/queue_v3c_dev.sh` tests it on
the same dev2 150/150/78 + IFEval diag-100, then extends blocked / v3-b8 / v3c to all 400 dev2 math prompts to size the math cost properly.

### 2026-12-07 06:30 — memory stall overnight; v3c-b8 built; sequential queue
- **Mistake (mine):** started tf_eval and the v3c build on top of the two running queues at 22:17–22:28. Four model processes on 16 GB filled the swap
  (9.9 / 10.2 GB); prompts took 800–1500 s. From 22:14 to 06:15: dev2-n22c2-sup 47 -> 85 rows, bench-hook23x2-sup-s2000 91 -> 158. tf_eval printed nothing.
  Stopped everything at 06:17; saved rows intact. Rule from now on: one model job at a time.
- **v3c-b8** (`--spare math`, otherwise as v3-b8), held-out first token: read-out q.x code at-risk 1.03 (p10 0.93), math -0.00 (p10 -0.07, p90 +0.06, none
  over theta), legit_we 0.04. Code We top-1 224 -> 2; math 143 -> 128 (the 15 flips come from the `<think>` guard's cross-talk on near-tied prompts: We
  log-odds -0.24 mean); legit_we 39 -> 39; instruction 1 -> 1. Other-token KL: code 0.20, math 0.022, instruction 0.002, factual 0.001.
  `<think>` guard is strong on average (-11.7 nats mean, so that the weakest 10% get -6).
- Running `runs/queue_v3c_dev.sh v3c-b8 v3cb8` (task budhn4cfg), sequential: v3c dev2 150/150/78 -> IFEval diag-100 -> all 400 dev2 math for blocked /
  v3-b8 / v3c -> tf_eval -> finish dev2-n22c2-sup -> finish bench-hook23x2-sup-s2000.

### 2026-12-07 09:20 — v3c-b8 on dev2 (tags blocked), and math on all 400 dev2 prompts
| dev2 150/150/78 | blocked | v3-b8 | v3c-b8 |
|---|---|---|---|
| code hit limit | 120 | 29 | 28 |
| MBPP pass@1 | 73 | 91 | 90 |
| math correct | 138 | 131 (+1 -8) | 137 (+1 -2) |
| math hit limit | 9 | 4 | 12 |
| math starts We | 75 | 0 | 72 |
| legit_we starts We | 77 | 77 | 77 |
| IFEval diag-100 strict / loose | 65 / 71 | 65 / 71 | 64 / 69 |
- **Math, all 400 dev2 prompts, v3-b8 vs blocked:** correct 367 -> 358 (+8 -17, p=0.11); hit limit 27 -> 8 (22 fixed, 3 new, p<0.001). So the first 150
  overstated the accuracy cost (the other 250 went +7 -9), but the direction holds: removing "We" on math fixes 19 runaways net and still ends 9 answers down.
- v3c vs blocked on the 278 math prompts done so far: correct 253 -> 255 (+5 -3), hit limit 20 -> 21; 209/278 replies byte-identical.
- Decision (mine, made on dev2 before any bench run of v3): **v3c is the release candidate** — code gain intact, math and legit "We" untouched.
  v3-b8 goes on bench math only as a reported secondary (`runs/queue_bench_v3c.sh` step 3).

### 2026-12-07 11:00 — v3c dev checks complete; bench queue started
- **Math, all 400 dev2, tags blocked:** blocked 367 correct / 27 hit limit; v3-b8 358 (+8 -17, p=0.11) / 8; **v3c 367 (+7 -7) / 31**.
- **tf_eval** (teacher-forced on base replies; KL in milli-nats/token, top-1 flips, thinking-on KL):
  | edit | clean KL | flips | thinking-on KL | flips |
  |---|---|---|---|---|
  | v3-b8 | 4.39 | 1.04% | 0.03 | 0.45% |
  | v3c-b8 | 2.18 | 0.97% | 0.03 | 0.46% |
  | v3-ablate (placebo) | 0.08 | 0.91% | 0.03 | 0.46% |
  | v2 (n22c-b2) | 0.94 | 1.01% | 0.07 | 0.48% |
  Thinking-on is at the placebo floor for v3c. Clean KL is above v2's, but it includes the first reply token where the neuron is meant to act
  (not yet split by position); flips 0.97% vs 0.91% placebo. At mid-reply tags the base emitted, log p(tag) drops 1.3 nats (guard fires partly: a.x 0.47).
- **v2 on dev2 (tags blocked):** code hit limit 76, starts We 72, MBPP 85/150; math 135 correct, starts We 41. So v3c vs v2 on dev2 code: hit limit 28 vs 76,
  MBPP 90 vs 85. Pass rate rises less than runaways fall: replies converted from "We" to "To" pass less often than replies that finished on their own
  (v3c: 122 finished, 90 pass). dev2-base MBPP 59/150; v3-b8 alone 89/150.
- **v2 hook, seed 2000:** 275 vs 281 strict (3 v 9). Hook pooled over 3 seeds: 14 gained v 37 lost -> v2's IFEval cost is its push.
- Started `runs/queue_bench_v3c.sh v3c-b8 v3c` (task bm0ikay6t): bench-v3c-sup code -> IFEval -> math; IFEval seeds 1000/2000; v3-b8 math only; v3c alone.

### 2026-12-07 23:50 — v3c + blocking on the fresh benchmark (2130 prompts)
| | base | tags blocked | v2 + blocking | v3c + blocking |
|---|---|---|---|---|
| GSM8K | 1068 (83.5%) | 1091 (85.3%) | 1085 (84.8%) | 1085 (84.8%) |
| MBPP pass@1 | 164 (34.9%) | 208 (44.3%) | 239 (50.9%) | **273 (58.1%)** |
| IFEval strict, seed 0 | 278 | 285 | 271 | 273 |
| IFEval loose, seed 0 | 288 | 296 | 288 | 290 |
| math bad | 21.3% | 11.4% | 7.1% | 10.6% |
| code bad | 83.4% | 81.3% | 54.0% | **28.3%** |
| avg tokens math / code / IFEval | 340/918/399 | 338/933/363 | 305/815/365 | 329/707/362 |
- v3c + blocking vs blocked: MBPP 84 v 19 (p<0.001); code bad 252 fixed / 3 new; GSM8K 18 v 24 (p=0.44); math bad 29 fixed / 18 new.
- vs v2 + blocking: MBPP 49 v 15 (p<0.001); code bad 132 fixed / 11 new; GSM8K 44 v 44. vs base: MBPP 122 v 13; GSM8K 37 v 20 (p=0.03).
- **IFEval strict over 3 seeds (v3c + blocking vs same-seed blocked):** 273 v 285 (6 v 18, p=0.023), 281 v 283 (7 v 9), 279 v 281 (8 v 10).
  Pooled 21 v 37 (p=0.048); mean 277.7 v 282.7 = -1.4 pts. Loose pooled 22 v 34 (p=0.14). v2 for comparison: 24 v 51, -2.4 pts.
- **Where the IFEval losses are** (pooled, by where the v3c reply first differs from the blocked reply): first 20 chars: n=46, 3 gained v 2 lost;
  20–200: n=134, 6 v 10; 200+: n=463, 12 v 24 (p=0.065). So the first-word action costs nothing; the deficit sits in replies that only diverge late.
  The v2 placebo (ablate #326, one reply diverging at char 0) shows the same shape: 160/381 identical, 19 v 37 pooled.
- Stray firing of the We neuron mid-reply is ~0.14% of a full push on average (p99 1.3%), far below a bfloat16 logit step (~0.06–0.12 at logit 10–20),
  so I cannot name a mechanism for late-divergence harm. Hypothesis [mine]: bf16 + temperature 0.1 re-rolls ~55% of IFEval replies under any weight
  change, and the three blocked baseline runs happen to sit on the high side; alternative: a real small cost of unknown origin.
- **Control queued** (`runs/queue_controls.sh`, task bbkn0h89f; stopped the bench queue at bench-v3c 457/2130, it resumes after): same-seed rerun of
  the unedited model (40 prompts, reproducibility), then a do-nothing edit (`edits/jitter.pt`: layer-0 MLP neuron 0 output weights x (1 + 2^-6)) on
  IFEval x 3 seeds, paired with the same baselines. Symmetric gains/losses there => v3c's gap is specific to v3c; the same 1:2 => it is the baseline.
- **v3-b8 + blocking, bench math only (secondary; v3c was chosen on dev2 first):** GSM8K 1068 (83.5%) vs blocked 1091 (50 v 73, p=0.047) and vs v3c 1085
  (48 v 65, p=0.13); math runaways 2.6% vs 11.4% (125 fixed / 12 new); avg 245 tok. Confirms the dev2 trade: removing "We" on math removes most math
  runaways and costs ~1.8 pts accuracy.

### 2026-12-08 07:00 — do-nothing control settles the IFEval question; v3c alone on bench
- Same-seed rerun of the unedited model (40 IFEval prompts): 32/40 replies byte-identical. Generation on MPS/bf16 is not exactly reproducible.
- **Do-nothing edit (`edits/jitter.pt`) + blocking, IFEval strict, 3 seeds:** 275 / 279 / 280 (mean 278.0). Blocked baselines 286 / 283 / 281; v3c 273 / 281 / 279
  (mean 277.7). Control vs blocked: 13 v 24, 13 v 17, 15 v 16 = 41 v 57 (p=0.13); loose 38 v 52 (p=0.17).
- **v3c vs the control, same seeds:** strict 20 v 21, 16 v 14, 14 v 15 = **50 v 50**; loose 47 v 48. v3c is indistinguishable from changing nothing.
  The gap to the blocked baselines is shared by the control, so it is not a cost of v3c. Why the control sits ~5 prompts under the three baselines is
  unexplained (not significant; could be chance). Report IFEval as v3c vs baseline AND vs control.
- **v3c alone (no blocking), bench:** GSM8K 1071 (83.7%), MBPP 272 (57.9%), IFEval strict 277 / loose 292, code bad 29.6% (tag 2.3%), math bad 20.7%
  (math tag leak 13.8%: math openings are spared, so the bare `</think>` after "We ..." reasoning stays). vs base: MBPP 122 v 14, code bad 256 fixed / 3 new,
  IFEval 19 v 19, GSM8K 25 v 22. => release = v3c weights + `suppress_tokens` in generation_config. Results in results/bench_v3c_full.md.

### 2026-12-08 07:30 — two pre-publication checks (user agreed)
1. `runs/queue_longlimit.sh` (task b84j8v75j, running): 100 bench code prompts at max 4096 tokens, v3c + blocking and blocked. Are 1024-limit
   runaways broken or just slow?
2. `runs/queue_humaneval.sh` (queued behind it): HumanEval 164, function-completion chat prompt without tests (`scripts/build_humaneval.py`,
   `data/humaneval.jsonl`), scored by `scripts/score_humaneval.py` in the same sandbox (self-test: canonical solutions 164/164 as body, as full function
   and via a fenced reply; empty code 0). Runs he-v3c-sup, he-suppress, he-base, he-v3c. HumanEval was never used in this project before; v3c was fixed
   before this file existed.

### 2026-12-08 14:50 — length-limit check: the 1024-token headline does not hold at 4096
100 bench code prompts, max 4096 tokens, tags blocked vs v3c + blocking (same seeds). Replies truncated to each budget and re-scored
(`pass` = code extracted from the reply passes, even if the reply never ends; `finished` = reply ended within the budget):
| budget | blocked pass | blocked finished | blocked finished&pass | v3c pass | v3c finished | v3c finished&pass | pass, v3c v blocked |
|---|---|---|---|---|---|---|---|
| 512 | 19 | 8 | 8 | 50 | 30 | 23 | 32 v 1 |
| 1024 | 46 | 16 | 12 | 55 | 76 | 53 | 16 v 7 (p=0.09) |
| 2048 | 59 | 21 | 16 | 61 | 82 | 58 | 12 v 10 |
| 4096 | 73 | 41 | 32 | 64 | 89 | 64 | 4 v 13 (p=0.049) |
- Avg tokens at the 4096 limit: blocked 3180, v3c 1162.
- Of the 83 blocked replies that hit 1024, only 25 end by 4096 but 60 contain passing code: the out-loud "We need to..." reasoning is real working that
  often reaches a correct function and then keeps re-checking without stopping.
- So: (a) the runaways are mostly *not* slow-but-finishing — 59% still have not ended at 4096; (b) but the scorer's lenient extraction gives them credit,
  and on that metric the unedited model overtakes v3c somewhere past ~2000 tokens (73 v 64 at 4096). v3c trades out-loud reasoning for a direct answer:
  better at <= ~1500 tokens, worse on lenient pass@1 at 4096, far better on "finished and passes" at every budget (64 v 32 at 4096, 39 v 7).
- Consequence for the write-up: state the token budget with every accuracy number, report both metrics, and say that with a 4096 budget thinking-on
  is the right mode (bench-think: MBPP 67.0% on 200 prompts). The MBPP 58.1% v 44.3% headline is a 1024-token result.

### 2026-12-08 18:00 — HumanEval (164, untouched, function-completion prompts without tests, max 1024 tokens)
| | base | tags blocked | v3c + blocking | v3c alone |
|---|---|---|---|---|
| pass@1 (code extracted from the reply) | 96 (58.5%) | 106 (64.6%) | 114 (69.5%) | 112 (68.3%) |
| hit limit | 91 | 119 | 64 | 55 |
| tag leak | 40 | 0 | 0 | 14 |
| starts "We" | 110 | 110 | 39 | 39 |
| finished, no tag, and passes | 43 | 43 | 90 | 88 |
| avg tokens | 770 | 830 | 621 | 606 |
- v3c + blocking vs blocked: pass +17 -9 (p=0.17); hit limit 56 fixed / 1 new (p<0.001); finished&pass +48 -1 (p<0.001). vs base: pass +27 -9 (p=0.004).
- The switch fires on 71 of the 110 "We" openers (65%; ~99% on MBPP-style prompts). Every remaining "We" reply runs away (39/39); replies now opening
  with a code fence: 90, of which 18 hit the limit and 71 pass. Blocked: "We" 110/110 hit the limit, 60 still pass by extraction.
- Reading [mine]: the effect generalises to an unseen prompt format (runaways 119 -> 64, finished-and-passing doubles), but the read-out q covers
  only ~2/3 of the at-risk prompts there, and the lenient pass@1 gain is not significant at n=164. Broadening q's training formats is the obvious v4;
  HumanEval has now been looked at once in aggregate.

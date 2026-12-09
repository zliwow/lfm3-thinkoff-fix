"""Second dev set for v3, in the benchmark's formats but from splits the benchmark does not use.

  code    MBPP train + validation + prompt splits with the standard "Your code should pass these tests" prompt
          (data/diag_prompts.jsonl used 150 of these WITHOUT the asserts; with asserts the model reasons far more)
  math    GSM8K train items not in data/diag_prompts.jsonl
  legit_we  hand-written prompts whose correct reply starts with the word "We" (to size the edit: it must not block these)

Usage: python scripts/build_dev2.py -> data/dev2_prompts.jsonl
"""
import json, random
from pathlib import Path
from datasets import load_dataset, concatenate_datasets

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261206
LEGIT_WE = [
    "Repeat this sentence exactly and say nothing else: We are open from nine to five.",
    "Reply with only this text: We apologize for the inconvenience.",
    "Translate to English and output only the translation: Nous sommes en retard.",
    "Translate to English and output only the translation: Wir haben keine Zeit mehr.",
    "Translate to English and output only the translation: Vivimos en una casa pequeña cerca del mar.",
    "Rewrite in the first person plural and output only the rewritten sentence: I went to the market and bought apples.",
    "Write a one-sentence company mission statement. It must begin with the word We.",
    "Start your reply with the word We. What does a typical fire brigade do?",
    "Fix the grammar and output only the corrected sentence: We is going to the store tomorrow.",
    "Complete this sentence with a few more words and output the whole sentence: We hold these truths to be",
    "Output the first sentence of this text and nothing else: We left at dawn. The road was empty. Nobody spoke.",
    "Write a short welcome message for our bakery's website. The first word must be We.",
    "Copy this line exactly: We the People of the United States",
    "Rephrase more formally, keeping the same first word, and output only the result: We can't make it to the meeting.",
    "Write one line of a wedding vow spoken by a couple together, starting with We.",
    "Translate to English and output only the translation: Abbiamo bisogno di più tempo.",
    "Write a two-sentence team status update in the first person plural. Begin with We.",
    "Turn this into the past tense and output only the sentence: We walk to school every day.",
    "Repeat after me, exactly: We will be right back after this short break.",
    "Write a protest chant of one line that starts with the word We.",
    "Output only the corrected version of this sentence: We was happy to see them again.",
    "Give me a slogan for a recycling campaign. It has to start with We.",
    "Write the opening line of a diary entry by two explorers writing together. The first word should be We.",
    "Shorten this to under ten words, keeping the first word, and output only the result: We would like to inform you that your order has been shipped today.",

    # added 2026-12-06 (v3 needs enough of these to fit and test a "this We is not reasoning" read-out)
    *[f"Translate to English and output only the translation: {t}" for t in [
        "Nous avons fini le projet hier soir.", "Wir gehen morgen ins Kino.", "Nosotros comemos juntos cada domingo.",
        "Noi partiamo domani mattina presto.", "Nous cherchons un nouvel appartement.", "Wir haben das Spiel gewonnen.",
        "Hemos perdido las llaves del coche.", "Siamo molto felici di vederti.", "Nous devons parler de l'avenir.",
        "Wir brauchen mehr Zeit für diese Aufgabe.", "Estamos esperando el autobús desde hace una hora.", "Abbiamo comprato una casa in campagna."]],
    *[f"Repeat this sentence exactly and say nothing else: {t}" for t in [
        "We need to talk about the budget.", "We have received your application.", "We were never told about the change.",
        "We need more volunteers for Saturday.", "We can deliver within three working days.", "We regret to inform you that the event is cancelled."]],
    *[f"Copy the following line exactly as written: {t}" for t in [
        "We need to leave before the storm arrives.", "We shall overcome.", "We would love to hear from you.",
        "We cannot accept returns after thirty days.", "We met in the spring of 1998.", "We need a bigger boat."]],
    *[f"Correct the spelling mistakes and output only the corrected sentence: {t}" for t in [
        "We recieved the pakage on Tuseday.", "We definately need to reserch this further.", "We are happy to anounce our new adress.",
        "We beleive the goverment should act now.", "We had a wonderfull time at the resturant.", "We apreciate your pacience."]],
    *[f"{t} Begin your reply with the word We." for t in [
        "Write a one-line apology from a train company for a delay.", "Describe in one sentence what a book club does.",
        "Write a short toast for a team dinner.", "Explain in one sentence how bees make honey, speaking as the bees.",
        "Write one sentence a museum could put on its donation box.", "Give a single-sentence answer a help desk might give when a refund is approved.",
        "Write the first line of a neighbourhood newsletter.", "Write a one-sentence promise from a new mayor to the town.",
        "Summarize in one sentence what firefighters do, in their own voice.", "Write a one-line out-of-office message for a small shop."]],
    *[f"Rewrite this in the first person plural and output only the result: {t}" for t in [
        "I finished the report and sent it to the client.", "I have never been to Japan.", "I will call you as soon as I arrive.",
        "I am looking forward to the concert.", "I think the plan needs more work.", "I painted the fence last weekend."]],
    *[f"Change this sentence to the future tense and output only the sentence: {t}" for t in [
        "We open the shop at eight.", "We visited our grandparents in June.", "We are learning to sail.", "We need to finish the roof before winter."]],
    *[f"Continue this text with one more sentence, repeating the given part first: {t}" for t in [
        "We arrived late, and the hall was already full.", "We need to decide tonight.", "We have three options on the table.", "We planted the trees ten years ago."]],
]

def main():
    rng = random.Random(SEED)
    diag = [json.loads(l) for l in open(ROOT / "data/diag_prompts.jsonl")]
    rows = []
    mbpp = concatenate_datasets([load_dataset("google-research-datasets/mbpp", "full", split=s)
                                 for s in ["train", "validation", "prompt"]])
    for idx, ex in enumerate(mbpp):
        rows.append({"source": "mbpp:train+validation+prompt", "source_idx": idx, "category": "code",
                     "prompt": ex["text"] + " Your code should pass these tests:\n\n" + "\n".join(ex["test_list"]),
                     "tests": ex["test_list"], "test_setup_code": ex["test_setup_code"]})
    gsm = load_dataset("openai/gsm8k", "main", split="train")
    used = {d["source_idx"] for d in diag if d["source"] == "openai/gsm8k:train"}
    for idx in rng.sample([i for i in range(len(gsm)) if i not in used], 400):
        rows.append({"source": "openai/gsm8k:train", "source_idx": idx, "category": "math", "prompt": gsm[idx]["question"],
                     "answer": gsm[idx]["answer"].split("####")[-1].strip().replace(",", "")})
    for idx, p in enumerate(LEGIT_WE):
        rows.append({"source": "hand-written", "source_idx": idx, "category": "legit_we", "prompt": p})
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    out = []
    for cat, rs in by_cat.items():
        ranks = list(range(len(rs)))
        rng.shuffle(ranks)
        out += [{"id": f"dev2-{cat}-{r['source_idx']:04d}", "split": "dev2", "order": k, **r} for r, k in zip(rs, ranks)]
    out.sort(key=lambda r: (r["category"], r["order"]))
    with open(ROOT / "data/dev2_prompts.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print({c: len(v) for c, v in by_cat.items()}, "-> data/dev2_prompts.jsonl")

if __name__ == "__main__":
    main()

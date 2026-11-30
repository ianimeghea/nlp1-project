import json
import re
from pathlib import Path

import numpy as np
import torch
from transformers import MarianMTModel, MarianTokenizer

from part3.llm import DEVICE, LM, sentence_embeddings
from part3.splits import folds, isear
from part3.testsets import MASK

OUT = Path("results/part3/paraphrases.json")
PIVOT = ["Helsinki-NLP/opus-mt-en-de", "Helsinki-NLP/opus-mt-de-en"]
PARAPHRASER = "qwen2.5-3b"
REWRITE = ("Rewrite the text in your own words. Keep the meaning, the first-person perspective and every detail. "
           "Do not add or remove information. Output only the rewritten text.")


def translate(texts, name, batch_size=32):
    tok = MarianTokenizer.from_pretrained(name)
    model = MarianMTModel.from_pretrained(name).to(DEVICE).eval()
    out = []
    for s in range(0, len(texts), batch_size):
        enc = tok(texts[s:s + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=512).to(DEVICE)
        with torch.inference_mode():
            g = model.generate(**enc, num_beams=4, max_new_tokens=400)
        out += tok.batch_decode(g, skip_special_tokens=True)
    return out


def back_translate(texts):
    return translate(translate(texts, PIVOT[0]), PIVOT[1])


def llm_paraphrase(texts):
    lm = LM(PARAPHRASER)
    prompts = [lm.prompt([{"role": "system", "content": REWRITE}, {"role": "user", "content": t}]) for t in texts]
    return [o.strip() for o in lm.generate(prompts, batch_size=16, max_new_tokens=300)]


def words(text):
    return set(re.findall(r"\w+", text.lower()))


def main():
    texts, y = isear()
    _, te = folds(y)[0]
    originals = [texts[i] for i in te]
    versions = {"back-translation": back_translate(originals), "llm": llm_paraphrase(originals)}
    rows = [dict(idx=int(i), label=int(y[i]), text=t) for i, t in zip(te, originals)]
    e = sentence_embeddings(originals)
    for name, paraphrases in versions.items():
        f = sentence_embeddings(paraphrases)
        for row, p, a, b in zip(rows, paraphrases, e, f):
            o = row["text"]
            row[name] = p
            row[f"{name}_similarity"] = float(a @ b)
            row[f"{name}_change"] = 1 - len(words(o) & words(p)) / len(words(o) | words(p))
            row[f"{name}_length"] = len(p.split()) / len(o.split())
            row[f"{name}_keeps_term"] = bool(MASK.search(p)) if MASK.search(o) else None
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(OUT, "w"), indent=1)
    for name in versions:
        kept = [r[f"{name}_keeps_term"] for r in rows if r[f"{name}_keeps_term"] is not None]
        print(name, {k: round(float(np.mean([r[f"{name}_{k}"] for r in rows])), 3) for k in ["similarity", "change", "length"]},
              "keeps emotion term", round(float(np.mean(kept)), 3))


if __name__ == "__main__":
    main()

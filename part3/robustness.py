import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from features import TfIdf, token_counts
from models import LogLinear
from part2.cv import CONFIGS
from part2.embeddings import encode
from part2.models import evaluate, fit
from part3.cv import LAYERS, chosen_k, fit_probe, probe_features
from part3.finetune import FRAMING, MODEL
from part3.llm import LM, messages, sentence_embeddings, softmax
from part3.paraphrase import OUT as PARAPHRASES
from part3.splits import CACHE, demos, folds, isear, isear_embeddings, nearest
from part3.testsets import enisear, goemotions, mask
from tokenizer import get_tokenizer

OUT = Path("results/part3/robustness")


def test_sets(texts, y, te):
    rows = json.load(open(PARAPHRASES))
    assert [r["idx"] for r in rows] == list(te)
    en, en_y, _ = enisear()
    go, go_y = goemotions()
    return {
        "isear": ([texts[i] for i in te], y[te]),
        "masked": ([mask(texts[i]) for i in te], y[te]),
        "back-translation": ([r["back-translation"] for r in rows], y[te]),
        "llm-paraphrase": ([r["llm"] for r in rows], y[te]),
        "enisear": (en, en_y),
        "goemotions": (go, go_y),
    }


def tfidf_loglin(texts, y, tr, sets):
    tok = get_tokenizer(8000)
    start = time.time()
    X = token_counts(texts, tok)
    enc = TfIdf().fit(X[tr])
    clf = LogLinear(seed=0).fit(enc.transform(X[tr]), y[tr])
    seconds = time.time() - start
    return {k: clf.clf.predict_proba(enc.transform(token_counts(t, tok))) for k, (t, _) in sets.items()}, seconds


def bilstm(texts, y, tr, sets):
    torch.manual_seed(0)
    config = dict(CONFIGS["lstm-bi-fasttext300"])
    extra = [x for t, _ in sets.values() for x in t]
    X, vectors = encode(texts + extra, config.pop("emb"))
    labels = np.concatenate([y, np.zeros(len(extra), dtype=int)])
    start = time.time()
    model, _ = fit(X, labels, tr, vectors, 0, **config)
    seconds = time.time() - start
    out, offset = {}, len(texts)
    for k, (t, _) in sets.items():
        out[k] = evaluate(model, X, labels, np.arange(offset, offset + len(t)))[1]
        offset += len(t)
    return out, seconds


def llm(lm, instruction, sets, shots=()):
    return {k: softmax(lm.option_scores([lm.prompt(messages(x, instruction, FRAMING, shots)) for x in t], FRAMING))
            for k, (t, _) in sets.items()}


def llm_nearest(texts, y, tr, sets, instruction):
    emb = isear_embeddings(texts)
    lm = LM(MODEL)
    out = {}
    for k, (t, _) in sets.items():
        chats = [messages(x, instruction, FRAMING, [(texts[j], int(y[j])) for j in nearest(emb, y, tr, q)])
                 for x, q in zip(t, sentence_embeddings(t))]
        out[k] = softmax(lm.option_scores([lm.prompt(c) for c in chats], FRAMING))
    return out


def probe(texts, y, tr, sets, layer, C):
    H = probe_features(texts)[:, LAYERS.index(layer)]
    clf = fit_probe(H, y, tr, C)
    lm = LM(MODEL)
    return {k: clf.predict_proba(lm.embed(t, [layer])[:, 0]) for k, (t, _) in sets.items()}


SYSTEMS = ["tfidf-loglin", "bilstm", "zero-shot", "few-shot", "few-shot-nearest", "lora", "probe"]


def predict(system, texts, y, tr, sets, instruction):
    if system == "tfidf-loglin":
        return tfidf_loglin(texts, y, tr, sets)
    if system == "bilstm":
        return bilstm(texts, y, tr, sets)
    if system == "probe":
        best = json.load(open("results/part3/cv/probe.json"))
        return probe(texts, y, tr, sets, best["layer"], best["C"]), None
    if system == "lora":
        return llm(LM(MODEL, adapter=CACHE / "lora-fold0"), instruction, sets), None
    if system == "few-shot-nearest":
        return llm_nearest(texts, y, tr, sets, instruction), None
    shots = demos(texts, y, tr, chosen_k(), 0) if system == "few-shot" else ()
    return llm(LM(MODEL), instruction, sets, shots), None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("systems", nargs="+", choices=SYSTEMS)
    p.add_argument("--instruction", default="task")
    args = p.parse_args()

    texts, y = isear()
    tr, te = folds(y)[0]
    sets = test_sets(texts, y, te)
    OUT.mkdir(parents=True, exist_ok=True)
    for system in args.systems:
        probs, seconds = predict(system, texts, y, tr, sets, args.instruction)
        np.savez(OUT / f"{system}.npz", seconds=seconds or 0.0, **probs, **{f"y|{k}": v[1] for k, v in sets.items()})
        print(system, {k: round(float((v.argmax(1) == sets[k][1]).mean()), 3) for k, v in probs.items()})


if __name__ == "__main__":
    main()

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from part3.finetune import FRAMING, MODEL, SEARCH, train
from part3.llm import LM, messages, softmax
from part3.prompting import CONTENT_FREE
from part3.splits import CACHE, demos, dev_split, folds, isear, isear_embeddings, nearest

OUT = Path("results/part3/cv")
LAYERS = [6, 12, 18, 24]
C_VALUES = [0.01, 0.1, 1.0]
ROPE = 0.01


def chosen_k():
    few = pd.read_csv("results/part3/prompting/few.csv")
    means = few[few.selection == "random"].groupby("k").accuracy.mean()
    return int(min(k for k, a in means.items() if a >= means.max() - ROPE))


def chosen_lora():
    search = pd.read_csv("results/part3/finetune/search.csv")
    full = search[search.train_size == search.train_size.max()].copy()
    full["cost"] = full.groupby("config").seconds.cumsum()
    best = full.accuracy.max()
    row = full[full.accuracy >= best - ROPE].sort_values(["cost", "trainable"]).iloc[0]
    return row.config, dict(SEARCH[row.config], epochs=int(row.epoch))


def score_rows(system, y, logp, runs):
    pred = logp.argmax(1)
    return [dict(system=system, run=run, fold=fold, accuracy=accuracy_score(y[te], pred[te]),
                 macro_f1=f1_score(y[te], pred[te], average="macro"))
            for run in runs for fold, (_, te) in enumerate(folds(y, run))]


def save(system, rows, logp=None, cost=None):
    pd.DataFrame(rows).to_csv(OUT / f"{system}.csv", index=False)
    if logp is not None:
        np.save(OUT / f"{system}.npy", logp)
    if cost is not None:
        json.dump(cost, open(OUT / f"{system}.json", "w"), indent=1)
    print(pd.DataFrame(rows).groupby("system")[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(4))


def zero_shot(texts, y, instruction):
    lm = LM(MODEL)
    prompts = [lm.prompt(messages(t, instruction, FRAMING)) for t in texts]
    start = time.time()
    logp = lm.option_scores(prompts, FRAMING)
    cost = dict(trainable=0, train_seconds=0, inference_per_second=len(texts) / (time.time() - start))
    save("zero-shot", score_rows("zero-shot", y, logp, range(3)), logp, cost)
    prior = softmax(lm.option_scores([lm.prompt(messages(t, instruction, FRAMING)) for t in CONTENT_FREE], FRAMING)).mean(0)
    calibrated = np.log(softmax(logp) / prior)
    save("zero-shot-calibrated", score_rows("zero-shot-calibrated", y, calibrated, range(3)), calibrated, cost)


def few_shot(texts, y, instruction, k):
    lm = LM(MODEL)
    logp = np.zeros((len(texts), 7))
    start = time.time()
    for fold, (tr, te) in enumerate(folds(y)):
        shots = demos(texts, y, tr, k, fold)
        logp[te] = lm.option_scores([lm.prompt(messages(texts[i], instruction, FRAMING, shots)) for i in te], FRAMING)
    cost = dict(trainable=0, train_seconds=0, inference_per_second=len(texts) / (time.time() - start), k=k)
    save("few-shot", score_rows("few-shot", y, logp, [0]), logp, cost)


def few_shot_nearest(texts, y, instruction):
    emb = isear_embeddings(texts)
    lm = LM(MODEL)
    logp = np.zeros((len(texts), 7))
    start = time.time()
    for fold, (tr, te) in enumerate(folds(y)):
        chats = [messages(texts[i], instruction, FRAMING, [(texts[j], int(y[j])) for j in nearest(emb, y, tr, emb[i])])
                 for i in te]
        logp[te] = lm.option_scores([lm.prompt(c) for c in chats], FRAMING)
    cost = dict(trainable=0, train_seconds=0, inference_per_second=len(texts) / (time.time() - start), k=7)
    save("few-shot-nearest", score_rows("few-shot-nearest", y, logp, [0]), logp, cost)


def lora(texts, y, instruction, config, name):
    logp = np.zeros((len(texts), 7))
    logs = []
    for fold, (tr, te) in enumerate(folds(y)):
        lm = LM(MODEL)
        log = train(lm, texts, y, tr, instruction, **config)
        prompts = [lm.prompt(messages(texts[i], instruction, FRAMING)) for i in te]
        start = time.time()
        logp[te] = lm.option_scores(prompts, FRAMING)
        logs.append(dict(fold=fold, inference_per_second=len(te) / (time.time() - start), **log["epochs"][-1]))
        if fold == 0:
            lm.model.save_pretrained(CACHE / "lora-fold0")
        del lm
    cost = dict(trainable=log["trainable"], train_seconds=float(np.sum([e["seconds"] for e in log["epochs"]])),
                inference_per_second=float(np.mean([l["inference_per_second"] for l in logs])), name=name, config=config,
                folds=logs)
    save("lora", score_rows("lora", y, logp, [0]), logp, cost)


def probe_features(texts):
    path = CACHE / "probe.npy"
    if not path.exists():
        np.save(path, LM(MODEL).embed(texts, LAYERS))
    return np.load(path)


def fit_probe(X, y, tr, C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X[tr], y[tr])


def probe(texts, y):
    H = probe_features(texts)
    pool, dev = dev_split(y)
    search = [dict(layer=l, C=c, accuracy=accuracy_score(y[dev], fit_probe(H[:, i], y, pool, c).predict(H[dev, i])))
              for i, l in enumerate(LAYERS) for c in C_VALUES]
    pd.DataFrame(search).to_csv(OUT / "probe-search.csv", index=False)
    best = max(search, key=lambda s: s["accuracy"])
    X = H[:, LAYERS.index(best["layer"])]
    rows = []
    for run in range(3):
        for fold, (tr, te) in enumerate(folds(y, run)):
            pred = fit_probe(X, y, tr, best["C"]).predict(X[te])
            rows.append(dict(system="probe", run=run, fold=fold, accuracy=accuracy_score(y[te], pred),
                             macro_f1=f1_score(y[te], pred, average="macro")))
    save("probe", rows, cost=dict(best))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("systems", nargs="+", choices=["zero-shot", "few-shot", "few-shot-nearest", "lora", "probe"])
    p.add_argument("--instruction", default="task")
    args = p.parse_args()

    texts, y = isear()
    OUT.mkdir(parents=True, exist_ok=True)
    for system in args.systems:
        if system == "zero-shot":
            zero_shot(texts, y, args.instruction)
        elif system == "few-shot":
            few_shot(texts, y, args.instruction, chosen_k())
        elif system == "few-shot-nearest":
            few_shot_nearest(texts, y, args.instruction)
        elif system == "lora":
            name, config = chosen_lora()
            lora(texts, y, args.instruction, config, name)
        else:
            probe(texts, y)


if __name__ == "__main__":
    main()

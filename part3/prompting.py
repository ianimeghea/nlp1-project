import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from part3.llm import INSTRUCTIONS, LM, answer, messages, parse, softmax
from part3.splits import demos, dev_split, isear, isear_embeddings, nearest

OUT = Path("results/part3/prompting")
CONTENT_FREE = ["N/A", "", "[MASK]"]
TEMPERATURES = [0.01, 0.3, 0.7, 1.0, 1.5, 2.0]
TOP_P = [1.0, 0.9, 0.5]


def score(y, pred):
    return {"accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, labels=range(7), average="macro")}


def scored(lm, chats, framing, sequence=False):
    prompts = [lm.prompt(c) for c in chats]
    return lm.word_scores(prompts) if sequence else lm.option_scores(prompts, framing)


def mass(logp):
    return np.exp(np.logaddexp.reduce(logp, 1)).mean()


def zero(lm, texts, y, pool, dev):
    rows, store = [], {}
    for instruction in INSTRUCTIONS:
        for framing in ["letter", "word"]:
            chats = [messages(texts[i], instruction, framing) for i in dev]
            base = dict(instruction=instruction, framing=framing)
            start = time.time()
            pred = np.array([parse(o, framing) for o in lm.generate([lm.prompt(c) for c in chats])])
            rows.append(dict(base, mode="generate", seconds=time.time() - start, invalid=np.mean(pred == -1),
                             **score(y[dev], pred)))
            store[f"{instruction}|{framing}|generate"] = pred
            if framing == "word":
                start = time.time()
                logp = scored(lm, chats, framing, sequence=True)
                rows.append(dict(base, mode="sequence", seconds=time.time() - start, invalid=0.0, valid_mass=mass(logp),
                                 **score(y[dev], logp.argmax(1))))
                store[f"{instruction}|{framing}|sequence"] = logp.argmax(1)
            start = time.time()
            logp = scored(lm, chats, framing)
            rows.append(dict(base, mode="scored", seconds=time.time() - start, invalid=0.0, valid_mass=mass(logp),
                             **score(y[dev], logp.argmax(1))))
            store[f"{instruction}|{framing}|scored"] = logp.argmax(1)
            prior = softmax(scored(lm, [messages(t, instruction, framing) for t in CONTENT_FREE], framing)).mean(0)
            pred = (softmax(logp) / prior).argmax(1)
            rows.append(dict(base, mode="calibrated", seconds=rows[-1]["seconds"], invalid=0.0,
                             valid_mass=rows[-1]["valid_mass"], **score(y[dev], pred)))
            store[f"{instruction}|{framing}|calibrated"] = pred
            print(pd.DataFrame(rows[-4:]).round(3).to_string())
    return rows, store


def few(lm, texts, y, pool, dev, instruction, framing):
    emb = isear_embeddings(texts)
    configs = [("random", 1, s, None) for s in range(5)] + [("random", 1, 0, o) for o in range(1, 5)]
    configs += [("random", k, s, None) for k in (2, 4) for s in range(3)]
    configs += [("nearest", 7, 0, None), ("nearest-balanced", 1, 0, None)]
    rows, store = [], {}
    for selection, k, seed, order in configs:
        if selection == "random":
            shots = demos(texts, y, pool, k, seed, order)
            chats = [messages(texts[i], instruction, framing, shots) for i in dev]
        else:
            chats = [messages(texts[i], instruction, framing,
                              [(texts[j], int(y[j])) for j in nearest(emb, y, pool, emb[i], k, selection == "nearest-balanced")])
                     for i in dev]
        start = time.time()
        logp = scored(lm, chats, framing)
        pred = logp.argmax(1)
        last = [c[-2]["content"] for c in chats]
        rows.append(dict(selection=selection, k=k, seed=seed, order=seed if order is None else order,
                         seconds=time.time() - start, last_demo_rate=np.mean([answer(p, framing) == a for p, a in zip(pred, last)]),
                         **score(y[dev], pred)))
        store[f"{selection}|{k}|{seed}|{order}"] = pred
        print(pd.DataFrame(rows[-1:]).round(3).to_string())
    return rows, store


def sampling(lm, texts, y, pool, dev, instruction, framing):
    settings = [(t, p) for t in TEMPERATURES for p in TOP_P]
    rows, store = [], {}
    rng = np.random.default_rng(0)
    for shots in [0, 1]:
        examples = demos(texts, y, pool, 1, 0) if shots else ()
        prompts = [lm.prompt(messages(texts[i], instruction, framing, examples)) for i in dev]
        probs = lm.sampling_probs(prompts, framing, settings)
        for (t, p), q in probs.items():
            full = np.concatenate([q, 1 - q.sum(1, keepdims=True).clip(0, 1)], 1)
            full = full / full.sum(1, keepdims=True)
            draws = np.stack([[rng.choice(8, p=row) for row in full] for _ in range(5)])
            votes = np.stack([[rng.choice(8, p=row) for row in full] for _ in range(10)])
            majority = np.array([np.bincount(v[v < 7], minlength=7).argmax() if (v < 7).any() else -1 for v in votes.T])
            rows.append(dict(shots=shots, temperature=t, top_p=p, expected_accuracy=q[np.arange(len(dev)), y[dev]].mean(),
                             invalid=full[:, 7].mean(), sampled_mean=np.mean([(d == y[dev]).mean() for d in draws]),
                             sampled_std=np.std([(d == y[dev]).mean() for d in draws]),
                             majority_of_10=(majority == y[dev]).mean()))
        store[f"shots{shots}"] = probs[(1.0, 1.0)]
        print(pd.DataFrame(rows[-len(settings):]).round(3).to_string())
    return rows, store


def models(texts, y, pool, dev, instruction, framing, names):
    rows, store = [], {}
    for name in names:
        lm = LM(name)
        n = sum(p.numel() for p in lm.model.parameters())
        for k, seed in [(0, 0), (1, 0), (1, 1), (1, 2)]:
            shots = demos(texts, y, pool, k, seed) if k else ()
            chats = [messages(texts[i], instruction, framing, shots) for i in dev]
            start = time.time()
            logp = scored(lm, chats, framing)
            pred = logp.argmax(1)
            rows.append(dict(model=name, parameters=n, k=k, seed=seed, seconds=time.time() - start,
                             valid_mass=mass(logp), **score(y[dev], pred)))
            store[f"{name}|{k}|{seed}"] = pred
            print(pd.DataFrame(rows[-1:]).round(3).to_string())
        del lm
    return rows, store


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["zero", "few", "sampling", "models"])
    p.add_argument("--model", default="qwen2.5-0.5b")
    p.add_argument("--instruction", default="task")
    p.add_argument("--framing", default="word")
    p.add_argument("--models", nargs="+", default=["qwen2.5-0.5b", "smollm2-360m", "qwen3-0.6b", "qwen2.5-1.5b"])
    args = p.parse_args()

    texts, y = isear()
    pool, dev = dev_split(y)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "models":
        rows, store = models(texts, y, pool, dev, args.instruction, args.framing, args.models)
    elif args.stage == "zero":
        rows, store = zero(LM(args.model), texts, y, pool, dev)
    else:
        stage = few if args.stage == "few" else sampling
        rows, store = stage(LM(args.model), texts, y, pool, dev, args.instruction, args.framing)
    pd.DataFrame(rows).to_csv(OUT / f"{args.stage}.csv", index=False)
    np.savez(OUT / f"{args.stage}.npz", y=y[dev], **store)


if __name__ == "__main__":
    main()

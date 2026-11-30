from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from data import load_isear

CACHE = Path("artifacts/part3")


def isear():
    texts, labels = load_isear()
    return texts, np.array(labels)


def folds(y, run=0, k=10):
    return list(StratifiedKFold(n_splits=k, shuffle=True, random_state=run).split(np.zeros(len(y)), y))


def dev_split(y, per_class=100):
    pool, held = folds(y, run=100, k=5)[0]
    rng = np.random.default_rng(0)
    dev = np.concatenate([rng.choice(held[y[held] == c], per_class, replace=False) for c in range(7)])
    return pool, np.sort(dev)


def demos(texts, y, pool, k, seed, order=None):
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(pool[y[pool] == c], k, replace=False) for c in range(7)])
    np.random.default_rng(seed if order is None else order).shuffle(idx)
    return [(texts[i], int(y[i])) for i in idx]


def nearest(emb, y, pool, query, k=7, balanced=False):
    sims = emb[pool] @ query
    if balanced:
        idx = [pool[y[pool] == c][np.argmax(sims[y[pool] == c])] for c in range(7)]
        idx = sorted(idx, key=lambda j: emb[j] @ query)
    else:
        idx = pool[np.argsort(sims)[-k:]]
    return list(idx)


def isear_embeddings(texts):
    from part3.llm import sentence_embeddings
    path = CACHE / "bge.npy"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, sentence_embeddings(texts))
    return np.load(path)

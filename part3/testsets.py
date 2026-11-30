import csv
import io
import re
import urllib.request
import zipfile

import numpy as np
from datasets import load_dataset

from data import LABELS
from part3.splits import CACHE

ENISEAR = "https://www.romanklinger.de/data-sets/deISEARenISEAR.zip"
GOEMOTIONS = {"joy": "joy", "fear": "fear", "anger": "anger", "sadness": "sadness", "disgust": "disgust",
              "embarrassment": "shame", "remorse": "guilt"}
EMOTION_TERMS = [
    r"joy\w*", r"happ(y|ier|iest|iness|ily)", r"glad\w*", r"delight\w*",
    r"fear\w*", r"afraid", r"scar(ed|y)", r"frighten\w*", r"terrifi\w*",
    r"anger", r"angr\w*", r"furious\w*", r"annoy\w*", r"irritat\w*",
    r"sad", r"sadly", r"sadness\w*", r"unhapp\w*", r"depress\w*",
    r"disgust\w*", r"revolt\w*", r"repuls\w*",
    r"shame\w*", r"ashamed", r"embarrass\w*", r"humiliat\w*",
    r"guilt\w*", r"remorse\w*",
]
MASK = re.compile(r"\b(" + "|".join(EMOTION_TERMS) + r")\b", re.I)


def mask(text):
    return MASK.sub("...", text)


def enisear():
    path = CACHE / "deISEARenISEAR.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(ENISEAR, path)
    with zipfile.ZipFile(path) as z:
        rows = list(csv.DictReader(io.TextIOWrapper(z.open("deISEARenISEAR/enISEAR.tsv"), encoding="utf-8"), delimiter="\t"))
    texts = [r["Sentence"] for r in rows]
    y = np.array([LABELS.index(r["Prior_Emotion"].lower()) for r in rows])
    votes = np.array([[int(r[e.capitalize()]) for e in LABELS] for r in rows])
    return texts, y, votes


def goemotions():
    d = load_dataset("google-research-datasets/go_emotions", "simplified")
    names = d["test"].features["labels"].feature.names
    texts, y = [], []
    for split in ["validation", "test"]:
        for x in d[split]:
            if len(x["labels"]) == 1 and names[x["labels"][0]] in GOEMOTIONS:
                texts.append(x["text"])
                y.append(LABELS.index(GOEMOTIONS[names[x["labels"][0]]]))
    return texts, np.array(y)

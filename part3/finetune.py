import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, f1_score

from part3.llm import DEVICE, LM, memory, messages, reset_memory, sync
from part3.splits import dev_split, isear

OUT = Path("results/part3/finetune")
MODEL = "qwen2.5-0.5b"
FRAMING = "word"
ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
TARGETS = {"attention": ATTENTION, "all": ATTENTION + ["gate_proj", "up_proj", "down_proj"]}
BASE = dict(r=8, alpha=16, targets="attention", lr=2e-4, epochs=1, fraction=1.0)
SEARCH = {
    "base": dict(BASE, epochs=2),
    "r1": dict(BASE, r=1, alpha=2),
    "r64": dict(BASE, r=64, alpha=128),
    "all-linear": dict(BASE, targets="all"),
    "lr5e-5": dict(BASE, lr=5e-5),
    "lr1e-3": dict(BASE, lr=1e-3),
    "data10": dict(BASE, fraction=0.1),
    "data30": dict(BASE, fraction=0.3),
}


def train(lm, texts, y, idx, instruction, r=8, alpha=16, targets="attention", lr=2e-4, epochs=1, fraction=1.0,
          batch_size=16, seed=0, dev=None, full=False, max_steps=None):
    torch.manual_seed(seed)
    reset_memory()
    rng = np.random.default_rng(seed)
    if fraction < 1:
        idx = rng.choice(idx, int(fraction * len(idx)), replace=False)
    if not full:
        lm.model = get_peft_model(lm.model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.05,
                                                     target_modules=TARGETS[targets], task_type="CAUSAL_LM"))
    params = [p for p in lm.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    batches = math.ceil(len(idx) / batch_size)
    steps = max_steps or epochs * batches
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1 - s / steps)
    prompts = [lm.prompt(messages(t, instruction, FRAMING)) for t in texts]
    gold = torch.tensor(lm.targets[FRAMING], device=DEVICE)[torch.tensor(y, device=DEVICE)]
    log = dict(trainable=sum(p.numel() for p in params), train_size=len(idx), epochs=[])
    step, peak = 0, 0
    for epoch in range(epochs):
        lm.model.train()
        losses = []
        sync()
        start = time.time()
        for b in np.array_split(rng.permutation(idx), batches):
            logits = lm.model(**lm.encode([prompts[i] for i in b]), logits_to_keep=1, use_cache=False).logits[:, -1]
            loss = torch.nn.functional.cross_entropy(logits.float(), gold[b])
            loss.backward()
            peak = max(peak, memory())
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(loss.item())
            step += 1
            if step == steps:
                break
        sync()
        entry = dict(epoch=epoch + 1, steps=len(losses), seconds=time.time() - start, loss=np.mean(losses),
                     memory_gb=peak / 1e9)
        lm.model.eval()
        if dev is not None:
            pred = lm.option_scores([prompts[i] for i in dev], FRAMING).argmax(1)
            entry.update(accuracy=accuracy_score(y[dev], pred), macro_f1=f1_score(y[dev], pred, average="macro"))
        log["epochs"].append(entry)
        print(entry)
        if step == steps:
            break
    return log


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="+", default=list(SEARCH))
    p.add_argument("--instruction", default="task")
    p.add_argument("--resource-steps", type=int, default=60)
    args = p.parse_args()

    texts, y = isear()
    pool, dev = dev_split(y)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.configs:
        log = train(LM(MODEL), texts, y, pool, args.instruction, dev=dev, **SEARCH[name])
        rows += [dict(config=name, trainable=log["trainable"], train_size=log["train_size"], **SEARCH[name], **e)
                 for e in log["epochs"]]
        pd.DataFrame(rows).to_csv(OUT / "search.csv", index=False)
    resources = []
    for name, full, lr in [("lora", False, 2e-4), ("full", True, 1e-5)]:
        lm = LM(MODEL)
        log = train(lm, texts, y, pool, args.instruction, lr=lr, full=full, max_steps=args.resource_steps)
        e = log["epochs"][0]
        resources.append(dict(method=name, trainable=log["trainable"], seconds_per_step=e["seconds"] / e["steps"],
                              memory_gb=e["memory_gb"], weights_gb=sum(p.numel() * p.element_size()
                                                                       for p in lm.model.parameters()) / 1e9))
        del lm
    pd.DataFrame(resources).to_csv(OUT / "resources.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string())
    print(pd.DataFrame(resources).round(4).to_string())


if __name__ == "__main__":
    main()

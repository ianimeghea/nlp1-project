import json
from pathlib import Path

import baycomp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import f1_score

from part3.testsets import MASK

RES = Path("results/part3")
FIG = Path("figures/part3")
ROPE = 0.01
INK, MUTED, ACCENT, PALE = "#101318", "#5e6573", "#3047ff", "#dfe4ff"
GREY = "#a7adb8"
SETS = ["isear", "masked", "back-translation", "llm-paraphrase", "enisear", "goemotions"]
SET_NAMES = ["ISEAR", "words\nmasked", "back-\ntranslated", "LLM\nrewrite", "enISEAR", "Go-\nEmotions"]
SYSTEMS = ["tfidf-loglin", "bilstm", "probe", "zero-shot", "few-shot", "few-shot-nearest", "lora"]
NAMES = {
    "tfidf-loglin": "TF-IDF + log-linear (P1)",
    "bilstm": "BiLSTM, fastText (P2)",
    "pool-trainable": "Pool, fine-tuned GloVe (P2)",
    "probe": "Qwen features + log-linear",
    "zero-shot": "Qwen 0-shot",
    "zero-shot-calibrated": "Qwen 0-shot, calibrated",
    "few-shot": "Qwen few-shot, random",
    "few-shot-nearest": "Qwen few-shot, nearest",
    "lora": "Qwen + LoRA",
}

for f in Path("artifacts/fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({
    "font.family": ["Instrument Sans", "DejaVu Sans"], "font.size": 12, "text.color": INK,
    "axes.edgecolor": GREY, "axes.labelcolor": INK, "axes.titlesize": 13, "axes.titleweight": "normal", "axes.titlepad": 12,
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False, "savefig.dpi": 220,
    "savefig.bbox": "tight", "figure.facecolor": "white",
})
CMAP = LinearSegmentedColormap.from_list("accent", ["#ffffff", PALE, ACCENT])


def prompting():
    zero = pd.read_csv(RES / "prompting/zero.csv")
    few = pd.read_csv(RES / "prompting/few.csv")
    sampling = pd.read_csv(RES / "prompting/sampling.csv")

    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    cols = [("letter", "generate"), ("letter", "scored"), ("letter", "calibrated"), ("word", "generate"),
            ("word", "sequence"), ("word", "scored"), ("word", "calibrated")]
    labels = ["gen.", "scored", "calib.", "gen.", "full\nword", "first\ntoken", "calib."]
    instructions = list(zero.instruction.unique())
    grid = np.array([[zero[(zero.instruction == i) & (zero.framing == f) & (zero["mode"] == m)].accuracy.item()
                      for f, m in cols] for i in instructions])
    ax.imshow(grid, cmap=CMAP, vmin=0.15, vmax=grid.max(), aspect="auto")
    for (r, c), v in np.ndenumerate(grid):
        ax.text(c, r, f"{100 * v:.0f}", ha="center", va="center", color="white" if v > 0.4 else INK)
    ax.set_xticks(range(len(cols)), labels)
    ax.set_yticks(range(len(grid)), instructions)
    ax.text(1, -0.72, "options A-G, answer a letter", ha="center", color=MUTED, fontsize=11)
    ax.text(4.5, -0.72, "answer the emotion word", ha="center", color=MUTED, fontsize=11)
    ax.axvline(2.5, color="white", lw=5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG / "prompting_zero.png")
    plt.close()

    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    groups = [
        ("choice: 5 draws, k=1", few[(few.selection == "random") & (few.k == 1) & (few.seed == few.order)]),
        ("order: 5 orders, k=1", few[(few.selection == "random") & (few.k == 1) & (few.seed == 0)]),
        ("k=2 per class, 3 draws", few[(few.selection == "random") & (few.k == 2)]),
        ("k=4 per class, 3 draws", few[(few.selection == "random") & (few.k == 4)]),
        ("7 nearest texts", few[few.selection == "nearest"]),
        ("nearest per class", few[few.selection == "nearest-balanced"]),
    ]
    for j, (label, g) in enumerate(groups):
        ax.plot([g.accuracy.min(), g.accuracy.max()], [j, j], color=PALE, lw=7, solid_capstyle="round", zorder=2)
        ax.scatter(g.accuracy, [j] * len(g), color=ACCENT, s=30, alpha=0.85, zorder=3)
    base = zero[(zero.instruction == "task") & (zero.framing == "word") & (zero["mode"] == "scored")].accuracy.item()
    ax.axvline(base, color=MUTED, ls="--", lw=1)
    ax.text(base + 0.004, -0.75, "0-shot", color=MUTED, fontsize=11, va="bottom")
    ax.set_yticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylim(len(groups) - 0.5, -1)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("dev accuracy")
    plt.tight_layout()
    plt.savefig(FIG / "prompting_few.png")
    plt.close()

    fig, ax = plt.subplots(figsize=(4.4, 3.3))
    for p, color in zip([1.0, 0.9, 0.5], [ACCENT, "#8592ff", GREY]):
        g = sampling[(sampling.top_p == p) & (sampling.shots == 0)]
        ax.plot(g.temperature, g.expected_accuracy, color=color, marker="o", ms=4, label=f"top-p {p:g}")
    ax.set_xlabel("temperature")
    ax.set_ylabel("expected accuracy, 0-shot")
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(FIG / "prompting_sampling.png")
    plt.close()


def lora():
    search = pd.read_csv(RES / "finetune/search.csv")
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    sizes = search[search.config.isin(["data10", "data30", "base"]) & (search.epoch == 1)].sort_values("train_size")
    ax.plot(sizes.train_size, sizes.accuracy, color=ACCENT, marker="o")
    for _, r in sizes.iterrows():
        ax.text(r.train_size, r.accuracy + 0.006, f"{100 * r.accuracy:.1f}", ha="center", fontsize=9, color=INK)
    ax.set_xscale("log")
    ax.set_xticks(sizes.train_size, [f"{n:,}" for n in sizes.train_size])
    ax.minorticks_off()
    ax.set_xlabel("training texts (log scale)")
    ax.set_ylabel("dev accuracy")
    ax.set_title("LoRA learning curve, 1 epoch")
    plt.tight_layout()
    plt.savefig(FIG / "lora_data.png")
    plt.close()


def final_scores():
    p1 = pd.read_csv("results/main/scores.csv")
    p1 = p1[(p1.feature == "tfidf") & (p1.model == "loglin")].assign(system="tfidf-loglin")
    p2 = pd.read_csv("results/part2/final/scores.csv").rename(columns={"config": "system"})
    p2 = p2[p2.system.isin(["lstm-bi-fasttext300", "pool-trainable"])].replace({"lstm-bi-fasttext300": "bilstm"})
    p3 = pd.concat([pd.read_csv(f) for f in sorted((RES / "cv").glob("*.csv")) if f.stem != "probe-search"])
    cols = ["system", "run", "fold", "accuracy", "macro_f1"]
    return pd.concat([p1[cols], p2[cols], p3[cols]])


def comparisons(scores):
    run0 = {s: g[g.run == 0].sort_values("fold").accuracy.to_numpy() for s, g in scores.groupby("system")}
    rows = []
    for a in run0:
        for b in ["tfidf-loglin", "bilstm", "lora"]:
            if a == b:
                continue
            pa, pt, pb = baycomp.CorrelatedTTest(run0[a], run0[b], rope=ROPE, runs=1).probs()
            rows.append(dict(A=a, B=b, diff=run0[a].mean() - run0[b].mean(), p_better=pa, p_tie=pt, p_worse=pb))
    return pd.DataFrame(rows)


def final(scores):
    run0 = scores[scores.run == 0]
    order = run0.groupby("system").accuracy.mean().sort_values().index
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    for j, s in enumerate(order):
        a = run0[run0.system == s].accuracy
        llm = s not in ("tfidf-loglin", "bilstm", "pool-trainable")
        color = ACCENT if llm else GREY
        ax.scatter(a, np.full(len(a), j) + np.random.default_rng(j).uniform(-0.12, 0.12, len(a)), s=12,
                   color=color, alpha=0.45, lw=0)
        ax.plot(a.mean(), j, marker="|", ms=16, mew=2.5, color=INK if not llm else ACCENT)
        ax.text(1.02, j, f"{100 * a.mean():.1f}", va="center", ha="left", color=INK,
                transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(order)), [NAMES[s] for s in order])
    ax.set_xlabel("accuracy per fold, 10 folds shared by all systems")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG / "final.png")
    plt.close()


def robustness():
    d = load_robustness()
    paraphrases = json.load(open(RES / "paraphrases.json"))
    named = np.array([bool(MASK.search(r["text"])) for r in paraphrases])
    rows = []
    for s in SYSTEMS:
        for k in SETS:
            y, pred = d[f"y|{k}"], d[f"{s}|{k}"].argmax(1)
            rows.append(dict(system=s, set=k, accuracy=(pred == y).mean(),
                             macro_f1=f1_score(y, pred, labels=range(7), average="macro")))
        y, base = d["y|isear"], d[f"{s}|isear"].argmax(1)
        masked = d[f"{s}|masked"].argmax(1)
        rows.append(dict(system=s, set="named-subset", accuracy=(base[named] == y[named]).mean()))
        rows.append(dict(system=s, set="named-subset-masked", accuracy=(masked[named] == y[named]).mean()))
        go_y, go = d["y|goemotions"], d[f"{s}|goemotions"].argmax(1)
        five = go_y < 5
        rows.append(dict(system=s, set="goemotions-5", accuracy=(go[five] == go_y[five]).mean(),
                         macro_f1=f1_score(go_y[five], go[five], labels=range(5), average="macro")))
        for k in ["back-translation", "llm-paraphrase"]:
            other = d[f"{s}|{k}"].argmax(1)
            rows.append(dict(system=s, set=f"consistency-{k}", accuracy=(other == base).mean()))
    table = pd.DataFrame(rows)

    grid = np.array([[table[(table.system == s) & (table.set == k)].macro_f1.item() for k in SETS] for s in SYSTEMS])
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    ax.imshow(grid, cmap=CMAP, vmin=0.2, vmax=grid.max(), aspect="auto")
    for (r, c), v in np.ndenumerate(grid):
        ax.text(c, r, f"{100 * v:.0f}", ha="center", va="center", color="white" if v > 0.55 else INK)
    ax.set_xticks(range(len(SETS)), SET_NAMES)
    ax.set_yticks(range(len(SYSTEMS)), [NAMES[s] for s in SYSTEMS])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.axvline(0.5, color="white", lw=5)
    ax.axvline(3.5, color="white", lw=5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG / "robustness.png")
    plt.close()
    return table


def load_robustness():
    d = {}
    for s in SYSTEMS:
        z = np.load(RES / f"robustness/{s}.npz")
        d.update({k: z[k] for k in z.files if k.startswith("y|")})
        d.update({f"{s}|{k}": z[k] for k in z.files if not k.startswith("y|") and k != "seconds"})
        d[f"{s}|seconds"] = float(z["seconds"])
    return d


def risk_coverage(probs, y):
    order = np.argsort(-probs.max(1))
    correct = (probs.argmax(1) == y)[order]
    return np.arange(1, len(y) + 1) / len(y), np.cumsum(correct) / np.arange(1, len(y) + 1)


def ece(probs, y, bins=10):
    conf, correct = probs.max(1), probs.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    return sum(abs(correct[m].mean() - conf[m].mean()) * m.mean()
               for lo, hi in zip(edges[:-1], edges[1:]) if (m := (conf > lo) & (conf <= hi)).any())


def selective():
    d = load_robustness()
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=True)
    for ax, k, title in zip(axes, ["isear", "enisear"], ["ISEAR (in-domain)", "enISEAR (shifted)"]):
        y = d[f"y|{k}"]
        for s, color in [("lora", ACCENT), ("zero-shot", "#7d8cff"), ("bilstm", GREY), ("tfidf-loglin", INK)]:
            probs = d[f"{s}|{k}"]
            cov, acc = risk_coverage(probs, y)
            keep = cov >= 0.05
            ax.plot(cov[keep], acc[keep], color=color, lw=2, label=NAMES[s])
            rows.append(dict(system=s, set=k, ece=ece(probs, y), aurc=float(np.mean(1 - acc)),
                             acc_full=acc[-1], acc_at_50=acc[len(y) // 2 - 1], acc_at_80=acc[int(0.8 * len(y)) - 1]))
        ax.set_xlabel("share of texts answered, most confident first")
        ax.set_title(title)
        ax.set_xlim(1.0, 0.0)
        ax.set_ylim(0.2, 1.01)
    axes[0].set_ylabel("accuracy on answered texts")
    axes[0].legend(fontsize=10, loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG / "selective.png")
    plt.close()

    views = np.stack([d[f"lora|{k}"].argmax(1) for k in ["isear", "back-translation", "llm-paraphrase"]])
    y = d["y|isear"]
    agree = (views == views[0]).all(0)
    probs = d["lora|isear"]
    conf_cut = np.sort(probs.max(1))[::-1][agree.sum() - 1]
    top = probs.max(1) >= conf_cut
    rows.append(dict(system="lora", set="isear", rule="paraphrase agreement", coverage=agree.mean(),
                     accuracy=(views[0][agree] == y[agree]).mean()))
    rows.append(dict(system="lora", set="isear", rule="max probability, same coverage", coverage=top.mean(),
                     accuracy=(probs.argmax(1)[top] == y[top]).mean()))
    return pd.DataFrame(rows)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    prompting()
    lora()
    scores = final_scores()
    final(scores)
    summary = scores[scores.run == 0].groupby("system")[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(4)
    comp = comparisons(scores)
    rob = robustness()
    sel = selective()
    print(summary.to_string())
    print(comp.round(3).to_string())
    print(rob.round(3).to_string())
    print(sel.round(3).to_string())
    summary.to_csv(RES / "final_summary.csv")
    comp.to_csv(RES / "comparisons.csv", index=False)
    rob.to_csv(RES / "robustness.csv", index=False)
    sel.to_csv(RES / "selective.csv", index=False)


if __name__ == "__main__":
    main()

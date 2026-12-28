#!/usr/bin/env python3
"""Generate the rag-augmentation experiment figures from blog/results/rag_experiment.json.

    python blog/make_rag_experiment_figures.py

Writes into blog/assets/:
  rag_experiment_summary.png          grouped bars: rag recall + chat precision, 3 models x 2 eval sources
  confusion_augmented_msmarco.png     augmented model, in-distribution (MS MARCO) rag
  confusion_augmented_hotpotqa.png    augmented model, out-of-distribution (HotpotQA) rag
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = json.load(open(os.path.join(HERE, "results", "rag_experiment.json")))
ASSETS = os.path.join(HERE, "assets")

MODELS = ["released", "synthetic_only", "augmented"]
MODEL_LABELS = ["released\n(recalibrated)", "fine-tuned\n(synthetic only)", "fine-tuned\n(+ real)"]
SOURCES = ["msmarco", "hotpotqa"]
SOURCE_LABELS = ["MS MARCO (in-dist)", "HotpotQA (OOD)"]
SRC_COLORS = ["#4C78A8", "#F58518"]


def _grouped(ax, metric, title):
    x = np.arange(len(MODELS))
    w = 0.38
    for si, src in enumerate(SOURCES):
        vals = [DATA[metric][src][m] for m in MODELS]
        bars = ax.bar(x + (si - 0.5) * w, vals, w, label=SOURCE_LABELS[si], color=SRC_COLORS[si])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_LABELS, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel(title)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)


def summary():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    _grouped(a1, "rag_recall", "rag recall")
    _grouped(a2, "chat_precision", "chat precision")
    a2.legend(loc="lower right", fontsize=9)
    fig.suptitle("Real-data augmentation fixes the rag/chat boundary (and generalizes to a new rag dataset)",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(ASSETS, "rag_experiment_summary.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)


def confusion(src, fname):
    labels = DATA["confusion_labels"]
    m = np.array(DATA["confusion_augmented"][src])
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.imshow(m, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("gold")
    ax.set_title(f"workload: fine-tuned (+ real)\nrag eval = {src}")
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = m[i, j]
            ax.text(j, i, str(v), ha="center", va="center",
                    color="white" if v > 50 else "black", fontsize=11)
    fig.tight_layout()
    out = os.path.join(ASSETS, fname)
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    os.makedirs(ASSETS, exist_ok=True)
    summary()
    confusion("msmarco", "confusion_augmented_msmarco.png")
    confusion("hotpotqa", "confusion_augmented_hotpotqa.png")

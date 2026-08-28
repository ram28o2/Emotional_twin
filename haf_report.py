# -*- coding: utf-8 -*-
"""Reporting helpers: Table 1 reproduction, Fig. 3-6 histograms, attention plots."""

import json

import numpy as np
import pandas as pd
import torch

# Reported numbers of Table 1 in the paper (accuracy / weighted F1, %).
PAPER_TABLE1 = {
    "Cross Attention model":               dict(MOSI=(71.9, 69.8), MOSEI=(66.1, 66.4)),
    "Cross-Attention-Refined Audio":       dict(MOSI=(73.4, 70.9), MOSEI=(65.8, 65.9)),
    "Cross-Attention-Refined Image":       dict(MOSI=(78.6, 77.9), MOSEI=(74.2, 75.1)),
    "Hierarchical Attention Fusion (HAF)": dict(MOSI=(80.3, 79.6), MOSEI=(76.8, 77.4)),
}


def results_table(results, dataset):
    """results: output of haf_lib.run_experiment -> tidy DataFrame vs. the paper."""
    rows = []
    for name, agg in results.items():
        acc_m, acc_s = agg["accuracy"]
        f1_m, f1_s = agg["f1"]
        ref = PAPER_TABLE1.get(name, {}).get(dataset)
        rows.append({
            "Model": name,
            "Acc (ours)": round(acc_m, 2),
            "Acc std": round(acc_s, 2),
            "F1 (ours)": round(f1_m, 2),
            "F1 std": round(f1_s, 2),
            "Acc (paper)": ref[0] if ref else np.nan,
            "F1 (paper)": ref[1] if ref else np.nan,
            "Params (M)": round(agg["params_M"], 2),
            "s/epoch": round(agg["sec_per_epoch"], 1),
        })
    df = pd.DataFrame(rows)
    df["Acc delta"] = (df["Acc (ours)"] - df["Acc (paper)"]).round(2)
    df["F1 delta"] = (df["F1 (ours)"] - df["F1 (paper)"]).round(2)
    return df


def plot_table1(df, dataset, save_prefix=None):
    """Reproduces Fig. 3-6: grouped accuracy / F1 histograms, ours vs. paper."""
    import matplotlib.pyplot as plt

    sub = df.dropna(subset=["Acc (paper)"]).reset_index(drop=True)
    short = {
        "Cross Attention model": "CA model",
        "Cross-Attention-Refined Audio": "CA-Refined\nAudio",
        "Cross-Attention-Refined Image": "CA-Refined\nImage",
        "Hierarchical Attention Fusion (HAF)": "HAF",
    }
    labels = [short.get(m, m) for m in sub["Model"]]
    x = np.arange(len(sub))
    w = 0.38

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, metric in zip(axes, ("Acc", "F1")):
        ax.bar(x - w / 2, sub[metric + " (paper)"], w, label="paper", color="#9aa5b1")
        ax.bar(x + w / 2, sub[metric + " (ours)"], w,
               yerr=sub[metric.replace("Acc", "Acc").replace("F1", "F1") + " std"],
               capsize=3, label="reproduced", color="#2f6f9f")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel(metric + " (%)")
        ax.set_title("%s %s" % (dataset, "Accuracy" if metric == "Acc" else "F1-score"))
        lo = min(sub[metric + " (paper)"].min(), sub[metric + " (ours)"].min())
        hi = max(sub[metric + " (paper)"].max(), sub[metric + " (ours)"].max())
        ax.set_ylim(max(0, lo - 8), hi + 5)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=9)
    fig.suptitle("Table 1 / Fig. 3-6 reproduction - %s" % dataset, y=1.02)
    fig.tight_layout()
    if save_prefix:
        fig.savefig("%s_table1.png" % save_prefix, dpi=150, bbox_inches="tight")
    return fig


@torch.no_grad()
def confusion_and_attention(model, ds, device, split="test", batch_size=64):
    """Confusion matrix plus mean modality (alpha) and level (beta) attention weights."""
    from sklearn.metrics import confusion_matrix

    model.eval()
    loader = ds.loader(split, batch_size)
    preds, trues, alphas, betas = [], [], [], []
    for text, audio, vision, bert, mask, keep, y in loader:
        logits, alpha, beta = model(text.to(device), audio.to(device), vision.to(device),
                                    bert.to(device), mask.to(device), keep.to(device),
                                    return_attn=True)
        preds.append(logits.argmax(-1).cpu().numpy())
        trues.append(y.numpy())
        alphas.append(alpha.cpu().numpy())      # (B, L, M)
        betas.append(beta.cpu().numpy())        # (B, L)
    cm = confusion_matrix(np.concatenate(trues), np.concatenate(preds))
    return cm, np.concatenate(alphas).mean(0), np.concatenate(betas).mean(0)


def plot_diagnostics(cm, alpha, beta, class_names, save_prefix=None):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    ax = axes[0]
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, "%d\n%.0f%%" % (cm[i, j], 100 * cmn[i, j]), ha="center",
                    va="center", fontsize=9,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("HAF confusion matrix")
    fig.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[1]
    mods = ["text", "audio", "vision"]
    levels = ["L%d" % (i + 1) for i in range(alpha.shape[0])]
    bottom = np.zeros(alpha.shape[0])
    for m in range(alpha.shape[1]):
        ax.bar(levels, alpha[:, m], bottom=bottom, label=mods[m])
        bottom += alpha[:, m]
    ax.set_ylabel(r"mean $\alpha_m^{(l)}$")
    ax.set_title("eq. (2) modality attention per level")
    ax.legend(fontsize=9)

    ax = axes[2]
    ax.bar(levels, beta, color="#2f6f9f")
    ax.set_ylabel(r"mean $\beta_l$")
    ax.set_title("eq. (3) hierarchical level attention")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    if save_prefix:
        fig.savefig("%s_diagnostics.png" % save_prefix, dpi=150, bbox_inches="tight")
    return fig


def save_results(results, df, dataset, prefix):
    df.to_csv("%s_table1.csv" % prefix, index=False)
    payload = {k: {kk: vv for kk, vv in v.items()} for k, v in results.items()}
    with open("%s_results.json" % prefix, "w", encoding="utf-8") as fh:
        json.dump({"dataset": dataset, "results": payload}, fh, indent=2)
    return "%s_table1.csv" % prefix, "%s_results.json" % prefix


def estimate_runtime(sec_per_epoch_by_model, epochs, seeds, extra_frac=0.25):
    """Wall-clock estimate for a full experiment sweep, in minutes."""
    total = sum(sec_per_epoch_by_model.values()) * epochs * seeds
    total *= (1.0 + extra_frac)      # validation passes, checkpointing, warm-up
    return total / 60.0
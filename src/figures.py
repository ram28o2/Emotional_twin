"""
Figures: the paper's, and ours.

Reproduces the base paper's plots (confusion matrices, per-class PRF, learning
curve) and adds the ones that carry this project's contribution -- the split
protocol comparison, the raw-vs-normalized A/B, and the landmark ablation.

    python src/figures.py --results results --data ravdess
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent))

sns.set_theme(style="whitegrid", context="paper")
PALETTE = {"random": "#c44e52", "clip": "#dd8452", "subject": "#4c72b0", "session": "#4c72b0"}


def _load(results: Path, data: str, variant: str) -> dict | None:
    path = results / f"{data}_{variant}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def fig_protocols(res: dict, out: Path) -> None:
    """
    THE headline figure: the same models under the paper's split and under
    honest ones. The bar heights are the paper's claim; the gap is the finding.
    """
    protocols = [p for p in ("random", "clip", "subject", "session") if p in res]
    models = list(res["random"].keys())

    x = np.arange(len(models))
    width = 0.8 / len(protocols)
    fig, ax = plt.subplots(figsize=(11, 5))

    for i, proto in enumerate(protocols):
        vals = [res[proto][m]["accuracy"] for m in models]
        errs = [res[proto][m].get("accuracy_std", 0.0) for m in models]
        ax.bar(x + i * width - 0.4 + width / 2, vals, width, yerr=errs, capsize=3,
               label=f"{proto} split", color=PALETTE.get(proto, "#937860"))

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.05)
    ax.axhline(1 / len(res["classes"]), ls="--", c="grey", lw=1,
               label=f"chance ({1/len(res['classes']):.2f})")
    ax.set_title(f"Accuracy collapses once leakage is removed ({res['dataset']}, {res['variant']})")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"protocols_{res['dataset']}_{res['variant']}.png", dpi=180)
    plt.close(fig)


def fig_confusion(res: dict, out: Path) -> None:
    """Confusion matrix for GB under the honest protocol (cf. the paper's Fig. 4)."""
    honest = "subject" if "subject" in res else "session"
    pooled = res.get(honest, {}).get("GradientBoosting", {}).get("_pooled")
    if not pooled:
        return

    from sklearn.metrics import confusion_matrix
    labels = res["classes"]
    cm = confusion_matrix(pooled["y_true"], pooled["y_pred"], labels=labels)
    cmn = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    sns.heatmap(cmn, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                xticklabels=labels, yticklabels=labels, ax=ax, cbar_kws={"label": "row-normalised"})
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Gradient Boosting, {honest}-independent split")
    fig.tight_layout()
    fig.savefig(out / f"confusion_{res['dataset']}_{res['variant']}.png", dpi=180)
    plt.close(fig)


def fig_normalization(results: Path, data: str, out: Path) -> None:
    """Raw image coordinates vs our body-centred frame, under the honest split."""
    raw, norm = _load(results, data, "raw"), _load(results, data, "norm")
    if not (raw and norm):
        print("  (need both raw and norm results for the normalization figure)")
        return

    honest = "subject" if "subject" in norm else "session"
    models = list(norm[honest].keys())
    x = np.arange(len(models))

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - 0.2, [raw[honest][m]["accuracy"] for m in models], 0.4,
           yerr=[raw[honest][m].get("accuracy_std", 0) for m in models], capsize=3,
           label="raw image coordinates (paper)", color="#c44e52")
    ax.bar(x + 0.2, [norm[honest][m]["accuracy"] for m in models], 0.4,
           yerr=[norm[honest][m].get("accuracy_std", 0) for m in models], capsize=3,
           label="body-centred normalisation (ours)", color="#4c72b0")

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylabel("accuracy")
    ax.set_title(f"Effect of landmark normalisation ({honest}-independent split)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"normalization_{data}.png", dpi=180)
    plt.close(fig)


def fig_ablation(res: dict, out: Path) -> None:
    """Which of the 1662 features actually carry the signal?"""
    if "ablation_grouped" not in res:
        return
    groups = list(res["ablation_grouped"].keys())
    rand = [res["ablation_random"][g]["GradientBoosting"]["accuracy"] for g in groups]
    hon = [res["ablation_grouped"][g]["GradientBoosting"]["accuracy"] for g in groups]

    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - 0.2, rand, 0.4, label="random split", color="#c44e52")
    ax.bar(x + 0.2, hon, 0.4, label="honest split", color="#4c72b0")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("accuracy")
    ax.set_title("Landmark-group ablation (Gradient Boosting)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"ablation_{res['dataset']}_{res['variant']}.png", dpi=180)
    plt.close(fig)


def fig_twin(twin_json: Path, out: Path) -> None:
    """Twin trajectory plus the what-if projections branching off the end."""
    if not twin_json.exists():
        return
    tw = json.loads(twin_json.read_text(encoding="utf-8"))
    traj = tw["trajectory"]
    if not traj:
        return

    t = [p["t"] for p in traj]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))

    ax1.plot(t, [p["valence"] for p in traj], label="valence", color="#4c72b0")
    ax1.plot(t, [p["arousal"] for p in traj], label="arousal", color="#dd8452")
    ax1.axhline(0, c="grey", lw=0.8)
    ax1.set_xlabel("time (s)")
    ax1.set_ylabel("affect")
    ax1.set_ylim(-1, 1)
    ax1.set_title(f"Twin state over session -- {tw['patient_id']}")
    ax1.legend()

    ax2.scatter([p["valence"] for p in traj], [p["arousal"] for p in traj],
                c=t, cmap="viridis", s=9, alpha=0.7)
    ax2.axhline(0, c="grey", lw=0.8)
    ax2.axvline(0, c="grey", lw=0.8)
    ax2.set_xlim(-1, 1)
    ax2.set_ylim(-1, 1)
    ax2.set_xlabel("valence")
    ax2.set_ylabel("arousal")
    ax2.set_title("Circumplex trajectory (colour = time)")

    fig.tight_layout()
    fig.savefig(out / "twin_trajectory.png", dpi=180)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--data", choices=["ravdess", "own"], default="ravdess")
    ap.add_argument("--variant", default="norm")
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    res = _load(args.results, args.data, args.variant)
    if res is None:
        print(f"No results for {args.data}/{args.variant}. Run train.py first.")
        return 1

    fig_protocols(res, args.out)
    fig_confusion(res, args.out)
    fig_ablation(res, args.out)
    fig_normalization(args.results, args.data, args.out)
    for tj in sorted(args.results.glob("twin_*.json")):
        fig_twin(tj, args.out)

    for p in sorted(args.out.glob("*.png")):
        print("  wrote", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

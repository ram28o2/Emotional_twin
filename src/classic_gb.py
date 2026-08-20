"""
Fit the paper's literal GradientBoostingClassifier on the random split.

Everywhere else this project substitutes HistGradientBoostingClassifier, because
classic GB needs roughly half an hour per fit at 1,662 features on this hardware
-- about 10.7 hours for a 12-fold leave-one-subject-out, which is not runnable.
That substitution is disclosed, but it leaves one opening: a reader can ask
whether the reproduction of the paper's headline number depends on it.

This closes that opening. One fit, the paper's exact estimator, on the exact
split train.py used (same seed, same test fraction, same stratification), so the
two numbers are directly comparable. It is deliberately confined to the random
protocol -- running classic GB across the LOSO folds is the 10.7-hour job, and
the honest number is already established.

    python src/classic_gb.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import data as D

RANDOM_STATE = 42  # must match train.py for the splits to line up


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="norm")
    ap.add_argument("--folder", type=Path, default=Path("data/ravdess"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--subsample", type=int, default=2)
    ap.add_argument("--n-estimators", type=int, default=100)
    args = ap.parse_args()

    df = D.load_ravdess(args.folder, args.variant)
    if args.subsample > 1:
        df = df.iloc[::args.subsample].reset_index(drop=True)
    X, y, _ = D.xy(df)
    print(f"{len(df):,} frames, {X.shape[1]} features, {len(set(y))} classes", flush=True)

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y)
    print(f"train {Xtr.shape[0]:,} / test {Xte.shape[0]:,}", flush=True)

    model = make_pipeline(StandardScaler(), GradientBoostingClassifier(
        n_estimators=args.n_estimators, max_depth=3, random_state=RANDOM_STATE))

    print(f"\nfitting GradientBoostingClassifier(n_estimators={args.n_estimators}, "
          f"max_depth=3) -- expect ~30 min", flush=True)
    t0 = time.time()
    model.fit(Xtr, ytr)
    fit_s = time.time() - t0

    pred = model.predict(Xte)
    acc = float(accuracy_score(yte, pred))
    f1m = float(f1_score(yte, pred, average="macro", zero_division=0))
    f1w = float(f1_score(yte, pred, average="weighted", zero_division=0))

    print(f"\nfit time        : {fit_s/60:.1f} min")
    print(f"accuracy        : {acc:.4f}")
    print(f"f1 (macro)      : {f1m:.4f}")
    print(f"f1 (weighted)   : {f1w:.4f}")

    path = args.results / f"ravdess_{args.variant}.json"
    results = json.loads(path.read_text(encoding="utf-8"))
    hist = results["random"]["GradientBoosting"]["accuracy"]
    results["random_classic_gb"] = {
        "GradientBoosting_classic": {
            "accuracy": acc, "f1_macro": f1m, "f1_weighted": f1w,
            "fit_seconds": round(fit_s, 1),
            "n_estimators": args.n_estimators,
            "estimator": "sklearn.ensemble.GradientBoostingClassifier",
            "note": "The paper's literal estimator, random 70:30 split only. "
                    "Same seed and split as the HistGradientBoosting run.",
        },
        "hist_gb_same_split": hist,
        "delta_vs_hist": round(acc - hist, 4),
    }
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\nHistGradientBoosting, same split : {hist:.4f}")
    print(f"classic GradientBoosting         : {acc:.4f}  ({acc-hist:+.4f})")
    print(f"\nPatched {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

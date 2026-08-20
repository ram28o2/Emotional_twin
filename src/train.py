"""
The replication and the correction, side by side.

Three split protocols, run over the same data and the same eight classifiers:

  random  the base paper's protocol -- shuffle all frames, take 70:30. Adjacent
          video frames are near-identical, so nearly every test frame has its
          own neighbour sitting in the training set. This is what produces the
          paper's 99-100% and F1 = 1.00.

  clip    hold out whole clips. Kills frame-level leakage but keeps the same
          people on both sides, isolating how much of the 99% was duplicate
          frames rather than recognition.

  subject leave-one-subject-out. The only protocol that answers the question the
          paper claims to answer: does this work on a person it has never seen?

Reporting all three is the contribution. The gap between them is the finding.

    python src/train.py --data ravdess --variant norm
    python src/train.py --data ravdess --variant raw     # normalization A/B
    python src/train.py --data own --variant norm        # session-held-out
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import (GradientBoostingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).parent))
import data as D

RANDOM_STATE = 42


def model_zoo() -> dict:
    """The eight classifiers the paper compares, each behind a StandardScaler."""
    return {
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, n_jobs=-1)),
        "RidgeClassifier": make_pipeline(StandardScaler(), RidgeClassifier()),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
        "GaussianNB": make_pipeline(StandardScaler(), GaussianNB()),
        "DecisionTree": make_pipeline(StandardScaler(), DecisionTreeClassifier(random_state=RANDOM_STATE)),
        "RandomForest": make_pipeline(StandardScaler(), RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)),
        "SVC": make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=False)),
        # The paper's winner.
        #
        # SUBSTITUTION, STATED OPENLY: this is HistGradientBoosting, not sklearn's
        # classic GradientBoostingClassifier. Same algorithm family; the splits
        # are found on binned histograms (the LightGBM approach) instead of on
        # raw sorted features. Measured on this machine, classic GB needs ~54 min
        # for a single fit on 1662 features, i.e. ~10.7 h for a 12-fold LOSO --
        # not runnable. HistGB does the same 12 folds in ~48 min.
        # `--classic-gb` additionally fits the paper's exact estimator on the
        # random split alone, to confirm it reproduces the reported ~99%.
        "GradientBoosting": make_pipeline(StandardScaler(), HistGradientBoostingClassifier(
            max_iter=100, random_state=RANDOM_STATE)),
    }


def classic_gb():
    """The paper's literal estimator. One fit only -- see the note above."""
    return make_pipeline(StandardScaler(), GradientBoostingClassifier(
        n_estimators=100, max_depth=3, random_state=RANDOM_STATE))


def _score(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def run_random(X, y, groups, models: dict) -> dict:
    """The paper's protocol: 70:30 over shuffled frames, ignoring who/what clip."""
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y)
    out = {}
    for name, model in models.items():
        t0 = time.time()
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        out[name] = _score(yte, pred) | {"fit_seconds": round(time.time() - t0, 2)}
        print(f"    {name:20s} acc={out[name]['accuracy']:.4f}  f1={out[name]['f1_macro']:.4f}"
              f"  ({out[name]['fit_seconds']}s)", flush=True)
    return out


def run_grouped(X, y, groups, models: dict, max_folds: int | None = None,
                n_splits: int | None = None) -> dict:
    """
    Group-held-out evaluation. Group is the actor (subject-independent), the clip
    (clip-independent), or the session.

    With few groups (8 actors) leave-one-group-out is right: each fold holds out a
    whole person. With many groups (~480 clips) it is not -- each fold would hold
    out one clip of ~13 frames, giving test sets too small to estimate anything
    stably. Pass `n_splits` there to get GroupKFold instead, so each fold holds
    out a fifth of the clips while still never splitting a clip across the divide.
    """
    if n_splits:
        folds = list(GroupKFold(n_splits=n_splits).split(X, y, groups))
    else:
        folds = list(LeaveOneGroupOut().split(X, y, groups))
    if max_folds:
        folds = folds[:max_folds]

    out = {}
    for name, model in models.items():
        accs, f1s, preds, trues = [], [], [], []
        t0 = time.time()
        for tr, te in folds:
            # A held-out group may not contain every class; macro-F1 handles the
            # absent ones via zero_division rather than erroring out.
            model.fit(X[tr], y[tr])
            p = model.predict(X[te])
            accs.append(accuracy_score(y[te], p))
            f1s.append(f1_score(y[te], p, average="macro", zero_division=0))
            preds.append(p)
            trues.append(y[te])

        out[name] = {
            "accuracy": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs)),
            "f1_macro": float(np.mean(f1s)),
            "f1_macro_std": float(np.std(f1s)),
            "n_folds": len(folds),
            "fit_seconds": round(time.time() - t0, 2),
            "per_fold_accuracy": [float(a) for a in accs],
        }
        print(f"    {name:20s} acc={out[name]['accuracy']:.4f}±{out[name]['accuracy_std']:.3f}"
              f"  f1={out[name]['f1_macro']:.4f}  ({out[name]['fit_seconds']}s)", flush=True)

        # Keep the pooled predictions of the paper's winner for the figures.
        if name == "GradientBoosting":
            out[name]["_pooled"] = {
                "y_true": np.concatenate(trues).tolist(),
                "y_pred": np.concatenate(preds).tolist(),
            }
    return out


def ablation(df, models: dict, protocol: str, max_folds: int = 4) -> dict:
    """
    Which landmark groups actually carry the signal?

    1662 features for a few thousand frames is a poor ratio, and the paper never
    checks whether the 1404 face columns are doing all the work. Only GB is run
    here, and grouped folds are capped -- eight models by four groups by N folds
    is the one combination that does not fit in any sane budget.
    """
    gb = {"GradientBoosting": models["GradientBoosting"]}
    out = {}
    for groups_sel in (["pose"], ["face"], ["hands"], ["pose", "face", "hands"]):
        key = "+".join(groups_sel)
        X, y, g = D.xy(df, groups=groups_sel)
        print(f"  ablation [{key}] {X.shape[1]} features", flush=True)
        out[key] = (run_random(X, y, g, gb) if protocol == "random"
                    else run_grouped(X, y, g, gb, max_folds=max_folds))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["ravdess", "own"], required=True)
    ap.add_argument("--variant", choices=["raw", "norm"], default="norm")
    ap.add_argument("--folder", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--max-folds", type=int, default=None,
                    help="cap LOSO folds to save time (default: all)")
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--save-model", action="store_true",
                    help="refit GB on all data and save it for realtime.py")
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--subsample", type=int, default=1,
                    help="keep every Nth frame to cut runtime linearly")
    ap.add_argument("--ablation-folds", type=int, default=4)
    ap.add_argument("--clip-folds", type=int, default=6)
    ap.add_argument("--skip-clip", action="store_true",
                    help="skip the clip protocol (the raw A/B only needs random vs subject)")
    ap.add_argument("--classic-gb", action="store_true",
                    help="also fit the paper's literal GradientBoostingClassifier "
                         "on the random split (slow: ~1h)")
    args = ap.parse_args()

    folder = args.folder or Path("data") / args.data
    df = (D.load_ravdess(folder, args.variant) if args.data == "ravdess"
          else D.load_own(folder, args.variant))

    if args.subsample > 1:
        # Retained frames are already 3 apart in the source video and remain
        # highly correlated, so thinning further costs little information and
        # buys back a linear factor of runtime on every fold.
        before = len(df)
        df = df.iloc[::args.subsample].reset_index(drop=True)
        print(f"subsampled every {args.subsample}th frame: {before:,} -> {len(df):,}")

    print(f"\n=== {args.data} / {args.variant} ===")
    print(D.summarise(df), "\n")

    models = model_zoo()
    results = {"dataset": args.data, "variant": args.variant,
               "n_frames": len(df), "classes": sorted(df["label"].unique().tolist())}

    print("[1/3] RANDOM 70:30 split -- reproduces the paper's protocol")
    X, y, g = D.xy(df)
    results["random"] = run_random(X, y, g, models)

    if args.classic_gb:
        print("\n[+] paper's literal GradientBoostingClassifier, random split only")
        results["random_classic_gb"] = run_random(X, y, g, {"GradientBoosting_classic": classic_gb()})

    if args.data == "ravdess":
        if not args.skip_clip:
            print("\n[2/3] CLIP-independent split -- removes frame-level leakage")
            clip_groups = df["clip"].to_numpy()
            # GroupKFold, not LOGO: ~480 clips would otherwise mean 480 folds of
            # ~13 test frames each. See run_grouped's docstring.
            results["clip"] = run_grouped(X, y, clip_groups, models, n_splits=args.clip_folds)

        print("\n[3/3] SUBJECT-independent split (LOSO) -- the honest number")
        results["subject"] = run_grouped(X, y, g, models, max_folds=args.max_folds)
    else:
        print("\n[2/2] SESSION-independent split -- the honest number for n=1")
        results["session"] = run_grouped(X, y, g, models, max_folds=args.max_folds)

    if not args.skip_ablation:
        print("\n[+] Landmark-group ablation")
        protocol = "subject" if args.data == "ravdess" else "session"
        results["ablation_random"] = ablation(df, models, "random")
        results["ablation_grouped"] = ablation(df, models, protocol, max_folds=args.ablation_folds)

    if args.save_model:
        # Refit the paper's winner on everything for the live demo. Deliberately
        # separate from the evaluation above -- this model has seen all the data
        # and must never be quoted for accuracy.
        import joblib
        final = model_zoo()["GradientBoosting"]
        final.fit(X, y)
        args.models.mkdir(parents=True, exist_ok=True)
        bundle = args.models / f"gb_{args.data}_{args.variant}.joblib"
        joblib.dump({"model": final, "variant": args.variant,
                     "classes": sorted(set(y.tolist())), "dataset": args.data}, bundle)
        print(f"\nSaved deployable model -> {bundle}")

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.data}_{args.variant}.json"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\nSaved {path}")
    hon = "subject" if args.data == "ravdess" else "session"
    print(f"\n  paper protocol (random) : {results['random']['GradientBoosting']['accuracy']:.4f}")
    print(f"  honest protocol ({hon:7s}): {results[hon]['GradientBoosting']['accuracy']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

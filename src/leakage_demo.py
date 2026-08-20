"""
A controlled demonstration that the paper's protocol manufactures accuracy.

The argument so far has been empirical: on RAVDESS, the paper's random 70:30
split scores 0.97 and a subject-held-out split scores 0.38. A sceptic can still
reply that the gap merely shows the task is hard across people.

This closes that door. We synthesise data in which the label is *statistically
independent of every feature* -- there is no emotion signal to find, by
construction. The only structure is what real video has:

  * each subject has a fixed identity signature (body proportions, framing)
  * each clip adds a small constant offset (pose, lighting for that take)
  * successive frames within a clip differ only by sensor noise

Labels are drawn at random per clip and have nothing to do with the features.
Any classifier scoring above chance here is reading duplicates, not emotion.

Run the paper's protocol on it and it reports near-perfect accuracy on noise.

    python src/leakage_demo.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 0
N_SUBJECTS = 8
N_CLASSES = 8
CLIPS_PER_SUBJECT = 40
FRAMES_PER_CLIP = 25
DIM = 300

IDENTITY_SD = 1.00   # how strongly a person's build/framing marks their frames
CLIP_SD = 0.50       # per-take variation (pose, lighting)
FRAME_SD = 0.05      # sensor noise between successive frames -> near-duplicates


def synthesise(rng: np.random.Generator):
    """
    Returns X, y, subject, clip.

    y is drawn independently of X. Mutual information between them is zero by
    construction, so the Bayes-optimal accuracy for any honest evaluation is
    exactly chance, 1/N_CLASSES.
    """
    identity = rng.normal(0, IDENTITY_SD, size=(N_SUBJECTS, DIM))

    X, y, subj, clip = [], [], [], []
    for s in range(N_SUBJECTS):
        for c in range(CLIPS_PER_SUBJECT):
            offset = rng.normal(0, CLIP_SD, size=DIM)
            base = identity[s] + offset
            # Frames within a take differ only by sensor noise -- this is the
            # property the paper's random split destroys.
            frames = base + rng.normal(0, FRAME_SD, size=(FRAMES_PER_CLIP, DIM))
            label = rng.integers(0, N_CLASSES)   # <- independent of `frames`

            X.append(frames)
            y.append(np.full(FRAMES_PER_CLIP, label))
            subj.append(np.full(FRAMES_PER_CLIP, s))
            clip.append(np.full(FRAMES_PER_CLIP, s * CLIPS_PER_SUBJECT + c))

    return (np.vstack(X), np.concatenate(y),
            np.concatenate(subj), np.concatenate(clip))


def models():
    return {
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(5, n_jobs=-1)),
        "RandomForest": make_pipeline(StandardScaler(),
                                      RandomForestClassifier(200, random_state=SEED, n_jobs=-1)),
        "SVC": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
        "LogisticRegression": make_pipeline(StandardScaler(),
                                            LogisticRegression(max_iter=1000, n_jobs=-1)),
    }


def main() -> int:
    rng = np.random.default_rng(SEED)
    X, y, subj, clip = synthesise(rng)
    chance = 1.0 / N_CLASSES

    print(f"Synthetic corpus: {len(X):,} frames, {N_SUBJECTS} subjects, "
          f"{CLIPS_PER_SUBJECT * N_SUBJECTS} clips, {N_CLASSES} classes, {DIM} features")
    print("Labels are drawn independently of the features: there is NO signal.")
    print(f"Any honest evaluation must score at chance = {chance:.3f}\n")

    rows = {}
    print(f"{'model':<20}{'random 70:30':>14}{'clip held out':>16}{'subject held out':>18}")
    print("-" * 68)

    for name, model in models().items():
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.30, random_state=SEED, stratify=y)
        model.fit(Xtr, ytr)
        a_rand = accuracy_score(yte, model.predict(Xte))

        a_clip = np.mean([
            accuracy_score(y[te], model.fit(X[tr], y[tr]).predict(X[te]))
            for tr, te in GroupKFold(n_splits=5).split(X, y, clip)
        ])
        a_subj = np.mean([
            accuracy_score(y[te], model.fit(X[tr], y[tr]).predict(X[te]))
            for tr, te in GroupKFold(n_splits=N_SUBJECTS).split(X, y, subj)
        ])

        rows[name] = {"random": float(a_rand), "clip": float(a_clip), "subject": float(a_subj)}
        print(f"{name:<20}{a_rand:>14.4f}{a_clip:>16.4f}{a_subj:>18.4f}")

    print("-" * 68)
    print(f"{'chance':<20}{chance:>14.3f}{chance:>16.3f}{chance:>18.3f}")

    best = max(rows.values(), key=lambda r: r["random"])["random"]
    print(f"\nThe paper's protocol reports up to {best:.1%} accuracy on data")
    print("that contains no emotion information whatsoever.")

    out = Path("results/leakage_demo.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "config": {
            "subjects": N_SUBJECTS, "classes": N_CLASSES,
            "clips_per_subject": CLIPS_PER_SUBJECT, "frames_per_clip": FRAMES_PER_CLIP,
            "dim": DIM, "identity_sd": IDENTITY_SD, "clip_sd": CLIP_SD, "frame_sd": FRAME_SD,
            "seed": SEED,
        },
        "chance": chance,
        "results": rows,
        "note": "Labels are statistically independent of features by construction. "
                "True accuracy for any leak-free evaluation is chance.",
    }, indent=2), encoding="utf-8")
    print(f"\nSaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

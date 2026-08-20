"""
Drive the digital twin from real model predictions -- no webcam required.

realtime.py needs a camera. This gives the same demonstration from RAVDESS
alone: train on N-1 actors, then stream a held-out actor's frames through the
classifier in temporal order and feed the predictions to the twin. Every number
the twin sees is a genuine out-of-sample prediction about a person the model has
never encountered.

The session is *constructed*: clips are ordered to compose a plausible clinical
arc (distress, then settling) so the twin has a trajectory to track. That
ordering is our editorial choice and is stated in the output -- it is a
demonstration of the twin's mechanics, not evidence about any patient.

    python src/twin_session.py --holdout 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import data as D
from train import model_zoo
from twin import PatientTwin, Reading

# A distress-then-settle arc. RAVDESS labels, ordered deliberately.
ARC = ["fearful", "sad", "angry", "sad", "neutral", "calm", "happy"]

EFFECTIVE_FPS = 10.0  # 30 fps source, --frame-step 3


def build_session(df, arc: list[str]) -> list[tuple[str, np.ndarray]]:
    """Concatenate one clip per arc stage, in order, preserving frame sequence."""
    rows: list[tuple[str, np.ndarray]] = []
    feats = D.FEATURES
    for label in arc:
        sub = df[df["label"] == label]
        if sub.empty:
            continue
        # One clip per stage keeps the arc readable rather than averaging
        # every clip of that emotion together.
        clip = sub["clip"].iloc[0]
        clip_rows = sub[sub["clip"] == clip]
        for _, r in clip_rows.iterrows():
            rows.append((label, r[feats].to_numpy(dtype=np.float32)))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", type=int, required=True, help="actor id to hold out")
    ap.add_argument("--variant", default="norm")
    ap.add_argument("--folder", type=Path, default=Path("data/ravdess"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--half-life", type=float, default=6.0)
    args = ap.parse_args()

    df = D.load_ravdess(args.folder, args.variant)
    holdout = str(args.holdout)
    if holdout not in set(df["group"]):
        print(f"actor {holdout} not in data; available: {sorted(set(df['group']), key=int)}")
        return 1

    train_df = df[df["group"] != holdout]
    test_df = df[df["group"] == holdout]
    print(f"train on {train_df['group'].nunique()} actors ({len(train_df):,} frames), "
          f"hold out actor {holdout} ({len(test_df):,} frames)")

    Xtr, ytr, _ = D.xy(train_df)
    model = model_zoo()["GradientBoosting"]
    print("fitting GradientBoosting...", flush=True)
    model.fit(Xtr, ytr)

    session = build_session(test_df, ARC)
    if not session:
        print("could not build a session from the held-out actor")
        return 1
    print(f"streaming {len(session)} frames "
          f"({len(session)/EFFECTIVE_FPS:.0f}s of simulated session)")

    X = np.vstack([f for _, f in session])
    np.nan_to_num(X, copy=False)
    preds = model.predict(X)
    probs = model.predict_proba(X)
    confs = probs.max(axis=1)

    twin = PatientTwin(f"ravdess-actor-{holdout}", half_life_s=args.half_life)
    for i, (pred, conf) in enumerate(zip(preds, confs)):
        twin.ingest(Reading(t=i / EFFECTIVE_FPS, label=str(pred), confidence=float(conf)))

    truth = [lab for lab, _ in session]
    acc = float(np.mean([p == t for p, t in zip(preds, truth)]))

    print(f"\nframe-level accuracy on this unseen actor: {acc:.4f}")
    print()
    print(twin.report())

    out = args.out / f"twin_actor{holdout}.json"
    payload = twin.to_dict()
    payload["provenance"] = {
        "held_out_actor": holdout,
        "trained_on_actors": sorted(set(train_df["group"]), key=int),
        "frame_accuracy": acc,
        "arc": ARC,
        "note": "Clip order is a constructed clinical arc chosen by us. Predictions "
                "are genuine out-of-sample output for an unseen actor. Twin "
                "thresholds and intervention effects are illustrative, not clinical.",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

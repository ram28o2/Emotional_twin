"""
Re-run only the clip protocol with GroupKFold and patch it into the results JSON.

The first norm run used LeaveOneGroupOut over ~480 clips, so each fold held out a
single clip of ~13 frames -- test sets far too small to estimate accuracy from,
which is why those numbers carried standard deviations up to +/-0.30. GroupKFold
holds out a fifth of the clips per fold instead, while still never letting frames
from one clip land on both sides of the split.

Only the clip protocol is recomputed; random and subject results are untouched.

    python src/fix_clip.py --variant norm
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import data as D
from train import model_zoo, run_grouped


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="norm")
    ap.add_argument("--folder", type=Path, default=Path("data/ravdess"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--subsample", type=int, default=2)
    ap.add_argument("--splits", type=int, default=5)
    args = ap.parse_args()

    path = args.results / f"ravdess_{args.variant}.json"
    results = json.loads(path.read_text(encoding="utf-8"))

    df = D.load_ravdess(args.folder, args.variant)
    if args.subsample > 1:
        df = df.iloc[::args.subsample].reset_index(drop=True)
    print(f"{len(df):,} frames, {df['clip'].nunique()} clips")

    X, y, _ = D.xy(df)
    clips = df["clip"].to_numpy()

    print(f"\nCLIP-independent split, GroupKFold({args.splits})")
    clip_res = run_grouped(X, y, clips, model_zoo(), n_splits=args.splits)

    old = results.get("clip", {}).get("GradientBoosting", {})
    results["clip"] = clip_res
    results["clip_method"] = f"GroupKFold({args.splits}) over clips"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\nGB clip accuracy: {old.get('accuracy', float('nan')):.4f} "
          f"(old, LOGO +/-{old.get('accuracy_std', 0):.3f})"
          f"  ->  {clip_res['GradientBoosting']['accuracy']:.4f} "
          f"(GroupKFold +/-{clip_res['GradientBoosting']['accuracy_std']:.3f})")
    print(f"Patched {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

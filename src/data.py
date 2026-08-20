"""
Loading and splitting helpers.

Every CSV written by prep_ravdess.py / capture.py stores each frame twice, once
as `raw` (paper-faithful image coordinates) and once as `norm` (our body-centred
frame). Loaders take a `variant` so the two can be compared without re-running
the expensive MediaPipe pass.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from landmarks import FEATURE_GROUPS, build_feature_names

FEATURES = build_feature_names()


def _read(path: Path, variant: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={c: np.float32 for c in FEATURES})
    return df[df["variant"] == variant].drop(columns=["variant"])


def load_ravdess(folder: Path, variant: str = "norm", classes: list[str] | None = None,
                 cache: bool = True) -> pd.DataFrame:
    """
    Concatenate the per-actor CSVs. `group` is the actor -> subject-independent splits.

    Each CSV holds both variants as text, so a cold load parses roughly twice the
    bytes it keeps -- ~2.3 GB across 24 actors, on every run, for every variant.
    The parsed frame is cached to Parquet and keyed on the set of source files, so
    the cache invalidates itself as soon as prep_ravdess.py adds another actor.
    """
    folder = Path(folder)
    paths = sorted(folder.glob("actor_*.csv"))
    if not paths:
        raise FileNotFoundError(f"No actor_*.csv in {folder}. Run prep_ravdess.py first.")

    key = "-".join(p.stem.split("_")[-1] for p in paths)
    cache_path = folder / f"_cache_{variant}_{key}.pkl"

    if cache and cache_path.exists():
        df = pd.read_pickle(cache_path)
    else:
        df = pd.concat([_read(p, variant) for p in paths], ignore_index=True)
        df["group"] = df["actor"].astype(str)
        if cache:
            # Stale caches from earlier actor counts are dead weight once the
            # key changes; clear them rather than accumulate a GB per run.
            for old in folder.glob(f"_cache_{variant}_*.pkl"):
                old.unlink(missing_ok=True)
            df.to_pickle(cache_path)

    if classes:
        df = df[df["label"].isin(classes)]
    return df.reset_index(drop=True)


def load_own(folder: Path, variant: str = "norm") -> pd.DataFrame:
    """Concatenate the per-session CSVs. `group` is the session id."""
    paths = sorted(Path(folder).glob("session_*.csv"))
    if not paths:
        raise FileNotFoundError(f"No session_*.csv in {folder}. Run capture.py first.")

    df = pd.concat([_read(p, variant) for p in paths], ignore_index=True)
    df["group"] = df["session"].astype(str)
    return df.reset_index(drop=True)


def xy(df: pd.DataFrame, groups: list[str] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split a frame into (X, y, group). `groups` selects feature groups by name
    ("pose", "face", "hands") for the ablation; None keeps all 1662 columns.
    """
    if groups is None:
        cols = FEATURES
    else:
        cols = []
        for name in groups:
            lo, hi = FEATURE_GROUPS[name]
            cols += FEATURES[lo:hi]

    X = df[cols].to_numpy(dtype=np.float32)
    # MediaPipe leaves NaN-free zeros for missing parts, but a truncated CSV can
    # still surface NaNs; scikit-learn estimators reject them outright.
    np.nan_to_num(X, copy=False)
    return X, df["label"].to_numpy(), df["group"].to_numpy()


def summarise(df: pd.DataFrame) -> str:
    lines = [f"{len(df):,} frames | {df['label'].nunique()} classes | {df['group'].nunique()} groups"]
    counts = df.groupby(["label", "group"]).size().unstack(fill_value=0)
    lines.append(counts.to_string())
    return "\n".join(lines)

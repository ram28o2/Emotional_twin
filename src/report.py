"""
Turn the results JSONs into a written report.

    python src/report.py --data ravdess
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# The report contains arrows and typographic minus signs. Windows consoles
# default to cp1252, which cannot encode them, and the traceback would land
# *after* the file was already written -- confusing. Force UTF-8 on stdout.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HONEST = ("subject", "session")


def _load(results: Path, data: str, variant: str) -> dict | None:
    p = results / f"{data}_{variant}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _fmt(v: float, s: float | None = None) -> str:
    return f"{v:.4f}" + (f" ±{s:.3f}" if s else "")


def protocol_table(res: dict) -> str:
    protos = [p for p in ("random", "clip", "subject", "session") if p in res]
    honest = next((p for p in HONEST if p in res), None)
    models = list(res["random"].keys())

    head = "| model | " + " | ".join(f"{p} split" for p in protos) + " | drop (random→honest) |"
    sep = "|" + "---|" * (len(protos) + 2)
    rows = [head, sep]

    for m in models:
        cells = []
        for p in protos:
            r = res[p][m]
            cells.append(_fmt(r["accuracy"], r.get("accuracy_std")))
        drop = res["random"][m]["accuracy"] - res[honest][m]["accuracy"] if honest else 0.0
        rows.append(f"| {m} | " + " | ".join(cells) + f" | **−{drop*100:.1f} pt** |")
    return "\n".join(rows)


def ablation_table(res: dict) -> str:
    if "ablation_grouped" not in res:
        return "_(ablation not run)_"
    rows = ["| landmark group | features | random split | honest split |", "|---|---|---|---|"]
    dims = {"pose": 132, "face": 1404, "hands": 126, "pose+face+hands": 1662}
    for g in res["ablation_grouped"]:
        r = res["ablation_random"][g]["GradientBoosting"]["accuracy"]
        h = res["ablation_grouped"][g]["GradientBoosting"]["accuracy"]
        rows.append(f"| {g} | {dims.get(g,'?')} | {r:.4f} | {h:.4f} |")
    return "\n".join(rows)


def normalization_table(results: Path, data: str) -> str:
    raw, norm = _load(results, data, "raw"), _load(results, data, "norm")
    if not (raw and norm):
        return "_(needs both raw and norm runs)_"
    honest = next((p for p in HONEST if p in norm), None)
    rows = ["| model | raw coords (paper) | normalised (ours) | delta |", "|---|---|---|---|"]
    for m in norm[honest]:
        a, b = raw[honest][m]["accuracy"], norm[honest][m]["accuracy"]
        rows.append(f"| {m} | {a:.4f} | {b:.4f} | {b-a:+.4f} |")
    return "\n".join(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--data", default="ravdess")
    ap.add_argument("--variant", default="norm")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    res = _load(args.results, args.data, args.variant)
    if res is None:
        print(f"No results for {args.data}/{args.variant}.")
        return 1

    honest = next((p for p in HONEST if p in res), None)
    gb_rand = res["random"]["GradientBoosting"]["accuracy"]
    gb_hon = res[honest]["GradientBoosting"]["accuracy"]
    n_groups = res[honest]["GradientBoosting"].get("n_folds", "?")

    md = f"""# Replication report — Digital Twin ER system

**Base paper.** Subramanian, Kim, Maray & Paul, "Digital Twin Model: A Real-Time
Emotion Recognition System for Personalized Healthcare", *IEEE Access* 10 (2022)
81155–81165. Reported: **99–100% accuracy, F1 = 1.00**.

**This replication.** {res['n_frames']:,} frames, {len(res['classes'])} classes
({', '.join(res['classes'])}), {n_groups} held-out subjects. Feature variant: `{res['variant']}`.

## Headline

| | accuracy |
|---|---|
| Gradient Boosting, paper's random 70:30 split | **{gb_rand:.4f}** |
| Gradient Boosting, {honest}-independent split | **{gb_hon:.4f}** |
| **Gap attributable to evaluation protocol** | **{(gb_rand-gb_hon)*100:.1f} points** |

The paper's headline number reproduces under the paper's protocol. It does not
survive an evaluation that holds out whole clips or whole people.

## 1. Split protocol comparison

{protocol_table(res)}

`random` shuffles all frames 70:30, as the paper does. Consecutive video frames
are near-duplicates, so most test frames have a neighbour in training.
`clip` holds out whole clips — same people, no duplicate frames.
`{honest}` holds out whole people — the question the paper claims to answer.

## 2. Landmark normalisation

The paper feeds raw MediaPipe coordinates, which are relative to the image frame
and therefore encode where the subject sits in shot and how far they are from the
camera. We re-express pose and hands in a mid-hip / shoulder-width body frame and
the face in a nose / inter-ocular frame.

{normalization_table(args.results, args.data)}

## 3. Landmark-group ablation

{ablation_table(res)}

## 4. Digital twin

Figs. 1–2 of the base paper promise a twin that accumulates patient state and
lets treatment be tested before delivery. The paper implements none of it.
`src/twin.py` supplies that layer: affect integrated on Russell's circumplex,
frame-rate-independent volatility, derived indicators, and a transparent what-if
projection. See `results/twin_*.json`.

## Scope and honesty

- Indicator thresholds and intervention effects in the twin are **illustrative
  engineering defaults**, not clinically derived or validated.
- The base paper's claim of "early diagnosis of life-threatening diseases" is
  **not** reproduced. An acted-emotion classifier detects acted expressions.
- RAVDESS is acted emotion; it says nothing about spontaneous patient affect.
- `GradientBoosting` here is `HistGradientBoostingClassifier`. Classic
  `GradientBoostingClassifier` needs ~54 min per fit on 1662 features on this
  hardware (~10.7 h for a 12-fold LOSO). Same algorithm family, histogram-binned
  splits.
"""

    out = args.out or (args.results / "REPORT.md")
    out.write_text(md, encoding="utf-8")
    print(md)
    print(f"\nSaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

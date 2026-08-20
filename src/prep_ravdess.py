"""
Download RAVDESS video and turn it into a landmark CSV, one actor at a time.

RAVDESS gives us the multi-subject footing the base paper never had: 24 actors
filmed waist-up, so MediaPipe Holistic returns pose and hands, not just a face
crop. That is what makes a leave-one-subject-out evaluation possible at all --
with the paper's 3 volunteers (and with a single volunteer) it simply is not.

Disk is the constraint on this machine (~33 GB free), so each actor is
downloaded, extracted, converted to landmarks, and deleted before the next one
starts. Peak footprint stays around one actor's zip. Per-actor CSVs mean an
interrupted run resumes where it left off.

Filename convention (RAVDESS):
    02-01-06-01-02-01-12.mp4
    modality-vocal-emotion-intensity-statement-repetition-actor
    modality 02 = video-only (smaller than the 01 full-AV twins)
    vocal    01 = speech
    actor    odd = male, even = female

Usage:
    python src/prep_ravdess.py --actors 12 --frame-step 3
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from landmarks import build_feature_names, detected_parts, extract, new_holistic

ZENODO_API = "https://zenodo.org/api/records/1188976"
ZENODO_URL = "https://zenodo.org/record/1188976/files/Video_Speech_Actor_{:02d}.zip?download=1"

# Zenodo 403s urllib's default User-Agent, so every request has to look like a
# browser. This is the single most common way this script fails.
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

# The six Ekman classes the base paper shares with RAVDESS. The paper's other
# four (aggressive, shock, anxious/closed, open/willing) are posture-defined and
# exist in no public corpus -- they come from our own recording instead.
PAPER_OVERLAP = {"happy", "sad", "angry", "fearful", "disgust", "surprised"}

# Actors are interleaved odd/even so any truncated run stays gender-balanced.
def actor_order(n: int) -> list[int]:
    order = []
    for i in range(1, 25, 2):
        order += [i, i + 1]
    return order[:n]


def download(actor: int, dest: Path, retries: int = 4) -> bool:
    """Stream one actor's zip, reporting progress. Retries on the flaky DNS this
    network shows under sustained load."""
    url = ZENODO_URL.format(actor)
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=180) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                done, chunk, t0 = 0, 1 << 20, time.time()
                with open(dest, "wb") as fh:
                    while True:
                        buf = resp.read(chunk)
                        if not buf:
                            break
                        fh.write(buf)
                        done += len(buf)
                        if total and done % (32 << 20) < chunk:
                            rate = done / max(time.time() - t0, 0.1) / 1e6
                            print(f"    {done/1e6:6.0f}/{total/1e6:.0f} MB  {rate:.1f} MB/s",
                                  flush=True)
            if total and dest.stat().st_size < total * 0.99:
                raise IOError(f"truncated: {dest.stat().st_size} of {total}")
            return True
        except Exception as exc:
            print(f"  download attempt {attempt} failed: {exc}", flush=True)
            dest.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(10 * attempt)
    return False


def video_files(folder: Path) -> list[Path]:
    """Video-only (modality 02) speech (vocal 01) clips."""
    found = [p for p in folder.rglob("*.mp4") if p.stem.startswith("02-01-")]
    # Some mirrors ship only the full-AV copies; fall back rather than skip the actor.
    if not found:
        found = [p for p in folder.rglob("*.mp4") if p.stem.startswith("01-01-")]
    return sorted(found)


def process_clip(path: Path, holistic, frame_step: int, trim: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Landmark vectors for one clip, as (raw, normalized) pairs.

    Both variants come out of a single decode+inference pass -- running MediaPipe
    twice would double the most expensive step in the pipeline for nothing.
    """
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    # RAVDESS clips open and close on a neutral face; trimming the ends keeps
    # those frames from being labelled with the target emotion.
    lo, hi = int(total * trim), int(total * (1 - trim))

    rows: list[tuple[np.ndarray, np.ndarray]] = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if lo <= idx <= hi and idx % frame_step == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            res = holistic.process(rgb)
            parts = detected_parts(res)
            if parts["face"] or parts["pose"]:
                rows.append((extract(res, normalize=False), extract(res, normalize=True)))
        idx += 1
    cap.release()
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--actors", type=int, default=12, help="how many actors (max 24)")
    ap.add_argument("--frame-step", type=int, default=3, help="keep every Nth frame")
    ap.add_argument("--trim", type=float, default=0.15, help="fraction to drop off each end")
    ap.add_argument("--out", type=Path, default=Path("data/ravdess"))
    ap.add_argument("--keep-video", action="store_true", help="do not delete after extraction")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    work = args.out / "_work"
    header = ["label", "actor", "gender", "intensity", "clip", "variant"] + build_feature_names()

    started = time.time()
    for actor in actor_order(args.actors):
        csv_path = args.out / f"actor_{actor:02d}.csv"
        if csv_path.exists():
            print(f"actor {actor:02d}: already done, skipping", flush=True)
            continue

        print(f"actor {actor:02d}: starting", flush=True)
        work.mkdir(parents=True, exist_ok=True)
        zip_path = work / f"actor_{actor:02d}.zip"

        if not download(actor, zip_path):
            print(f"actor {actor:02d}: SKIPPED (download failed)", flush=True)
            shutil.rmtree(work, ignore_errors=True)
            continue

        extract_dir = work / f"actor_{actor:02d}"
        try:
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(extract_dir)
        except zipfile.BadZipFile:
            print(f"actor {actor:02d}: SKIPPED (corrupt zip)", flush=True)
            shutil.rmtree(work, ignore_errors=True)
            continue
        zip_path.unlink(missing_ok=True)

        clips = video_files(extract_dir)
        print(f"actor {actor:02d}: {len(clips)} clips", flush=True)

        # Write to a temp file and rename at the end, so a crash mid-actor never
        # leaves a half-written CSV that the resume check would treat as done.
        tmp_path = csv_path.with_suffix(".partial")
        n_rows = 0
        holistic = new_holistic(static=False, complexity=1)
        try:
            with open(tmp_path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(header)
                for i, clip in enumerate(clips, 1):
                    parts = clip.stem.split("-")
                    if len(parts) != 7:
                        continue
                    label = EMOTION_MAP.get(parts[2])
                    if label is None:
                        continue
                    intensity = parts[3]
                    gender = "M" if actor % 2 == 1 else "F"

                    for raw, norm in process_clip(clip, holistic, args.frame_step, args.trim):
                        meta = [label, actor, gender, intensity, clip.stem]
                        writer.writerow(meta + ["raw"] + raw.tolist())
                        writer.writerow(meta + ["norm"] + norm.tolist())
                        n_rows += 2

                    if i % 10 == 0:
                        print(f"    {i}/{len(clips)} clips, {n_rows} rows", flush=True)
        finally:
            holistic.close()

        tmp_path.replace(csv_path)
        if not args.keep_video:
            shutil.rmtree(extract_dir, ignore_errors=True)

        mins = (time.time() - started) / 60
        print(f"actor {actor:02d}: DONE, {n_rows} rows ({mins:.1f} min elapsed)", flush=True)

    shutil.rmtree(work, ignore_errors=True)
    done = sorted(args.out.glob("actor_*.csv"))
    print(f"\nComplete: {len(done)} actor CSVs in {args.out}")
    print(f"Total elapsed: {(time.time() - started) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

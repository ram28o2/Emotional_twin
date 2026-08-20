"""
Guided webcam capture of the paper's 10 emotion classes.

Writes landmark rows straight to CSV -- no video is stored, which matters on a
machine with ~33 GB free.

SESSIONS ARE THE POINT. With one volunteer you cannot do a subject-independent
split, so the honest substitute is a *session*-independent one: record the full
class set two or three times, changing camera distance, angle, lighting and
clothing between runs, and hold out an entire session at test time. That still
breaks the near-duplicate-frame leakage that inflates the base paper's numbers,
because no test frame has a neighbour from the same recording in training.

    python src/capture.py --session A            # first pass
    # move the chair, change the lamp, change your shirt
    python src/capture.py --session B            # second pass
    python src/capture.py --session C            # third if time allows

Controls: SPACE start/stop recording the current class, N next class,
          P previous class, Q quit (progress is saved either way).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))
from landmarks import build_feature_names, detected_parts, extract, new_holistic

# The ten classes named in Section I of the paper: the six Ekman universals plus
# four the authors added. Note the paper contradicts itself -- Fig. 9 shows
# "Bored" and "Confused", which appear in no class list in the text. We follow
# Section I and flag the discrepancy in the writeup.
CLASSES = [
    "happy",
    "sad",
    "angry",
    "disgust",
    "fear",
    "surprise",
    "aggressive",     # forward lean, tense shoulders, clenched hands
    "shock",          # hands raised toward face, recoil
    "anxious",        # closed posture: arms crossed, trunk turned away
    "open",           # open trunk, palms visible, upright
]

POSTURE_HINTS = {
    "aggressive": "lean in, shoulders tense, hands clenched, jaw set",
    "shock": "recoil back, hands up toward the face, eyes and mouth wide",
    "anxious": "close the trunk -- arms crossed, shoulder turned to camera",
    "open": "open the trunk, palms visible, sit upright and relaxed",
}

BANNER = (0, 0, 0)
GREEN = (0, 200, 0)
RED = (0, 0, 255)
WHITE = (255, 255, 255)
GREY = (170, 170, 170)


def draw_overlay(frame, cls: str, idx: int, recording: bool, count: int, session: str, parts: dict) -> None:
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 96), BANNER, -1)

    cv2.putText(frame, f"[{idx + 1}/{len(CLASSES)}] {cls.upper()}", (12, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, WHITE, 2)
    cv2.putText(frame, f"session {session}   frames {count}", (12, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREY, 1)

    hint = POSTURE_HINTS.get(cls, "hold the expression, vary the angle slightly")
    cv2.putText(frame, hint[:70], (12, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREY, 1)

    if recording:
        cv2.circle(frame, (w - 34, 34), 13, RED, -1)
        cv2.putText(frame, "REC", (w - 92, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, RED, 2)
    else:
        cv2.putText(frame, "SPACE=rec  N=next  P=prev  Q=quit", (w - 400, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREY, 1)

    # A missing pose means the posture classes are being recorded blind.
    flags = f"face {'Y' if parts['face'] else '-'}  pose {'Y' if parts['pose'] else '-'}  " \
            f"hands {int(parts['left_hand']) + int(parts['right_hand'])}/2"
    colour = GREEN if parts["pose"] else RED
    cv2.putText(frame, flags, (12, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
    if not parts["pose"]:
        cv2.putText(frame, "STEP BACK -- upper body must be in frame", (12, h - 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True, help="session id, e.g. A / B / C")
    ap.add_argument("--out", type=Path, default=Path("data/own"))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--target", type=int, default=400, help="frames per class to aim for")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / f"session_{args.session}.csv"
    if csv_path.exists():
        print(f"{csv_path} exists -- delete it or pick another --session id.")
        return 1

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        print(f"Cannot open camera {args.camera}.")
        return 1

    header = ["label", "subject", "session", "variant"] + build_feature_names()
    counts = {c: 0 for c in CLASSES}
    idx, recording = 0, False

    holistic = new_holistic(static=False, complexity=1)
    drawer, styles = cv2.__spec__ and __import__("mediapipe").solutions.drawing_utils, \
        __import__("mediapipe").solutions.drawing_styles
    mp_holistic = __import__("mediapipe").solutions.holistic

    print("Recording to", csv_path)
    print("Aim for ~%d frames per class. SPACE to start/stop." % args.target)

    try:
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(header)

            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                res = holistic.process(rgb)
                parts = detected_parts(res)

                if recording and (parts["face"] or parts["pose"]):
                    cls = CLASSES[idx]
                    meta = [cls, "self", args.session]
                    writer.writerow(meta + ["raw"] + extract(res, normalize=False).tolist())
                    writer.writerow(meta + ["norm"] + extract(res, normalize=True).tolist())
                    counts[cls] += 1

                drawer.draw_landmarks(frame, res.face_landmarks, mp_holistic.FACEMESH_CONTOURS,
                                      landmark_drawing_spec=None,
                                      connection_drawing_spec=styles.get_default_face_mesh_contours_style())
                drawer.draw_landmarks(frame, res.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                                      landmark_drawing_spec=styles.get_default_pose_landmarks_style())
                drawer.draw_landmarks(frame, res.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                drawer.draw_landmarks(frame, res.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

                draw_overlay(frame, CLASSES[idx], idx, recording, counts[CLASSES[idx]], args.session, parts)
                cv2.imshow("capture -- emotion classes", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord(" "):
                    recording = not recording
                    print(("recording " if recording else "paused ") + CLASSES[idx])
                elif key in (ord("n"), ord("p")):
                    recording = False
                    idx = (idx + (1 if key == ord("n") else -1)) % len(CLASSES)
                    time.sleep(0.15)
    finally:
        holistic.close()
        cap.release()
        cv2.destroyAllWindows()

    print("\nFrames captured per class:")
    for cls in CLASSES:
        short = "  <-- short" if counts[cls] < args.target * 0.5 else ""
        print(f"  {cls:12s} {counts[cls]:5d}{short}")
    print(f"\nSaved to {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

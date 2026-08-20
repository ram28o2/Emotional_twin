"""
Live webcam emotion recognition, with the digital twin running alongside it.

This is the paper's Fig. 9 demo plus the layer the paper never built. The left
of the frame shows per-frame classification, exactly what the original system
does. The right shows the twin: a state that accumulates over the whole session,
the indicators it derives, and the ranked what-if projection. Putting them side
by side is the point -- per-frame output flickers, the twin does not, and that
difference is the argument for the twin.

    python src/realtime.py --model models/gb_own_norm.joblib --patient demo-01

Controls: R reset the twin, S save a snapshot, Q quit (saves on exit).
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import mediapipe as mp
from landmarks import detected_parts, extract, new_holistic
from twin import AFFECT_SPACE, PatientTwin, Reading

PANEL_W = 300
BG = (24, 24, 24)
WHITE = (240, 240, 240)
GREY = (150, 150, 150)
GREEN = (90, 210, 120)
AMBER = (60, 190, 240)
RED = (70, 70, 235)


def draw_bar(canvas, x, y, w, h, value, label):
    """Bipolar bar for a value in [-1, 1], centred at zero."""
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (60, 60, 60), -1)
    mid = x + w // 2
    cv2.line(canvas, (mid, y), (mid, y + h), (100, 100, 100), 1)
    span = int(abs(value) * (w // 2))
    colour = GREEN if value >= 0 else RED
    if value >= 0:
        cv2.rectangle(canvas, (mid, y), (mid + span, y + h), colour, -1)
    else:
        cv2.rectangle(canvas, (mid - span, y), (mid, y + h), colour, -1)
    cv2.putText(canvas, f"{label} {value:+.2f}", (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, GREY, 1)


def draw_panel(h, twin, fps, label, conf):
    panel = np.full((h, PANEL_W, 3), BG, np.uint8)
    s = twin.state
    y = 28

    cv2.putText(panel, "DIGITAL TWIN", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, WHITE, 2)
    y += 22
    cv2.putText(panel, f"patient {twin.patient_id}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, GREY, 1)

    y += 34
    cv2.putText(panel, "per-frame", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, GREY, 1)
    y += 24
    cv2.putText(panel, f"{label}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, AMBER, 2)
    y += 20
    cv2.putText(panel, f"conf {conf:.2f}   {fps:.0f} fps", (12, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, GREY, 1)

    y += 40
    cv2.putText(panel, "accumulated state", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, GREY, 1)
    y += 30
    draw_bar(panel, 12, y, PANEL_W - 24, 14, s.valence, "valence")
    y += 44
    draw_bar(panel, 12, y, PANEL_W - 24, 14, s.arousal, "arousal")
    y += 40
    cv2.putText(panel, f"dominant   {s.dominant}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, WHITE, 1)
    y += 20
    cv2.putText(panel, f"volatility {s.volatility:.2f}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, WHITE, 1)
    y += 20
    cv2.putText(panel, f"neg burden {s.negative_burden:.0%}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, WHITE, 1)
    y += 20
    cv2.putText(panel, f"readings   {s.n_readings}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, GREY, 1)

    y += 34
    ind = twin.indicators()
    cv2.putText(panel, "indicators", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, GREY, 1)
    y += 22
    if ind["status"] != "ok":
        cv2.putText(panel, "collecting...", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, GREY, 1)
        y += 20
    elif not ind["flags"]:
        cv2.putText(panel, "none", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, GREEN, 1)
        y += 20
    else:
        for f in ind["flags"]:
            cv2.putText(panel, f"! {f['name'][:26]}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, RED, 1)
            y += 18

    y += 22
    cv2.putText(panel, "what-if (projected)", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, GREY, 1)
    y += 20
    if s.n_readings > 5:
        for r in twin.compare_interventions()[:3]:
            cv2.putText(panel, f"{r['intervention'][:17]:18s}{r['valence_gain']:+.2f}",
                        (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, WHITE, 1)
            y += 17

    cv2.putText(panel, "demonstrator - not diagnostic", (12, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, GREY, 1)
    return panel


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--patient", default="demo-01")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--half-life", type=float, default=8.0)
    ap.add_argument("--min-conf", type=float, default=0.35)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    model, variant = bundle["model"], bundle["variant"]
    print(f"Loaded {args.model.name}: variant={variant}, classes={bundle['classes']}")

    unmapped = [c for c in bundle["classes"] if c not in AFFECT_SPACE]
    if unmapped:
        # The twin can only integrate labels it has a circumplex position for.
        print(f"WARNING: no affect mapping for {unmapped} -- these frames will be ignored by the twin.")

    twin = PatientTwin(args.patient, half_life_s=args.half_life, min_confidence=args.min_conf)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        print(f"Cannot open camera {args.camera}.")
        return 1

    holistic = new_holistic(static=False, complexity=1)
    drawer = mp.solutions.drawing_utils
    styles = mp.solutions.drawing_styles
    mph = mp.solutions.holistic

    has_proba = hasattr(model, "predict_proba")
    fps_hist = deque(maxlen=30)
    t_start = time.time()
    label, conf = "-", 0.0

    try:
        while True:
            t0 = time.time()
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            res = holistic.process(rgb)
            parts = detected_parts(res)

            if parts["face"] or parts["pose"]:
                feat = extract(res, normalize=(variant == "norm")).reshape(1, -1)
                np.nan_to_num(feat, copy=False)
                pred = model.predict(feat)[0]
                if has_proba:
                    conf = float(model.predict_proba(feat).max())
                else:
                    # SVC/Ridge give no probabilities; treat as fully confident
                    # rather than silently dropping every frame at the twin's gate.
                    conf = 1.0
                label = str(pred)
                twin.ingest(Reading(t=time.time() - t_start, label=label, confidence=conf))

            drawer.draw_landmarks(frame, res.face_landmarks, mph.FACEMESH_CONTOURS,
                                  landmark_drawing_spec=None,
                                  connection_drawing_spec=styles.get_default_face_mesh_contours_style())
            drawer.draw_landmarks(frame, res.pose_landmarks, mph.POSE_CONNECTIONS,
                                  landmark_drawing_spec=styles.get_default_pose_landmarks_style())
            drawer.draw_landmarks(frame, res.left_hand_landmarks, mph.HAND_CONNECTIONS)
            drawer.draw_landmarks(frame, res.right_hand_landmarks, mph.HAND_CONNECTIONS)

            fps_hist.append(1.0 / max(time.time() - t0, 1e-6))
            panel = draw_panel(frame.shape[0], twin, float(np.mean(fps_hist)), label, conf)
            cv2.imshow("ER + digital twin", np.hstack([frame, panel]))

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                twin = PatientTwin(args.patient, half_life_s=args.half_life,
                                   min_confidence=args.min_conf)
                t_start = time.time()
                print("twin reset")
            elif key == ord("s"):
                twin.save(args.out / f"twin_{args.patient}_{int(time.time())}.json")
                print("snapshot saved")
    finally:
        holistic.close()
        cap.release()
        cv2.destroyAllWindows()

    out = args.out / f"twin_{args.patient}.json"
    twin.save(out)
    print("\n" + twin.report())
    print(f"\nSaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

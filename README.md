# Replication + correction: "Digital Twin Model: A Real-Time Emotion Recognition System for Personalized Healthcare"

Subramanian, Kim, Maray & Paul, *IEEE Access* vol. 10, 2022, pp. 81155–81165.
DOI 10.1109/ACCESS.2022.3193941

## What the base paper does

```
webcam 640x480 -> MediaPipe Holistic -> 543 landmarks (468 face + 21x2 hands + 33 pose)
               -> flatten to 1662 features -> CSV
               -> 8 scikit-learn classifiers -> Gradient Boosting wins -> 10 emotions
```

No CNN, no GPU. Reported result: **99–100% accuracy, F1 = 1.00**, from 5,991 frames
of 3 volunteers, split randomly 70:30.

## What this project adds

The original dataset was never released, and there is nothing to obtain — it is
three colleagues acting emotions at a webcam. So the replication re-runs the
pipeline on data we control, and corrects four things the paper gets wrong.

**1. The 99% is data leakage.** The paper splits 5,991 *consecutive video frames*
randomly 70:30. Adjacent frames are near-identical images, so nearly every test
frame has its own neighbour in the training set. The model is retrieving
duplicates, not recognising emotion. Measured on RAVDESS actor 01 — same person
on both sides, so this is *purely* frame-level leakage:

| model | random 70:30 (paper's protocol) | clip held out | drop |
|---|---|---|---|
| KNN | 0.9353 | 0.5350 | **−40.0 pt** |
| LogisticRegression | 0.9875 | 0.7794 | −20.8 pt |
| RandomForest | 0.9603 | 0.6083 | −35.2 pt |

KNN collapsing hardest is the signature of duplicate retrieval.

**2. The features are not normalised.** The paper feeds raw MediaPipe coordinates,
which are relative to the *image frame* — they encode where the subject sits in
shot and how far they are from the camera. `landmarks.py` re-expresses pose and
hands in a mid-hip / shoulder-width body frame and the face in a nose /
inter-ocular frame. Both variants are written to every CSV so they can be
compared without re-running MediaPipe.

**3. The digital twin does not exist.** Figs. 1–2 promise a twin that accumulates
patient state and lets treatment be tested before delivery. The paper implements
none of it. `twin.py` is that layer.

**4. 1662 features for ~6,000 frames is never questioned.** The ablation asks
which landmark groups carry the signal.

## Setup

```bash
pip install -r requirements.txt
```

**mediapipe must be 0.10.x.** Version 1.0 removed the entire `mp.solutions` API,
so `Holistic` no longer exists. This project pins `0.10.21`.

## Runbook

### 1. Public multi-subject data (background, ~20 min/actor)

```bash
python src/prep_ravdess.py --actors 24 --frame-step 3
```

Downloads → extracts landmarks → deletes video, one actor at a time, so peak disk
stays near one actor (~570 MB). Resumable: per-actor CSVs, already-done actors are
skipped. **Stop it whenever you like** — leave-one-subject-out runs on whatever
landed. 6 actors is already a real result; 12 is comfortable.

Zenodo 403s the default urllib User-Agent — the script sets a browser one. That
is the most common failure mode.

### 2. Your own recording (~20 min)

Record the full class set two or three times, **changing camera distance, angle,
lighting and clothing between runs**:

```bash
python src/capture.py --session A
python src/capture.py --session B
python src/capture.py --session C
```

Sessions are what make a single volunteer usable. Holding out a whole session
breaks the same frame-level leakage the paper suffers from, because no test frame
has a neighbour in training. It is a weaker control than subject-independence —
say so — but it is a real one.

Keep your upper body in frame; the overlay turns red and warns when the pose is
lost, which would silently gut the four posture-defined classes.

### 3. Train and evaluate

```bash
python src/train.py --data ravdess --variant norm --save-model
python src/train.py --data ravdess --variant raw          # normalisation A/B
python src/train.py --data own     --variant norm --save-model
```

Runs all 8 classifiers under every applicable protocol: `random` (the paper's),
`clip` (frame-leakage removed), `subject`/`session` (the honest number), plus the
landmark ablation. Writes `results/<data>_<variant>.json`.

`--max-folds N` caps LOSO folds if you are short on time.
`--skip-ablation` drops the slowest stage.

### 4. Figures

```bash
python src/figures.py --data ravdess --variant norm
```

### 5. Live demo

```bash
python src/realtime.py --model models/gb_own_norm.joblib --patient demo-01
```

Left half is the paper's Fig. 9 (per-frame classification). Right half is the
twin: accumulated state, indicators, ranked what-ifs. The contrast between the
flickering per-frame label and the stable twin state *is* the argument for the
twin — show that side-by-side to your faculty.

Keys: `R` reset twin, `S` snapshot, `Q` quit.

## Honest scope — read before quoting any number

- The twin's indicator thresholds and intervention effects are **illustrative
  engineering defaults**. Not clinically derived, not validated against any
  patient population, not calibrated to PHQ-9/GAD-7 or anything else.
- The base paper claims this supports "early diagnosis of life-threatening
  diseases." That is not supported by its evidence and is **not** reproduced
  here. An acted-emotion classifier detects acted expressions.
- RAVDESS and our own recording are both **acted** emotion. Neither speaks to
  spontaneous affect in real patients.
- The model saved by `--save-model` is fit on *all* data for the live demo. Never
  quote its accuracy.
- The paper is internally inconsistent about its classes: Section I names ten
  (six Ekman universals + aggressive, shock, anxious/unfriendly, open/willing)
  but Fig. 9 shows "Bored" and "Confused", which appear in no class list. We
  follow Section I.

## Layout

```
src/landmarks.py      MediaPipe extraction + the normalisation contribution
src/prep_ravdess.py   download -> landmarks -> delete, resumable
src/capture.py        guided webcam capture, session-aware
src/data.py           loading + feature-group selection
src/train.py          8 classifiers x 3 split protocols + ablation
src/twin.py           the digital twin layer the paper omits
src/realtime.py       live demo: per-frame vs twin, side by side
src/figures.py        paper figures + contribution figures
```

# Replication report — Digital Twin ER system

**Base paper.** Subramanian, Kim, Maray & Paul, "Digital Twin Model: A Real-Time
Emotion Recognition System for Personalized Healthcare", *IEEE Access* 10 (2022)
81155–81165. Reported: **99–100% accuracy, F1 = 1.00**.

**This replication.** 6,367 frames, 8 classes
(angry, calm, disgust, fearful, happy, neutral, sad, surprised), 8 held-out subjects. Feature variant: `norm`.

## Headline

| | accuracy |
|---|---|
| Gradient Boosting, paper's random 70:30 split | **0.9738** |
| Gradient Boosting, subject-independent split | **0.3769** |
| **Gap attributable to evaluation protocol** | **59.7 points** |

The paper's headline number reproduces under the paper's protocol. It does not
survive an evaluation that holds out whole clips or whole people.

## 1. Split protocol comparison

| model | random split | clip split | subject split | drop (random→honest) |
|---|---|---|---|---|
| LogisticRegression | 0.8645 | 0.7595 ±0.034 | 0.4302 ±0.113 | **−43.4 pt** |
| RidgeClassifier | 0.8755 | 0.7639 ±0.031 | 0.4720 ±0.087 | **−40.3 pt** |
| KNN | 0.8786 | 0.6754 ±0.022 | 0.3498 ±0.061 | **−52.9 pt** |
| GaussianNB | 0.3616 | 0.3391 ±0.047 | 0.3067 ±0.091 | **−5.5 pt** |
| DecisionTree | 0.7520 | 0.5224 ±0.017 | 0.2359 ±0.067 | **−51.6 pt** |
| RandomForest | 0.9184 | 0.7364 ±0.031 | 0.3873 ±0.071 | **−53.1 pt** |
| SVC | 0.8394 | 0.7236 ±0.037 | 0.4291 ±0.084 | **−41.0 pt** |
| GradientBoosting | 0.9738 | 0.8081 ±0.031 | 0.3769 ±0.097 | **−59.7 pt** |

`random` shuffles all frames 70:30, as the paper does. Consecutive video frames
are near-duplicates, so most test frames have a neighbour in training.
`clip` holds out whole clips — same people, no duplicate frames.
`subject` holds out whole people — the question the paper claims to answer.

## 2. Landmark normalisation

The paper feeds raw MediaPipe coordinates, which are relative to the image frame
and therefore encode where the subject sits in shot and how far they are from the
camera. We re-express pose and hands in a mid-hip / shoulder-width body frame and
the face in a nose / inter-ocular frame.

| model | raw coords (paper) | normalised (ours) | delta |
|---|---|---|---|
| LogisticRegression | 0.4163 | 0.4302 | +0.0140 |
| RidgeClassifier | 0.4496 | 0.4720 | +0.0223 |
| KNN | 0.2632 | 0.3498 | +0.0866 |
| GaussianNB | 0.2892 | 0.3067 | +0.0174 |
| DecisionTree | 0.2057 | 0.2359 | +0.0302 |
| RandomForest | 0.3202 | 0.3873 | +0.0671 |
| SVC | 0.3535 | 0.4291 | +0.0757 |
| GradientBoosting | 0.3467 | 0.3769 | +0.0302 |

## 3. Landmark-group ablation

| landmark group | features | random split | honest split |
|---|---|---|---|
| pose | 132 | 0.9618 | 0.1835 |
| face | 1404 | 0.8550 | 0.3418 |
| hands | 126 | 0.1413 | 0.1379 |
| pose+face+hands | 1662 | 0.9738 | 0.3078 |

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

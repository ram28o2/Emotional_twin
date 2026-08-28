# HAF — Hierarchical Attention Fusion for Multimodal Emotion Recognition

Implementation of **B. Karthikeyani & T. Parimalam**, *"Supporting Emotion Recognition System
with Multiple Modalities using Hierarchical Attention Fusion"*, evaluated on **CMU-MOSI** and
**CMU-MOSEI**.

## Files

| File | What it is |
|---|---|
| `HAF_Emotion_Recognition_Colab.ipynb` | **Start here.** Self-contained Colab notebook: downloads data, writes the modules, trains, reproduces Table 1 and Figs. 3–6, runs ablations. |
| `haf_lib.py` | Models, dataset, losses, training loop. Importable outside the notebook. |
| `haf_report.py` | Table 1 reproduction, figures, confusion matrix, attention plots. |
| `validate.py` | 17-check self-test over every code path (needs a local copy of the MOSI pickle). |

## Quick start (Colab — recommended)

1. Open <https://colab.research.google.com> → `File → Upload notebook` →
   `HAF_Emotion_Recognition_Colab.ipynb`
2. `Runtime → Change runtime type → T4 GPU`
3. `Runtime → Run all`

Cell 2 is the only configuration you normally touch (`DATASET = "MOSI"` or `"MOSEI"`).
Cell 6 measures your actual runtime and prints a personalised time estimate before the long
training sweep starts.

## Text branch

`TEXT_BRANCH` in cell 2 selects how the language stream is encoded:

- `"finetune"` (default) — BERT is trained end to end alongside the fusion network, at
  `bert_lr = 2e-5` against `lr = 1e-3` for the randomly initialised stack.
- `"frozen"` — the pre-extracted BERT vectors are used as fixed inputs. About three times
  faster per epoch.

The fusion architecture, the three attention levels and equations (2)-(4) are identical in
both cases.

## Local use (CPU)

Feasible for MOSI with `TEXT_BRANCH = "frozen"`; not advised with fine-tuning, and not
feasible for MOSEI.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy pandas scikit-learn matplotlib huggingface_hub transformers
```

```python
import pickle, torch, haf_lib as H
from huggingface_hub import hf_hub_download

pkl = hf_hub_download("tamb2203579/CMU-MOSI", "Processed/aligned_50.pkl", repo_type="dataset")
ds = H.MMDataset(pickle.load(open(pkl, "rb")), mode="binary")
cfg = dict(H.DEFAULT_CFG, finetune_bert=False, epochs=15, patience=5)
model, metrics = H.train_model("Hierarchical Attention Fusion (HAF)", ds, cfg,
                               torch.device("cpu"), seed=1111)
print(metrics)
```

## Self-test

`python validate.py` runs 14 checks over the frozen paths. Set `HAF_TEST_BERT=1` to include
the three BERT fine-tuning checks; that variant expects a `_tiny_bert` directory, which you
can create with `BertModel(BertConfig(...)).save_pretrained("_tiny_bert")`.

## Data

Standard **MMSA** pre-extracted features (`Processed/aligned_50.pkl`), mirrored on the Hugging
Face Hub — `tamb2203579/CMU-MOSI` and `tamb2203579/CMU-MOSEI`, both public. The MOSI file's
SHA-256 matches the hash published by the official MMSA repository.

Per clip: 50 word-aligned time steps of BERT text (768-d), COVAREP audio (5-d MOSI / 74-d
MOSEI) and Facet visual features (20-d MOSI / 35-d MOSEI). Splits match the paper exactly —
MOSI 1284 train / 229 valid / 686 test; MOSEI 16326 / 1871 / 4659.

## Evaluation protocol

The paper reports one accuracy and one F1 per dataset. Those values sit in the range of the
standard CMU-MOSI/MOSEI **Acc-2 / weighted-F1 non-zero** protocol, so `mode="binary"` drops
clips with sentiment intensity exactly 0 and classifies the rest negative/positive.
`mode="7class"` covers the finer 7-way intensity task.

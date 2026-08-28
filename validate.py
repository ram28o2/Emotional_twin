# -*- coding: utf-8 -*-
"""Exercises every code path of haf_lib / haf_report, so the notebook is safe to run."""

import pickle
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

import haf_lib as H
import haf_report as R

warnings.simplefilter("error", UserWarning)
for pat in (".*flash.*", ".*nested.*", ".*TypedStorage.*", ".*torch.load.*"):
    warnings.filterwarnings("default", message=pat)

dev = torch.device("cpu")
FT = __import__("os").environ.get("HAF_TEST_BERT") == "1"   # exercise the BERT branch too
data = pickle.load(open("mosi_aligned50.pkl", "rb"))

# ------------------------------------------------------------------ 1. binary dataset
ds = H.MMDataset(data, mode="binary")
assert ds.num_classes == 2 and ds.seq_len == 50
assert ds.dims == {"text": 768, "audio": 5, "vision": 20}, ds.dims
for split in ("train", "valid", "test"):
    s = ds.splits[split]
    for k in ("text", "audio", "vision"):
        assert np.isfinite(s[k]).all() and s[k].dtype == np.float32, (split, k)
    assert s["bert"].dtype == np.int64
print("1. binary dataset OK", ds.summary())

# ------------------------------------------------------------------ 2. 7-class dataset
ds7 = H.MMDataset(data, mode="7class")
assert ds7.num_classes == 7
assert ds7.splits["train"]["label"].min() >= 0 and ds7.splits["train"]["label"].max() <= 6
print("2. 7class dataset OK", ds7.summary()[0])

# ------------------------------------------------------------------ 3. loader contract
batch = next(iter(ds.loader("valid", 8)))
assert len(batch) == 7, len(batch)
text, audio, vision, bert, mask, keep, y = [b.to(dev) for b in batch]
assert bert.shape == (8, 3, 50) and keep.shape == (8, 3)
assert torch.allclose(keep, torch.ones_like(keep))
print("3. loader contract OK (7 tensors, bert ids + keep flags)")

# ------------------------------------------------------------------ 4. forward, frozen
cfg = dict(H.DEFAULT_CFG, finetune_bert=False)
for name in H.MODEL_ZOO:
    m = H.build_model(name, ds.dims, 2, 50, cfg).to(dev).eval()
    with torch.no_grad():
        out = m(text, audio, vision, bert, mask, keep)
    assert out.shape == (8, 2) and torch.isfinite(out).all(), name
print("4. frozen-text forward OK for all 5 models")

# ------------------------------------------------------------------ 5. attention outputs
haf = H.build_model("Hierarchical Attention Fusion (HAF)", ds.dims, 2, 50, cfg).to(dev)
logits, alpha, beta = haf(text, audio, vision, bert, mask, keep, return_attn=True)
assert alpha.shape == (8, cfg["n_levels"], 3) and beta.shape == (8, cfg["n_levels"])
assert torch.allclose(alpha.sum(-1), torch.ones(8, cfg["n_levels"]), atol=1e-4)
assert torch.allclose(beta.sum(-1), torch.ones(8), atol=1e-4)
print("5. attention weights OK (alpha, beta sum to 1)")

# ------------------------------------------------------------------ 6. loss + backward
for w in (None, ds.class_weights()):
    for fr in (0.0, 0.5, 1.0):
        loss = H.HybridLoss(w, 2.0, fr, 0.05)(logits, y)
        assert torch.isfinite(loss) and loss.item() > 0, fr
loss.backward()
assert all(torch.isfinite(p.grad).all() for p in haf.parameters() if p.grad is not None)
print("6. HybridLoss + backward OK")

# ------------------------------------------------------------------ 7. modality masking
haf.eval()                       # dropout off, so two forwards are directly comparable
kt = keep.clone()
kt[:, 1:] = 0.0                                    # text only
with torch.no_grad():
    l_text, a_text, _ = haf(text, audio, vision, bert, mask, kt, return_attn=True)
assert torch.allclose(a_text[:, :, 1:], torch.zeros_like(a_text[:, :, 1:]), atol=1e-6), \
    "suppressed modalities must receive zero attention mass"
assert torch.allclose(a_text[:, :, 0], torch.ones_like(a_text[:, :, 0]), atol=1e-4)
with torch.no_grad():
    l_alt = haf(text, audio * 7.3, vision * -2.1, bert, mask, kt)
assert torch.allclose(l_text, l_alt, atol=1e-4), "suppressed inputs must not affect output"
print("7. modality suppression OK (zero attention, output invariant to dropped inputs)")

# ------------------------------------------------------------------ 8. with_modalities
for combo in (("text",), ("audio",), ("text", "vision"), ("text", "audio", "vision")):
    sub = ds.with_modalities(combo)
    assert sub.dims == ds.dims and sub.num_classes == 2
    exp = np.array([1.0 if m in combo else 0.0 for m in H.MODALITIES], dtype=np.float32)
    assert np.array_equal(sub.mod_keep, exp)
    b = next(iter(sub.loader("valid", 4)))
    assert np.array_equal(b[5][0].numpy(), exp)
    assert np.shares_memory(sub.splits["train"]["audio"], ds.splits["train"]["audio"])
assert np.array_equal(ds.mod_keep, np.ones(3, dtype=np.float32)), "parent was mutated"
print("8. with_modalities OK (shares memory, parent untouched)")

# ------------------------------------------------------------------ 9. modality dropout
k = torch.ones(4096, 3)
assert torch.equal(H._apply_modality_dropout(k, 0.0), k), "p=0 must be a no-op"
torch.manual_seed(0)
kd = H._apply_modality_dropout(k, 0.5)
zeroed = (kd == 0).sum(1)
assert zeroed.max().item() <= 1, "at most one modality per sample"
rate = (zeroed == 1).float().mean().item()
assert 0.45 < rate < 0.55, rate
assert torch.equal(H._apply_modality_dropout(torch.zeros(8, 3), 0.5), torch.zeros(8, 3))
print("9. modality dropout OK (hit rate %.3f, <=1 modality each)" % rate)

# ------------------------------------------------------------------ 10. param groups
groups, max_lr = H._param_groups(haf, cfg)
assert len(groups) == 1 and len(max_lr) == 1, "frozen text must yield a single group"
print("10. param groups OK (frozen -> 1 group)")

# ------------------------------------------------------------------ 11. training loop
cfg_es = dict(cfg, epochs=8, patience=1, min_epochs=5, batch_size=128, val_smooth=3)
_, met = H.train_model("CNN-LSTM", ds, cfg_es, dev, seed=7, verbose=False)
assert met["epochs_run"] >= 5, met
assert 0 <= met["accuracy"] <= 100
print("11. training + early stopping OK", {k: met[k] for k in ("epochs_run", "best_epoch")})

cfg7 = dict(cfg, epochs=1, patience=99, min_epochs=0, batch_size=128)
_, met7 = H.train_model("CNN-LSTM", ds7, cfg7, dev, seed=7, verbose=False)
assert 0 <= met7["accuracy"] <= 100
print("12. 7-class training OK %.2f" % met7["accuracy"])

res = H.run_experiment(ds, cfg7, dev, models=["CNN-LSTM"], seeds=(1, 2), verbose=False)
assert isinstance(res["CNN-LSTM"]["accuracy"], tuple) and len(res["CNN-LSTM"]["runs"]) == 2
print("13. run_experiment OK", tuple(round(v, 2) for v in res["CNN-LSTM"]["accuracy"]))

# ------------------------------------------------------------------ 14. reporting layer
fake = {name: dict(accuracy=(75.0 + i, 0.4), f1=(74.0 + i, 0.3), sec_per_epoch=5.0,
                   params_M=3.0, runs=[]) for i, name in enumerate(H.MODEL_ZOO)}
df = R.results_table(fake, "MOSI")
assert "Acc delta" in df.columns and len(df) == 5
R.plot_table1(df, "MOSI", save_prefix="_v")
cm, a, b = R.confusion_and_attention(haf, ds, dev, split="valid", batch_size=64)
assert cm.shape == (2, 2) and a.shape == (cfg["n_levels"], 3) and b.shape == (cfg["n_levels"],)
R.plot_diagnostics(cm, a, b, ["negative", "positive"], save_prefix="_v")
R.save_results(fake, df, "MOSI", "_v")
print("14. reporting layer OK")

# ------------------------------------------------------------------ 15. BERT fine-tuning
# Uses a small locally-built BERT so the path is covered without a 440 MB download.
# The real run loads google-bert/bert-base-uncased through exactly the same code.
if FT:
    import os
    assert os.path.isdir("_tiny_bert"), "run the tiny-bert builder first"
    ds_ft = H.MMDataset(pickle.load(open("mosi_aligned50.pkl", "rb")), mode="binary",
                        keep_text_features=False)
    assert ds_ft.dims["text"] == 768, ds_ft.dims
    assert ds_ft.splits["train"]["text"].shape[1:] == (1, 1), "text features not released"
    assert ds_ft.seq_len == 50 and ds_ft.summary()[0][1] == 1231

    cfg_ft = dict(H.DEFAULT_CFG, finetune_bert=True, bert_name="_tiny_bert",
                  epochs=2, patience=99, min_epochs=0, batch_size=64, val_smooth=2)

    for name in H.MODEL_ZOO:
        mdl = H.build_model(name, ds_ft.dims, 2, 50, cfg_ft).to(dev)
        groups, max_lr = H._param_groups(mdl, cfg_ft)
        assert len(groups) == 2 and max_lr == [cfg_ft["lr"], cfg_ft["bert_lr"]], (name, max_lr)
        n_bert = sum(p.numel() for p in groups[1]["params"])
        assert n_bert > 5e6, (name, n_bert)
        bt = [x.to(dev) for x in next(iter(ds_ft.loader("valid", 4)))]
        out = mdl(*bt[:6])
        assert out.shape == (4, 2) and torch.isfinite(out).all(), name
        out.sum().backward()
        grads = [p.grad for p in groups[1]["params"] if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads), name
        del mdl
    print("15. BERT forward/backward + 2 param groups OK for all 5 models")

    _, mft = H.train_model("Hierarchical Attention Fusion (HAF)", ds_ft, cfg_ft, dev,
                           seed=3, verbose=False)
    assert 0 <= mft["accuracy"] <= 100 and mft["epochs_run"] == 2
    print("16. BERT fine-tune training loop OK (acc %.2f, %.1f s/epoch, %.1fM params)"
          % (mft["accuracy"], mft["sec_per_epoch"], mft["params_M"]))

    sub = ds_ft.with_modalities(("audio", "vision"))
    _, msub = H.train_model("Hierarchical Attention Fusion (HAF)", sub,
                            dict(cfg_ft, epochs=1), dev, seed=3, verbose=False)
    assert 0 <= msub["accuracy"] <= 100
    print("17. BERT ablation path OK (text suppressed, acc %.2f)" % msub["accuracy"])
else:
    print("15-17. BERT fine-tune path SKIPPED (set HAF_TEST_BERT=1 to include)")

print("")
print("ALL VALIDATION CHECKS PASSED")

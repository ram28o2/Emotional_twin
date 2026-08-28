# -*- coding: utf-8 -*-
"""
Hierarchical Attention Fusion (HAF) for multimodal emotion recognition.

Implementation of:
  B. Karthikeyani, T. Parimalam,
  "Supporting Emotion Recognition System with Multiple Modalities using
   Hierarchical Attention Fusion".

Architecture map
  eq. (1)  X(t) -> X in R^{TxF}, 2D-CNN -> BiLSTM -> Transformer   AudioEncoder
           transformer-enhanced ResNet, visual stream              VisionEncoder
           text stream, frozen BERT features or fine-tuned BERT    TextEncoder
  level 1  low-level attention over tokens / frames / segments     AttnPool
  level 2  cross-modal attention                                   CrossModalBlock
  eq. (2)  f^(l) = sum_m alpha_m^(l) h_m^(l)                       ModalityAttention
  eq. (3)  beta_l = softmax(u^T tanh(W_l f^(l)))                   LevelAttention
  eq. (4)  Yhat = softmax(W_o F + b_o)                             HAF.classifier
  eq. (5)  weighted cross entropy, optional focal term             HybridLoss
"""

import gc
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

__all__ = [
    "set_seed", "MMDataset", "HAF", "CrossAttentionModel", "CNNLSTM", "HybridLoss",
    "build_model", "train_model", "evaluate", "run_experiment", "MODEL_ZOO", "DEFAULT_CFG",
]

MODALITIES = ("text", "audio", "vision")
N_MOD = len(MODALITIES)

# Canonical id; the bare "bert-base-uncased" alias no longer resolves on
# transformers 5, and TextFrontend falls back to this form automatically.
BERT_NAME = "google-bert/bert-base-uncased"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ======================================================================================
# data
# ======================================================================================
class MMDataset:
    """MMSA-format {train, valid, test} pickle -> masked, normalised tensors.

    mode='binary' applies the standard CMU-MOSI / CMU-MOSEI non-zero protocol used for the
    Acc-2 and weighted-F1 columns: clips with sentiment intensity exactly 0 are removed and
    the remainder are labelled negative (0) / positive (1).
    mode='7class' retains every clip and predicts round(intensity) over [-3, 3].

    Each batch carries the raw BERT token ids alongside the pre-extracted features, so the
    text branch can either consume frozen vectors or fine-tune BERT end to end.
    """

    def __init__(self, data, mode="binary", consume=False, keep_text_features=True):
        assert mode in ("binary", "7class")
        self.mode = mode
        self.num_classes = 2 if mode == "binary" else 7
        self.keep_text_features = keep_text_features
        self.splits = {}
        self.mod_keep = np.ones(N_MOD, dtype=np.float32)

        for split in ("train", "valid", "test"):
            d = data[split]
            bert = np.ascontiguousarray(d["text_bert"], dtype=np.int64)     # (N, 3, T)
            audio = np.ascontiguousarray(d["audio"], dtype=np.float32)      # (N, T, Fa)
            vision = np.ascontiguousarray(d["vision"], dtype=np.float32)    # (N, T, Fv)
            y = np.ascontiguousarray(d["regression_labels"], dtype=np.float32).reshape(-1)
            if keep_text_features:
                text = np.ascontiguousarray(d["text"], dtype=np.float32)    # (N, T, 768)
            else:
                text = np.zeros((len(y), 1, 1), dtype=np.float32)           # placeholder

            for arr in (text, audio, vision):
                np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            np.clip(audio, -50.0, 50.0, out=audio)
            np.clip(vision, -50.0, 50.0, out=vision)

            mask = bert[:, 1, :].astype(np.float32)                         # 1 = real token

            if mode == "binary":
                sel = y != 0
                text, audio, vision = text[sel], audio[sel], vision[sel]
                bert, mask, y = bert[sel], mask[sel], y[sel]
                label = (y > 0).astype(np.int64)
            else:
                label = (np.clip(np.round(y), -3, 3) + 3).astype(np.int64)

            self.splits[split] = dict(text=text, audio=audio, vision=vision, bert=bert,
                                      mask=mask, label=label, score=y)
            if consume:
                data[split] = None
                del d
                gc.collect()

        self._normalise()
        tr = self.splits["train"]
        self.dims = dict(text=768 if not keep_text_features else tr["text"].shape[-1],
                         audio=tr["audio"].shape[-1],
                         vision=tr["vision"].shape[-1])
        self.seq_len = tr["mask"].shape[1]

    def _normalise(self):
        """z-score audio and vision using train statistics over valid time steps only."""
        tr = self.splits["train"]
        for key in ("audio", "vision"):
            x, m = tr[key], tr["mask"][..., None]
            n = float(m.sum()) + 1e-8
            mean = (x * m).sum(axis=(0, 1)) / n
            var = (((x - mean) ** 2) * m).sum(axis=(0, 1)) / n
            std = np.sqrt(var) + 1e-6
            for split in self.splits:
                s = self.splits[split]
                s[key] = (((s[key] - mean) / std) * s["mask"][..., None]).astype(np.float32)

    def class_weights(self):
        """Inverse-frequency weights for the weighted cross entropy of eq. (5)."""
        counts = np.bincount(self.splits["train"]["label"],
                             minlength=self.num_classes).astype(np.float64)
        counts = np.maximum(counts, 1.0)
        return torch.tensor(counts.sum() / (self.num_classes * counts), dtype=torch.float32)

    def loader(self, split, batch_size, shuffle=False, generator=None):
        s = self.splits[split]
        n = len(s["label"])
        keep = np.tile(self.mod_keep, (n, 1))
        ds = TensorDataset(torch.from_numpy(s["text"]), torch.from_numpy(s["audio"]),
                           torch.from_numpy(s["vision"]), torch.from_numpy(s["bert"]),
                           torch.from_numpy(s["mask"]), torch.from_numpy(keep),
                           torch.from_numpy(s["label"]))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False,
                          num_workers=0, generator=generator)

    def with_modalities(self, keep):
        """Clone that suppresses the modalities outside `keep`. All arrays are shared."""
        keep = set(keep)
        assert keep and keep <= set(MODALITIES)
        clone = object.__new__(MMDataset)
        clone.__dict__.update(self.__dict__)
        clone.mod_keep = np.array([1.0 if m in keep else 0.0 for m in MODALITIES],
                                  dtype=np.float32)
        return clone

    def summary(self):
        return [(split, len(self.splits[split]["label"]),
                 np.bincount(self.splits[split]["label"],
                             minlength=self.num_classes).tolist())
                for split in ("train", "valid", "test")]


# ======================================================================================
# building blocks
# ======================================================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class ResidualBlock1D(nn.Module):
    """ResNet basic block over the temporal axis."""

    def __init__(self, ch, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(ch, ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(ch)
        self.conv2 = nn.Conv1d(ch, ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        r = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.drop(x)
        x = self.bn2(self.conv2(x))
        return F.relu(x + r)


def _encoder_layer(d_model, n_heads, dropout):
    return nn.TransformerEncoderLayer(
        d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model, dropout=dropout,
        activation="gelu", batch_first=True, norm_first=True)


class _StackedTransformer(nn.Module):
    """L transformer layers exposing every layer output, one per hierarchy level."""

    def __init__(self, d_model, n_heads, n_levels, dropout):
        super().__init__()
        self.layers = nn.ModuleList(
            [_encoder_layer(d_model, n_heads, dropout) for _ in range(n_levels)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, pad_mask):
        outs = []
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=pad_mask)
            outs.append(self.norm(x))
        return outs


class TextFrontend(nn.Module):
    """Supplies the token-level text sequence.

    finetune=False consumes the pre-extracted BERT vectors shipped with the dataset.
    finetune=True runs a trainable BERT over the stored token ids, which lets the
    language stream adapt to the sentiment task instead of staying fixed.
    """

    def __init__(self, finetune=False, bert_name=BERT_NAME):
        super().__init__()
        self.finetune = finetune
        if finetune:
            from transformers import BertModel
            # transformers 5 dropped the bare "bert-base-uncased" alias, so fall back to
            # the canonical namespaced id (which older releases also accept).
            try:
                self.bert = BertModel.from_pretrained(bert_name)
            except OSError:
                if "/" in bert_name:
                    raise
                self.bert = BertModel.from_pretrained("google-bert/" + bert_name)
            self.out_dim = self.bert.config.hidden_size
        else:
            self.bert = None
            self.out_dim = 768

    def forward(self, text, bert):
        if self.bert is None:
            return text
        out = self.bert(input_ids=bert[:, 0], attention_mask=bert[:, 1],
                        token_type_ids=bert[:, 2])
        return out.last_hidden_state


class TextEncoder(nn.Module):
    def __init__(self, d_in, d_model, n_heads, n_levels, dropout, seq_len,
                 finetune=False, bert_name=BERT_NAME):
        super().__init__()
        self.frontend = TextFrontend(finetune, bert_name)
        self.proj = nn.Sequential(nn.Linear(self.frontend.out_dim, d_model),
                                  nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))
        self.pos = PositionalEncoding(d_model, seq_len)
        self.tr = _StackedTransformer(d_model, n_heads, n_levels, dropout)

    def forward(self, text, bert, pad_mask):
        return self.tr(self.pos(self.proj(self.frontend(text, bert))), pad_mask)


class VisionEncoder(nn.Module):
    """Transformer-enhanced ResNet over the visual feature sequence."""

    def __init__(self, d_in, d_model, n_heads, n_levels, dropout, seq_len):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(d_in, d_model, 1, bias=False),
                                  nn.BatchNorm1d(d_model), nn.ReLU(inplace=True))
        self.blocks = nn.Sequential(ResidualBlock1D(d_model, dropout),
                                    ResidualBlock1D(d_model, dropout))
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.pos = PositionalEncoding(d_model, seq_len)
        self.tr = _StackedTransformer(d_model, n_heads, n_levels, dropout)

    def forward(self, x, pad_mask):
        h = self.blocks(self.stem(x.transpose(1, 2))).transpose(1, 2)
        return self.tr(self.pos(self.drop(self.norm(h))), pad_mask)


class AudioEncoder(nn.Module):
    """Acoustic branch: X in R^{TxF} -> 2D-CNN -> BiLSTM -> Transformer."""

    def __init__(self, d_in, d_model, n_heads, n_levels, dropout, seq_len):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(True),
            nn.Conv2d(16, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(True))
        self.proj = nn.Sequential(nn.Linear(32 * d_in, d_model), nn.LayerNorm(d_model),
                                  nn.GELU(), nn.Dropout(dropout))
        self.bilstm = nn.LSTM(d_model, d_model // 2, batch_first=True, bidirectional=True)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.pos = PositionalEncoding(d_model, seq_len)
        self.tr = _StackedTransformer(d_model, n_heads, n_levels, dropout)

    def forward(self, x, pad_mask):
        h = self.cnn(x.unsqueeze(1))
        b, c, t, f = h.shape
        h = self.proj(h.permute(0, 2, 1, 3).reshape(b, t, c * f))
        h, _ = self.bilstm(h)
        return self.tr(self.pos(self.drop(self.norm(h))), pad_mask)


# ======================================================================================
# hierarchical attention
# ======================================================================================
class AttnPool(nn.Module):
    """Level 1: low-level attention over tokens, frames and segments."""

    def __init__(self, d_model):
        super().__init__()
        self.W = nn.Linear(d_model, d_model)
        self.u = nn.Linear(d_model, 1, bias=False)

    def forward(self, h, pad_mask):
        score = self.u(torch.tanh(self.W(h))).squeeze(-1)
        score = score.masked_fill(pad_mask, torch.finfo(score.dtype).min)
        w = torch.softmax(score, dim=1).unsqueeze(-1)
        return (h * w).sum(dim=1), w.squeeze(-1)


class CrossModalBlock(nn.Module):
    """Level 2: each modality is refined by attending over the others."""

    def __init__(self, d_model, n_heads, n_mod, dropout):
        super().__init__()
        self.n_mod = n_mod
        self.attn = nn.ModuleList([
            nn.ModuleList([nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                                 batch_first=True)
                           for _ in range(n_mod - 1)]) for _ in range(n_mod)])
        self.norm1 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_mod)])
        self.norm2 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_mod)])
        self.ffn = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Dropout(dropout),
                          nn.Linear(2 * d_model, d_model), nn.Dropout(dropout))
            for _ in range(n_mod)])

    def forward(self, hs, pad_mask):
        out = []
        for i in range(self.n_mod):
            q = self.norm1[i](hs[i])
            acc, k = 0.0, 0
            for j in range(self.n_mod):
                if i == j:
                    continue
                ctx, _ = self.attn[i][k](q, hs[j], hs[j], key_padding_mask=pad_mask,
                                         need_weights=False)
                acc = acc + ctx
                k += 1
            h = hs[i] + acc / (self.n_mod - 1)
            out.append(h + self.ffn[i](self.norm2[i](h)))
        return out


class ModalityAttention(nn.Module):
    """eq. (2): f^(l) = sum_m alpha_m^(l) h_m^(l)."""

    def __init__(self, d_model):
        super().__init__()
        self.W = nn.Linear(d_model, d_model)
        self.u = nn.Linear(d_model, 1, bias=False)

    def forward(self, gs, keep=None):
        g = torch.stack(gs, dim=1)                                   # (B, M, D)
        score = self.u(torch.tanh(self.W(g))).squeeze(-1)            # (B, M)
        if keep is not None:                                         # suppressed modality
            score = score.masked_fill(keep < 0.5, torch.finfo(score.dtype).min)
        alpha = torch.softmax(score, dim=1)
        return (g * alpha.unsqueeze(-1)).sum(dim=1), alpha


class LevelAttention(nn.Module):
    """eq. (3): beta_l = softmax(u^T tanh(W_l f^(l)))  ->  F = sum_l beta_l f^(l)."""

    def __init__(self, d_model, n_levels):
        super().__init__()
        self.W = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(n_levels)])
        self.u = nn.Linear(d_model, 1, bias=False)

    def forward(self, fs):
        scored = torch.cat([self.u(torch.tanh(W(f))) for W, f in zip(self.W, fs)], dim=1)
        beta = torch.softmax(scored, dim=1)
        return (torch.stack(fs, dim=1) * beta.unsqueeze(-1)).sum(dim=1), beta


def _encode(model, text, audio, vision, bert, pad, keep):
    """Runs the three branches and suppresses modalities whose keep flag is 0."""
    hs = [model.text_enc(text, bert, pad), model.audio_enc(audio, pad),
          model.vision_enc(vision, pad)]
    for m in range(N_MOD):
        g = keep[:, m].view(-1, 1, 1)
        hs[m] = [h * g for h in hs[m]]
    return hs


class HAF(nn.Module):
    """Hierarchical Attention Fusion network."""

    def __init__(self, dims, num_classes, seq_len, d_model=128, n_heads=4, n_levels=3,
                 dropout=0.2, finetune_bert=False, bert_name=BERT_NAME):
        super().__init__()
        self.n_levels = n_levels
        self.text_enc = TextEncoder(dims["text"], d_model, n_heads, n_levels, dropout,
                                    seq_len, finetune_bert, bert_name)
        self.audio_enc = AudioEncoder(dims["audio"], d_model, n_heads, n_levels, dropout,
                                      seq_len)
        self.vision_enc = VisionEncoder(dims["vision"], d_model, n_heads, n_levels,
                                        dropout, seq_len)
        self.cross = nn.ModuleList(
            [CrossModalBlock(d_model, n_heads, N_MOD, dropout) for _ in range(n_levels)])
        self.pool = nn.ModuleList(
            [nn.ModuleList([AttnPool(d_model) for _ in range(N_MOD)])
             for _ in range(n_levels)])
        self.mod_attn = nn.ModuleList([ModalityAttention(d_model) for _ in range(n_levels)])
        self.level_attn = LevelAttention(d_model, n_levels)
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model), nn.Dropout(dropout),
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, num_classes))

    def forward(self, text, audio, vision, bert, mask, keep, return_attn=False):
        pad = mask < 0.5
        hs = _encode(self, text, audio, vision, bert, pad, keep)

        fs, alphas = [], []
        for l in range(self.n_levels):
            refined = self.cross[l]([hs[m][l] for m in range(N_MOD)], pad)
            pooled = [self.pool[l][m](refined[m], pad)[0] for m in range(N_MOD)]
            f, alpha = self.mod_attn[l](pooled, keep)
            fs.append(f)
            alphas.append(alpha)

        fused, beta = self.level_attn(fs)
        logits = self.classifier(fused)
        if return_attn:
            return logits, torch.stack(alphas, dim=1), beta
        return logits


class CrossAttentionModel(nn.Module):
    """Cross-attention reference models.

    refine=None     - every stream is refined by the others
    refine='audio'  - only the acoustic stream is refined
    refine='vision' - only the visual stream is refined
    """

    def __init__(self, dims, num_classes, seq_len, d_model=128, n_heads=4, n_levels=3,
                 dropout=0.2, refine=None, finetune_bert=False,
                 bert_name=BERT_NAME):
        super().__init__()
        assert refine in (None, "audio", "vision")
        self.refine = refine
        self.text_enc = TextEncoder(dims["text"], d_model, n_heads, n_levels, dropout,
                                    seq_len, finetune_bert, bert_name)
        self.audio_enc = AudioEncoder(dims["audio"], d_model, n_heads, n_levels, dropout,
                                      seq_len)
        self.vision_enc = VisionEncoder(dims["vision"], d_model, n_heads, n_levels,
                                        dropout, seq_len)
        self.cross = CrossModalBlock(d_model, n_heads, N_MOD, dropout)
        self.pool = nn.ModuleList([AttnPool(d_model) for _ in range(N_MOD)])
        self.classifier = nn.Sequential(
            nn.LayerNorm(N_MOD * d_model), nn.Dropout(dropout),
            nn.Linear(N_MOD * d_model, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, num_classes))

    def forward(self, text, audio, vision, bert, mask, keep):
        pad = mask < 0.5
        hs = [h[-1] for h in _encode(self, text, audio, vision, bert, pad, keep)]
        refined = self.cross(hs, pad)
        if self.refine == "audio":
            hs = [hs[0], refined[1], hs[2]]
        elif self.refine == "vision":
            hs = [hs[0], hs[1], refined[2]]
        else:
            hs = refined
        pooled = [self.pool[i](hs[i], pad)[0] * keep[:, i].view(-1, 1)
                  for i in range(N_MOD)]
        return self.classifier(torch.cat(pooled, dim=-1))


class CNNLSTM(nn.Module):
    """CNN-LSTM reference model."""

    def __init__(self, dims, num_classes, seq_len, d_model=128, dropout=0.2,
                 finetune_bert=False, bert_name=BERT_NAME, **kw):
        super().__init__()
        self.frontend = TextFrontend(finetune_bert, bert_name)
        in_dims = (self.frontend.out_dim, dims["audio"], dims["vision"])
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv1d(d, d_model, 3, padding=1), nn.ReLU(inplace=True),
                          nn.Conv1d(d_model, d_model, 3, padding=1), nn.ReLU(inplace=True))
            for d in in_dims])
        self.lstms = nn.ModuleList(
            [nn.LSTM(d_model, d_model, batch_first=True) for _ in range(N_MOD)])
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(N_MOD * d_model, d_model), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(d_model, num_classes))

    def forward(self, text, audio, vision, bert, mask, keep):
        lens = mask.sum(dim=1).clamp(min=1).long()
        seqs = (self.frontend(text, bert), audio, vision)
        feats = []
        for i, x in enumerate(seqs):
            h = self.branches[i](x.transpose(1, 2)).transpose(1, 2)
            h, _ = self.lstms[i](h)
            idx = (lens - 1).view(-1, 1, 1).expand(-1, 1, h.size(-1))
            feats.append(h.gather(1, idx).squeeze(1) * keep[:, i].view(-1, 1))
        return self.classifier(torch.cat(feats, dim=-1))


MODEL_ZOO = {
    "CNN-LSTM": lambda **kw: CNNLSTM(**kw),
    "Cross Attention model": lambda **kw: CrossAttentionModel(refine=None, **kw),
    "Cross-Attention-Refined Audio": lambda **kw: CrossAttentionModel(refine="audio", **kw),
    "Cross-Attention-Refined Image": lambda **kw: CrossAttentionModel(refine="vision", **kw),
    "Hierarchical Attention Fusion (HAF)": lambda **kw: HAF(**kw),
}


def build_model(name, dims, num_classes, seq_len, cfg):
    kw = dict(dims=dims, num_classes=num_classes, seq_len=seq_len,
              d_model=cfg["d_model"], dropout=cfg["dropout"],
              finetune_bert=cfg.get("finetune_bert", False),
              bert_name=cfg.get("bert_name", BERT_NAME))
    if name != "CNN-LSTM":
        kw.update(n_heads=cfg["n_heads"], n_levels=cfg["n_levels"])
    return MODEL_ZOO[name](**kw)


# ======================================================================================
# loss
# ======================================================================================
class HybridLoss(nn.Module):
    """Weighted cross entropy of eq. (5), optionally blended with a focal term."""

    def __init__(self, class_weights=None, gamma=2.0, focal_ratio=0.0, label_smoothing=0.0):
        super().__init__()
        if class_weights is None:
            self.w = None
        else:
            self.register_buffer("w", class_weights)
        self.gamma = gamma
        self.focal_ratio = focal_ratio
        self.label_smoothing = label_smoothing

    def forward(self, logits, target):
        logp = F.log_softmax(logits, dim=-1)
        wce = F.nll_loss(logp, target, weight=self.w, reduction="none")
        if self.label_smoothing > 0:
            wce = (1 - self.label_smoothing) * wce - self.label_smoothing * logp.mean(-1)
        if self.focal_ratio <= 0:
            return wce.mean()
        pt = logp.gather(1, target.view(-1, 1)).squeeze(1).exp().clamp(1e-6, 1.0)
        focal = ((1.0 - pt) ** self.gamma) * wce
        return ((1 - self.focal_ratio) * wce + self.focal_ratio * focal).mean()


# ======================================================================================
# metrics
# ======================================================================================
def _metrics(y_true, y_pred, num_classes):
    from sklearn.metrics import accuracy_score, f1_score
    out = dict(accuracy=accuracy_score(y_true, y_pred) * 100.0,
               f1=f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100.0)
    if num_classes == 2:
        out["f1_macro"] = f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0
    return out


@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    model.eval()
    preds, trues = [], []
    for text, audio, vision, bert, mask, keep, y in loader:
        logits = model(text.to(device), audio.to(device), vision.to(device),
                       bert.to(device), mask.to(device), keep.to(device))
        preds.append(logits.argmax(dim=-1).cpu().numpy())
        trues.append(y.numpy())
    return _metrics(np.concatenate(trues), np.concatenate(preds), num_classes)


# ======================================================================================
# training
# ======================================================================================
DEFAULT_CFG = dict(d_model=128, n_heads=4, n_levels=3, dropout=0.1, lr=1e-3, bert_lr=2e-5,
                   weight_decay=1e-2, batch_size=32, epochs=20, patience=8, min_epochs=5,
                   val_smooth=3, grad_clip=1.0, gamma=2.0, focal_ratio=0.0,
                   label_smoothing=0.0, use_class_weights=True, modality_dropout=0.1,
                   finetune_bert=True, bert_name=BERT_NAME)


def _apply_modality_dropout(keep, p):
    """Suppress one randomly chosen present modality per sample with probability p."""
    if p <= 0:
        return keep
    b = keep.size(0)
    hit = torch.rand(b, device=keep.device) < p
    which = torch.randint(0, N_MOD, (b,), device=keep.device)
    drop = F.one_hot(which, N_MOD).to(keep.dtype) * hit.unsqueeze(1).to(keep.dtype)
    return keep * (1.0 - drop)


def _param_groups(model, cfg):
    """BERT weights need a much smaller step than the randomly initialised fusion stack."""
    bert, other = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (bert if ".bert." in name or name.startswith("bert.") else other).append(p)
    groups, max_lr = [{"params": other, "lr": cfg["lr"]}], [cfg["lr"]]
    if bert:
        groups.append({"params": bert, "lr": cfg["bert_lr"]})
        max_lr.append(cfg["bert_lr"])
    return groups, max_lr


def train_model(name, ds, cfg, device, seed=1111, verbose=True):
    set_seed(seed)
    g = torch.Generator()
    g.manual_seed(seed)
    tr = ds.loader("train", cfg["batch_size"], shuffle=True, generator=g)
    va = ds.loader("valid", cfg["batch_size"] * 2)
    te = ds.loader("test", cfg["batch_size"] * 2)

    model = build_model(name, ds.dims, ds.num_classes, ds.seq_len, cfg).to(device)
    weights = ds.class_weights().to(device) if cfg.get("use_class_weights", True) else None
    crit = HybridLoss(weights, cfg["gamma"], cfg["focal_ratio"],
                      cfg["label_smoothing"]).to(device)
    groups, max_lr = _param_groups(model, cfg)
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=max_lr, total_steps=cfg["epochs"] * max(1, len(tr)), pct_start=0.2)

    mod_drop = cfg.get("modality_dropout", 0.0)
    smooth_k = max(1, int(cfg.get("val_smooth", 1)))
    min_epochs = int(cfg.get("min_epochs", 0))

    best_val, best_state, best_epoch, epoch_times, val_hist = -1.0, None, -1, [], []
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        model.train()
        total, n = 0.0, 0
        for text, audio, vision, bert, mask, keep, y in tr:
            text, audio, vision = text.to(device), audio.to(device), vision.to(device)
            bert, mask = bert.to(device), mask.to(device)
            keep, y = keep.to(device), y.to(device)
            keep = _apply_modality_dropout(keep, mod_drop)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(text, audio, vision, bert, mask, keep), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            sched.step()
            total += loss.item() * y.size(0)
            n += y.size(0)
        epoch_times.append(time.time() - t0)

        vm = evaluate(model, va, device, ds.num_classes)
        val_hist.append(0.5 * (vm["accuracy"] + vm["f1"]))
        # The validation split is small, so a trailing mean is a far more stable
        # selection signal than any single epoch's score.
        score = float(np.mean(val_hist[-smooth_k:]))
        if score > best_val:
            best_val, best_epoch = score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if verbose and (epoch % 5 == 0 or epoch == 1):
            print("    epoch %3d/%d  loss %.4f  val_acc %.2f  val_f1 %.2f  (%.1fs)"
                  % (epoch, cfg["epochs"], total / max(n, 1), vm["accuracy"], vm["f1"],
                     epoch_times[-1]))
        if epoch >= min_epochs and epoch - best_epoch >= cfg["patience"]:
            if verbose:
                print("    early stop at epoch %d (best %d)" % (epoch, best_epoch))
            break

    model.load_state_dict(best_state)
    tm = evaluate(model, te, device, ds.num_classes)
    tm.update(best_epoch=best_epoch, sec_per_epoch=float(np.mean(epoch_times)),
              epochs_run=len(epoch_times),
              params_M=sum(p.numel() for p in model.parameters()) / 1e6)
    return model, tm


def run_experiment(ds, cfg, device, models=None, seeds=(1111, 2222, 3333), verbose=True):
    models = models or list(MODEL_ZOO.keys())
    results = {}
    for name in models:
        runs = []
        for seed in seeds:
            if verbose:
                print("  [%s] seed=%d" % (name, seed))
            model, m = train_model(name, ds, cfg, device, seed=seed, verbose=verbose)
            runs.append(m)
            if verbose:
                print("    -> test acc %.2f  f1 %.2f  (%.1fs/epoch, %.1fM params)"
                      % (m["accuracy"], m["f1"], m["sec_per_epoch"], m["params_M"]))
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        agg = {k: (float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs])))
               for k in ("accuracy", "f1")}
        agg.update(sec_per_epoch=float(np.mean([r["sec_per_epoch"] for r in runs])),
                   params_M=runs[0]["params_M"], runs=runs)
        results[name] = agg
    return results
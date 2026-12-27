# -*- coding: utf-8 -*-
"""
p1_finetune_torch.py - limited fine-tuning baseline (Reviewer 2, comment 2.3), on the GPU
with PyTorch. Same model and settings as train_cv.py, on the same component split and
inner-validation rule as p1_rerun_heads.py:

  VGG16 (ImageNet), blocks 1-4 frozen, block 5 trained
  GAP -> BN -> Dense(512) ReLU -> Drop(0.4) -> BN -> Dense(256) ReLU -> Drop(0.3) -> 1 (sigmoid)
  RMSprop lr 0.001 (rho 0.9, eps 1e-7 as in Keras), batch 32, binary cross-entropy with
  balanced class weights from training slices, early stopping on validation loss
  (patience 15, best weights kept), ReduceLROnPlateau (0.5, patience 7), max 100 epochs
  augmentation on training images only: horizontal + vertical flip, rotation +-15 deg,
  zoom +-10%, brightness +-10% of the range (as train_cv.py)
  input normalisation: torchvision ImageNet mean / std (what these weights expect)

Run with the Python that has PyTorch (the Paper 2 one), from D:\\PHD\\2026\\Source_Code:
  python p1_finetune_torch.py --cache images.npy --cache-split split_cv5.csv
         --split split_cv5_dedup.csv --groups-split reruns/split_group.csv --out reruns

Predictions are appended to <out>/preds_finetune.csv in the format of preds.csv
(run = finetune, backbone = vgg16_ft); p1_eval_reruns.py reads both files.
Stop and restart at any time: finished seed x fold combinations are skipped.
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn

N_FOLDS = 5
VAL_FRACTION = 0.15
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def inner_val(u, seed, k):
    """Identical to p1_rerun_heads.py: 15% of tumor and of non-tumor units, >= 1 each."""
    rng = np.random.default_rng(seed * 100 + k)
    val_units = set()
    for lab in (0, 1):
        ids = np.array(sorted(u[u == lab].index))
        rng.shuffle(ids)
        val_units |= set(ids[:max(1, int(round(VAL_FRACTION * len(ids))))])
    return val_units


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        import torchvision
        import os
        w = None if os.environ.get("P1_TEST_NOWEIGHTS") else "IMAGENET1K_V1"
        vgg = torchvision.models.vgg16(weights=w)
        self.features = vgg.features            # index 24-30 = block 5
        for idx, layer in enumerate(self.features):
            for p in layer.parameters():
                p.requires_grad = idx >= 24
        self.head = nn.Sequential(
            nn.BatchNorm1d(512), nn.Linear(512, 512), nn.ReLU(), nn.Dropout(0.4),
            nn.BatchNorm1d(512), nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 1))

    def forward(self, x):
        x = self.features(x)
        x = x.mean(dim=(2, 3))                  # global average pooling
        return self.head(x).squeeze(1)


def to_input(batch_u8, device, augment, gen):
    """uint8 (B, 224, 224) grayscale -> normalised (B, 3, 224, 224) float."""
    x = torch.from_numpy(np.ascontiguousarray(batch_u8)).to(device).float().unsqueeze(1)
    if augment:
        B = x.shape[0]
        hf = torch.rand(B, device=device, generator=gen) < 0.5
        vf = torch.rand(B, device=device, generator=gen) < 0.5
        x = torch.where(hf.view(B, 1, 1, 1), x.flip(3), x)
        x = torch.where(vf.view(B, 1, 1, 1), x.flip(2), x)
        ang = (torch.rand(B, device=device, generator=gen) * 2 - 1) * math.radians(15)
        zoom = 1 + (torch.rand(B, device=device, generator=gen) * 2 - 1) * 0.10
        cos, sin = torch.cos(ang) / zoom, torch.sin(ang) / zoom
        theta = torch.stack([torch.stack([cos, -sin, torch.zeros_like(cos)], 1),
                             torch.stack([sin, cos, torch.zeros_like(cos)], 1)], 1)
        grid = Fn.affine_grid(theta, x.shape, align_corners=False)
        x = Fn.grid_sample(x, grid, padding_mode="zeros", align_corners=False)
        shift = (torch.rand(B, 1, 1, 1, device=device, generator=gen) * 2 - 1) * 0.10 * 255
        x = (x + shift).clamp(0, 255)
    x = (x / 255.0).repeat(1, 3, 1, 1)
    return (x - MEAN.to(device)) / STD.to(device)


def predict(model, imgs, idx, device, bs=64):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        for s in range(0, len(idx), bs):
            out.append(torch.sigmoid(model(to_input(imgs[idx[s:s + bs]], device, False, None)))
                       .float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def val_loss(model, imgs, idx, y, device, bs=64):
    p = np.clip(predict(model, imgs, idx, device, bs), 1e-7, 1 - 1e-7)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def train_fold(imgs, tr_idx, ytr, va_idx, yva, seed, device, epochs, batch):
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    model = Net().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.RMSprop(params, lr=1e-3, alpha=0.9, eps=1e-7)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=7)
    n0, n1 = int((ytr == 0).sum()), int((ytr == 1).sum())
    w = {0: len(ytr) / (2.0 * n0), 1: len(ytr) / (2.0 * n1)}
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    best, best_state, wait = float("inf"), None, 0
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(tr_idx))
        t0 = time.time()
        for s in range(0, len(order), batch):
            b = order[s:s + batch]
            if len(b) < 2:
                continue
            x = to_input(imgs[tr_idx[b]], device, True, gen)
            y = torch.from_numpy(ytr[b]).float().to(device)
            sw = torch.where(y > 0.5, torch.tensor(w[1], device=device),
                             torch.tensor(w[0], device=device))
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logit = model(x)
            loss = (Fn.binary_cross_entropy_with_logits(logit.float(), y, reduction="none") * sw).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        vl = val_loss(model, imgs, va_idx, yva, device)
        sched.step(vl)
        print(f"    epoch {ep + 1:3d}  val loss {vl:.4f}  ({time.time() - t0:.0f} s)", flush=True)
        if vl < best - 1e-6:
            best, wait = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 15:
                break
    model.load_state_dict(best_state)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="images.npy")
    ap.add_argument("--cache-split", default="split_cv5.csv", dest="cache_split")
    ap.add_argument("--split", default="split_cv5_dedup.csv")
    ap.add_argument("--groups-split", default="reruns/split_group.csv", dest="groups_split",
                    help="split_group.csv written by p1_rerun_heads.py (patient_id, unit, fold)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default="reruns")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else
                                 "  WARNING: no GPU - this will be very slow"))

    imgs = np.load(a.cache, mmap_mode="r")
    cs = pd.read_csv(a.cache_split).reset_index(drop=True)
    if len(cs) != len(imgs):
        raise SystemExit(f"cache has {len(imgs)} rows, cache-split has {len(cs)}")
    pos = pd.Series(cs.index.values, index=cs.filepath.values)
    S = pd.read_csv(a.split).reset_index(drop=True)
    S["patient_id"] = S.patient_id.astype(str)
    G = pd.read_csv(a.groups_split)
    G["patient_id"] = G.patient_id.astype(str)
    G = G.set_index("patient_id")
    S["fold"] = S.patient_id.map(G.fold)
    S["unit"] = S.patient_id.map(G.unit)
    if S.fold.isna().any():
        raise SystemExit("some slices have no fold in --groups-split")
    S["row"] = pos.loc[S.filepath].values
    print(f"{len(S)} slices, {S.patient_id.nunique()} groups; loading images ...")
    imgs = np.asarray(imgs[S.row.values])       # (n, 224, 224) uint8, rows follow S
    S["row"] = np.arange(len(S))

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    pf = out / "preds_finetune.csv"
    done = set()
    if pf.exists():
        old = pd.read_csv(pf, usecols=["seed", "fold"])
        done = set(map(tuple, old.drop_duplicates().values.tolist()))

    for seed in a.seeds:
        for k in range(N_FOLDS):
            if (seed, k) in done:
                continue
            print(f"\nseed {seed}  fold {k}")
            pool = S[S.fold != k]
            vu = inner_val(pool.groupby("unit").label.max(), seed, k)
            tr = pool[~pool.unit.isin(vu)]
            va = pool[pool.unit.isin(vu)]
            te = S[S.fold == k]
            assert not (set(tr.patient_id) & set(va.patient_id))
            assert not (set(tr.patient_id) & set(te.patient_id))
            print(f"  train {len(tr)} slices / {tr.patient_id.nunique()} groups, "
                  f"val {len(va)} / {va.patient_id.nunique()}, test {len(te)} / {te.patient_id.nunique()}")
            model = train_fold(imgs, tr.row.values, tr.label.values.astype("float32"),
                               va.row.values, va.label.values.astype("float32"),
                               seed, device, a.epochs, a.batch)
            rows = []
            for part, d in (("val", va), ("test", te)):
                o = d[["filepath", "patient_id", "label"]].copy()
                o["y_prob"] = predict(model, imgs, d.row.values, device)
                o["part"], o["fold"] = part, k
                o.insert(0, "seed", seed); o.insert(0, "backbone", "vgg16_ft")
                o.insert(0, "run", "finetune")
                o["diagnosis"] = d.diagnosis.values if "diagnosis" in d else ""
                rows.append(o)
            res = pd.concat(rows)
            res.to_csv(pf, mode="a", header=not pf.exists(), index=False)
            t = res[res.part == "test"]
            from_auc = _auc(t.label.values, t.y_prob.values)
            print(f"  fold {k} test slice AUC {from_auc:.3f}")
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    print(f"\nDone: {pf}. Next: python p1_eval_reruns.py --out {a.out}")


def _auc(y, p):
    """Rank AUC without scikit-learn."""
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    r = pd.Series(p).rank().values
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
p1_extra_models.py - two extra baselines on the cached frozen features (Reviewer 2,
comment 2.3), on the same component split and inner-validation rule as p1_rerun_heads.py:

  extra_lr  : L2-regularised logistic regression per slice. Features standardised with
              training-slice statistics only; the L2 strength is chosen on the inner
              validation patients (lowest validation log-loss) from 1e-4 ... 1;
              balanced class weights from training slices.
  extra_mil : gated-attention multiple-instance model (Ilse et al., 2018): one prediction
              per patient group from all its slices. 128 hidden units, 64 attention units,
              dropout 0.25, Adam lr 1e-4, weight decay 1e-4, balanced class weights over
              groups, early stopping on validation loss (patience 15), max 200 epochs.
              The group score is written to every slice of the group, so its patient-level
              metrics are meaningful; its slice-level metrics are not.

Run with the Python that has PyTorch (CPU is enough), in D:\\PHD\\2026\\Source_Code:
  python p1_extra_models.py --feat vgg16=features_dedup.npy
         --feat resnet50=features_resnet50_dedup.npy --feat densenet121=features_densenet121_dedup.npy
         --split split_cv5_dedup.csv --groups-split reruns/split_group.csv --out reruns

Writes <out>/preds_extra.csv (format of preds.csv); p1_eval_reruns.py reads it.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn

N_FOLDS = 5
VAL_FRACTION = 0.15
L2_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def inner_val(u, seed, k):
    rng = np.random.default_rng(seed * 100 + k)
    val_units = set()
    for lab in (0, 1):
        ids = np.array(sorted(u[u == lab].index))
        rng.shuffle(ids)
        val_units |= set(ids[:max(1, int(round(VAL_FRACTION * len(ids))))])
    return val_units


def logloss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


# ----------------------------------------------------------------------------- LR
def fit_lr(X, y, l2, seed):
    torch.manual_seed(seed)
    X = torch.from_numpy(X).float()
    yt = torch.from_numpy(y).float()
    n0, n1 = (y == 0).sum(), (y == 1).sum()
    sw = torch.where(yt > 0.5, torch.tensor(len(y) / (2.0 * n1)), torch.tensor(len(y) / (2.0 * n0)))
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (Fn.binary_cross_entropy_with_logits(X @ w + b, yt, reduction="none") * sw).mean() \
            + 0.5 * l2 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach(), b.detach()


def run_lr(F, R, tr, va, te, seed):
    mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
    Z = (F - mu) / sd
    ytr, yva = R.label.values[tr], R.label.values[va]
    best = None
    for l2 in L2_GRID:
        w, b = fit_lr(Z[tr], ytr, l2, seed)
        pv = torch.sigmoid(torch.from_numpy(Z[va]).float() @ w + b).numpy()
        ll = logloss(yva, pv)
        if best is None or ll < best[0]:
            best = (ll, l2, w, b)
    _, l2, w, b = best
    pr = lambda idx: torch.sigmoid(torch.from_numpy(Z[idx]).float() @ w + b).numpy()
    return pr(va), pr(te), l2


# ----------------------------------------------------------------------------- MIL
class GatedAttentionMIL(nn.Module):
    def __init__(self, d, h=128, a=64, drop=0.25):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(drop))
        self.V = nn.Linear(h, a)
        self.U = nn.Linear(h, a)
        self.w = nn.Linear(a, 1)
        self.cls = nn.Linear(h, 1)

    def forward(self, x):                       # x: (n_slices, d)
        h = self.enc(x)
        att = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h)))
        att = torch.softmax(att, dim=0)
        return self.cls((att * h).sum(0)).squeeze()


def run_mil(F, R, tr, va, te, seed, epochs=200):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
    Z = torch.from_numpy((F - mu) / sd).float()

    def bags(idx):                               # R has a 0..n-1 index, so index = row
        d = R.iloc[idx]
        return [(p, torch.from_numpy(np.asarray(g.index)).long(), float(g.label.max()))
                for p, g in d.groupby("patient_id")]
    Btr, Bva, Bte = bags(tr), bags(va), bags(te)
    ytr = np.array([b[2] for b in Btr])
    wpos, wneg = len(ytr) / (2.0 * ytr.sum()), len(ytr) / (2.0 * (len(ytr) - ytr.sum()))
    model = GatedAttentionMIL(Z.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    rng = np.random.default_rng(seed)

    def score(B):
        model.eval()
        with torch.no_grad():
            return np.array([torch.sigmoid(model(Z[ix])).item() for _, ix, _ in B])

    best, state, wait = float("inf"), None, 0
    for ep in range(epochs):
        model.train()
        for i in rng.permutation(len(Btr)):
            _, ix, y = Btr[i]
            loss = Fn.binary_cross_entropy_with_logits(model(Z[ix]), torch.tensor(y)) * (wpos if y else wneg)
            opt.zero_grad()
            loss.backward()
            opt.step()
        vl = logloss(np.array([b[2] for b in Bva]), score(Bva))
        if vl < best - 1e-6:
            best, wait = vl, 0
            state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 15:
                break
    model.load_state_dict(state)

    def per_slice(B, idx):
        s = dict(zip([b[0] for b in B], score(B)))
        return R.patient_id.values[idx].astype(str), np.array([s[p] for p in R.patient_id.values[idx]])
    return per_slice(Bva, va)[1], per_slice(Bte, te)[1], ep + 1


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", action="append", required=True, help="name=features.npy")
    ap.add_argument("--split", default="split_cv5_dedup.csv")
    ap.add_argument("--groups-split", default="reruns/split_group.csv", dest="groups_split")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--models", nargs="+", default=["lr", "mil"])
    ap.add_argument("--out", default="reruns")
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    S = pd.read_csv(a.split)
    keep = set(S.filepath)
    diag = S.set_index("filepath").get("diagnosis")
    G = pd.read_csv(a.groups_split)
    G["patient_id"] = G.patient_id.astype(str)
    G = G.set_index("patient_id")
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    pf = out / "preds_extra.csv"
    done = set()
    if pf.exists():
        old = pd.read_csv(pf, usecols=["run", "backbone", "seed"])
        done = set(map(tuple, old.drop_duplicates().values.tolist()))

    for f in a.feat:
        name, path = f.split("=", 1)
        F = np.load(path)
        R = pd.read_csv(path.replace(".npy", ".csv"))
        if "aug_index" in R:
            m = (R.aug_index == 0).values
            F, R = F[m], R[m]
        m = R.filepath.isin(keep).values
        F, R = F[m].astype(np.float32), R[m].reset_index(drop=True)
        R["patient_id"] = R.patient_id.astype(str)
        R["fold"] = R.patient_id.map(G.fold).values
        R["unit"] = R.patient_id.map(G.unit).values
        print(f"{name}: {len(R)} slices, {F.shape[1]} features")
        for model in a.models:
            run = "extra_" + model
            for seed in a.seeds:
                if (run, name, seed) in done:
                    continue
                rows = []
                for k in range(N_FOLDS):
                    te = np.where(R.fold.values == k)[0]
                    pool = R[R.fold != k]
                    vu = inner_val(pool.groupby("unit").label.max(), seed, k)
                    va = np.where((R.fold.values != k) & R.unit.isin(vu).values)[0]
                    tr = np.where((R.fold.values != k) & ~R.unit.isin(vu).values)[0]
                    if model == "lr":
                        pv, pt, info = run_lr(F, R, tr, va, te, seed)
                    else:
                        pv, pt, info = run_mil(F, R, tr, va, te, seed)
                    for part, idx, p in (("val", va, pv), ("test", te, pt)):
                        o = R.iloc[idx][["filepath", "patient_id", "label"]].copy()
                        o["y_prob"] = p
                        o["part"], o["fold"] = part, k
                        rows.append(o)
                res = pd.concat(rows)
                res.insert(0, "seed", seed); res.insert(0, "backbone", name); res.insert(0, "run", run)
                res["diagnosis"] = res.filepath.map(diag).values if diag is not None else ""
                res.to_csv(pf, mode="a", header=not pf.exists(), index=False)
                t = res[res.part == "test"]
                pt_ = t.groupby("patient_id").agg(y=("label", "max"), p=("y_prob", "mean"))
                print(f"  {run:10s} {name:12s} seed {seed}: test patient AUC {_auc(pt_.y.values, pt_.p.values):.3f}")
    print(f"\nDone: {pf}. Next: python p1_eval_reruns.py --out {a.out}")


def _auc(y, p):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    r = pd.Series(p).rank().values
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
p1_oppoint_ci.py - 95% intervals for the slice-level operating points (Section 4.5).

For each run, backbone, seed and fold, the threshold is the one that reaches the target
sensitivity on that fold's inner-validation slices; it is applied to the fold's test
slices. Sensitivity, specificity and balanced accuracy are averaged over seeds, and
95% intervals come from the stratified bootstrap of whole groups used elsewhere
(2,000 resamples, same seed).

  python p1_oppoint_ci.py --preds ../results/preds.csv --out ../results/eval_oppoints_ci.csv
"""
import argparse

import numpy as np
import pandas as pd

TARGETS = (0.5, 0.8, 0.9)


def thr_for_sens(y, p, target):
    pos = np.sort(p[y == 1])[::-1]
    if len(pos) == 0:
        return 0.5
    k = int(np.ceil(target * len(pos))) - 1
    return float(pos[min(max(k, 0), len(pos) - 1)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="../results/preds.csv")
    ap.add_argument("--runs", default="group,group_aug,image,image_aug")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--out", default="../results/eval_oppoints_ci.csv")
    a = ap.parse_args()

    P = pd.read_csv(a.preds)
    P = P[P.run.isin(a.runs.split(","))]
    rows = []
    for (run, bb), D in P.groupby(["run", "backbone"]):
        test = D[D.part == "test"]
        groups = test.drop_duplicates("patient_id")[["patient_id", "label"]]
        gid = {g: i for i, g in enumerate(groups.patient_id)}
        rng = np.random.default_rng(2026)
        W = np.zeros((a.B, len(groups)))
        lab = groups.label.values
        for c in (0, 1):
            ids = np.where(lab == c)[0]
            dr = rng.choice(ids, size=(a.B, len(ids)), replace=True)
            for b in range(a.B):
                np.add.at(W[b], dr[b], 1)
        for tg in TARGETS:
            pt, bs = [], []
            for s, Ds in D.groupby("seed"):
                yh = []
                for k, Dk in Ds.groupby("fold"):
                    v, t = Dk[Dk.part == "val"], Dk[Dk.part == "test"]
                    th = thr_for_sens(v.label.values, v.y_prob.values, tg)
                    yh.append(t.assign(yhat=(t.y_prob.values >= th).astype(int)))
                T = pd.concat(yh)
                y, yhat = T.label.values, T.yhat.values
                w = W[:, T.patient_id.map(gid).values]
                tp = (w * ((y == 1) & (yhat == 1))).sum(1); fn = (w * ((y == 1) & (yhat == 0))).sum(1)
                tn = (w * ((y == 0) & (yhat == 0))).sum(1); fp = (w * ((y == 0) & (yhat == 1))).sum(1)
                sens, spec = tp / (tp + fn), tn / (tn + fp)
                bs.append(np.vstack([sens, spec, (sens + spec) / 2]))
                s0 = ((y == 1) & (yhat == 1)).sum() / (y == 1).sum()
                p0 = ((y == 0) & (yhat == 0)).sum() / (y == 0).sum()
                pt.append([s0, p0, (s0 + p0) / 2])
            pt = np.mean(pt, 0)
            bs = np.mean(bs, 0)
            lo, hi = np.nanpercentile(bs, 2.5, axis=1), np.nanpercentile(bs, 97.5, axis=1)
            row = {"run": run, "backbone": bb, "val_sensitivity_target": tg}
            for i, m in enumerate(("sens", "spec", "ba")):
                row.update({f"test_{m}": pt[i], f"{m}_ci_lo": lo[i], f"{m}_ci_hi": hi[i]})
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

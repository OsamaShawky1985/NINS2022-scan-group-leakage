# -*- coding: utf-8 -*-
"""
p1_make_fig5.py - Figure 5: ROC curves, image-level vs group-exclusive (VGG16, original
slices), at the slice and the patient level. Thin lines = individual seeds; thick line =
vertical average over seeds; the AUC in the legend is the mean of the seed AUCs (Table 3).
Under the image-level protocol a patient's score is the mean of all its out-of-fold slices.

  python p1_make_fig5.py --preds reruns/preds.csv --out fig5_roc.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

COL = {"image": "#e08a2e", "group": "#1f5aa6"}
LAB = {"image": "Image-level split", "group": "Group-exclusive split"}
GRID = np.linspace(0, 1, 501)


def curves(df, level):
    out = []
    for s, d in df.groupby("seed"):
        if level == "patient":
            d = d.groupby("patient_id").agg(label=("label", "max"), y_prob=("y_prob", "mean"))
        fpr, tpr, _ = roc_curve(d.label, d.y_prob)
        out.append((fpr, tpr, roc_auc_score(d.label, d.y_prob)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="reruns/preds.csv")
    ap.add_argument("--backbone", default="vgg16")
    ap.add_argument("--out", default="fig5_roc.png")
    a = ap.parse_args()
    D = pd.read_csv(a.preds)
    D = D[(D.part == "test") & (D.backbone == a.backbone) & D.run.isin(["image", "group"])]
    n_sl, n_pos = D[D.run == "group"].groupby("seed").size().iloc[0], None
    g0 = D[(D.run == "group") & (D.seed == D.seed.min())]
    n_pat = g0.patient_id.nunique()
    n_tpat = g0.groupby("patient_id").label.max().sum()
    n_tsl = int(g0.label.sum())

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman",
                         "DejaVu Serif"], "font.size": 11, "mathtext.fontset": "stix"})
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.5), dpi=200)
    titles = {"slice": f"(a) Slice level ({len(g0):,} slices, {n_tsl} tumour)",
              "patient": f"(b) Patient level ({n_pat} patients, {n_tpat} tumour)"}
    for ax, level in zip(axes, ("slice", "patient")):
        for run in ("image", "group"):
            cs = curves(D[D.run == run], level)
            for fpr, tpr, _ in cs:
                ax.plot(fpr, tpr, color=COL[run], lw=0.7, alpha=0.35,
                        drawstyle="steps-post" if level == "patient" else "default")
            mean_tpr = np.mean([np.interp(GRID, f, t) for f, t, _ in cs], axis=0)
            mean_tpr[0] = 0
            auc = np.mean([c[2] for c in cs])
            ax.plot(GRID, mean_tpr, color=COL[run], lw=2.2,
                    label=f"{LAB[run]} (AUC {auc:.3f})")
        ax.plot([0, 1], [0, 1], ls="--", color="#9aa0aa", lw=1, label="Chance")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.0)
        ax.set_aspect("equal")
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
        ax.set_title(titles[level], fontsize=12)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(a.out, dpi=200)
    print("saved", a.out)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
p1_make_fig1_fig4.py - Figure 1 (identifier gaps in two folders) and Figure 4 (schematic of
the two evaluation protocols), with the 'scan group' wording of the revision.

  python p1_make_fig1_fig4.py --manifest manifest.csv --outdir .
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman",
                     "DejaVu Serif"], "font.size": 11, "mathtext.fontset": "stix"})
BLUE, ORANGE, RED, GREY = "#1f5aa6", "#e08a2e", "#c0392b", "#9aa0aa"


def gaps(m, folder):
    g = m[m.folder == folder].copy()
    stem = g.filepath.str.split(r"[\\/]").str[-1].str.rsplit(".", n=1).str[0]
    g = g[stem.str.fullmatch(r"\d+")].assign(num=stem[stem.str.fullmatch(r"\d+")].astype("int64"))
    g = g.sort_values("num")
    d = np.diff(g.num.values)
    cut = g.patient_id.values[1:] != g.patient_id.values[:-1]
    return d, cut, g.patient_id.nunique()


def fig1(m, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), dpi=200)
    panels = [("Brain tumor - Recurrenceremnant of previous lesion", "(a) Tumour folder: recurrence / remnant"),
              ("Brain Atrophy", "(b) Non-tumour folder: brain atrophy")]
    for ax, (folder, title) in zip(axes, panels):
        d, cut, n = gaps(m, folder)
        x = np.arange(1, len(d) + 1)
        lo, hi = d[~cut].max(), d[cut].min()
        ax.axhspan(lo, hi, color=ORANGE, alpha=0.12, lw=0)
        ax.scatter(x[~cut], d[~cut], s=10, color=GREY, label="within-group step", zorder=2)
        ax.scatter(x[cut], d[cut], s=45, marker="D", color=RED, label="cut (between groups)", zorder=3)
        ax.set_yscale("log")
        ax.set_xlabel("Position in identifier order")
        ax.set_ylabel("Gap to next identifier")
        ratio = hi / lo
        ax.set_title(f"{title}\n{n} groups, separation ratio {ratio:,.0f}" if ratio >= 10 else
                     f"{title}\n{n} groups, separation ratio {ratio:.2f}", loc="left", fontsize=12)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].legend(loc="center right", frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def fig4(out):
    rng = np.random.default_rng(3)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), dpi=200)
    n_g, n_s = 6, 10
    test_groups = {1, 4}
    for ax, mode in zip(axes, ("image", "group")):
        for gi in range(n_g):
            if mode == "image":
                test = rng.random(n_s) < 0.25
            else:
                test = np.full(n_s, gi in test_groups)
            for si in range(n_s):
                ax.add_patch(plt.Rectangle((si * 1.0, n_g - gi - 1), 0.82, 0.75,
                                           color=ORANGE if test[si] else BLUE, lw=0))
            ax.text(-0.4, n_g - gi - 1 + 0.37, f"Group {gi + 1}", ha="right", va="center")
        ax.text(n_s / 2 - 0.1, -0.45, "slices of each group →", ha="center", va="center",
                color="#444", fontsize=10.5)
        if mode == "image":
            ax.set_title("(a) Image-level split (conventional)", loc="left", fontsize=13)
            ax.text(n_s / 2, -1.35, "Most groups have slices in both training and test",
                    ha="center", color=RED, fontsize=11)
        else:
            ax.set_title("(b) Group-exclusive split (this study)", loc="left", fontsize=13)
            ax.text(n_s / 2, -1.35, "Each group is entirely in training or entirely in test",
                    ha="center", color="#2e7d32", fontsize=11)
        ax.set_xlim(-2.6, n_s + 0.2)
        ax.set_ylim(-1.8, n_g + 0.2)
        ax.axis("off")
    h1 = plt.Rectangle((0, 0), 1, 1, color=BLUE)
    h2 = plt.Rectangle((0, 0), 1, 1, color=ORANGE)
    fig.legend([h1, h2], ["training slice", "test slice"], loc="lower center", ncol=2,
               frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()
    m = pd.read_csv(a.manifest)
    m["folder"] = m.filepath.str.split(r"[\\/]").str[0]
    out = Path(a.outdir)
    fig1(m, out / "fig1_gaps.png")
    fig4(out / "fig4_protocols.png")
    print("saved fig1_gaps.png, fig4_protocols.png")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
p1_gap_validation.py - checks of the filename-gap group reconstruction (Reviewer 1,
comment 1.1; Reviewer 2, comments 2.1 and 2.6). No training, CPU only.

1) Gap statistics per folder: within each diagnosis folder, files are sorted by their
   acquisition number. For the reconstructed groups we report the smallest gap that
   was cut (between groups), the largest gap that was not cut (within a group), and
   their ratio. A ratio far above 1 = a clear boundary; near 1 = an ambiguous one.
   "_1" files are copies of the base number and are assigned to the base file's group.

2) Scan continuity (independent of the file names): consecutive slices of one scan
   look alike, slices of different patients do not. For every pair of consecutive
   files we compute the image correlation (64 x 64 thumbnails). We then test whether
   the boundaries found from the file numbers coincide with drops in image similarity:
     - AUC of (1 - correlation) for boundary pairs vs within-group pairs
     - per folder: of the N-1 largest similarity drops, how many fall exactly on a
       filename boundary (agreement), and the rank of every filename boundary
   Pairs in two different series of one group (a jump inside a group, e.g. two scans
   of one patient) are listed separately.

3) Conservative alternative grouping: in folders with ambiguous boundaries, every cut
   whose gap is less than --merge-ratio times the folder's largest within-group gap is
   removed (the groups on both sides are merged). Written as groups_conservative.csv
   (filepath, patient_id) for a rerun with p1_rerun_heads.py --groups.

  python p1_gap_validation.py --manifest manifest.csv --cache images.npy
                              --cache-split split_cv5.csv --out gapcheck

Outputs in --out: gap_stats.csv, continuity_pairs.csv, continuity_folders.csv,
groups_conservative.csv, gap_validation.txt
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def parse(m):
    m = m.copy()
    m["folder"] = m.filepath.str.split(r"[\\/]").str[0]
    stem = m.filepath.str.split(r"[\\/]").str[-1].str.rsplit(".", n=1).str[0]
    m["num"] = stem.str.extract(r"^(\d+)")[0].astype("int64")
    m["is_copy"] = ~stem.str.fullmatch(r"\d+")
    return m


def gap_stats(m):
    rows = []
    for f, g in m.groupby("folder"):
        u = g[~g.is_copy].sort_values("num")
        d = np.diff(u.num.values)
        cut = u.patient_id.values[1:] != u.patient_id.values[:-1]
        sel, uns = d[cut], d[~cut]
        steps = pd.Series(uns)
        rows.append({
            "folder": f, "label": int(g.label.max()), "groups": g.patient_id.nunique(),
            "files": len(g), "copy_files": int(g.is_copy.sum()),
            "min_cut_gap": float(sel.min()) if len(sel) else np.nan,
            "max_within_gap": float(uns.max()) if len(uns) else np.nan,
            "ratio": float(sel.min() / uns.max()) if len(sel) and len(uns) else np.nan,
            "usual_step": int(steps.mode().iloc[0]) if len(steps) else np.nan,
            "share_usual_step": float((steps == steps.mode().iloc[0]).mean()) if len(steps) else np.nan,
            "groups_contiguous": bool(all(
                (lambda s: (s.diff().dropna() > 0).all())(x.sort_values()) for _, x in
                u.groupby("patient_id").num)),
        })
    return pd.DataFrame(rows).sort_values(["ratio"], na_position="last")


def thumbs(imgs, size=64):
    import cv2
    out = np.empty((len(imgs), size * size), np.float32)
    for i, im in enumerate(imgs):
        t = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        t -= t.mean()
        n = np.linalg.norm(t)
        out[i] = t / n if n > 0 else t
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--cache", default="images.npy")
    ap.add_argument("--cache-split", default="split_cv5.csv", dest="cache_split",
                    help="file whose row order matches --cache")
    ap.add_argument("--merge-ratio", type=float, default=2.0, dest="merge_ratio")
    ap.add_argument("--series-gap", type=float, default=100000, dest="series_gap",
                    help="a within-group gap above this is treated as a second series")
    ap.add_argument("--out", default="gapcheck")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    m = parse(pd.read_csv(a.manifest))
    gs = gap_stats(m)
    gs.to_csv(out / "gap_stats.csv", index=False)

    # ---------------- scan continuity
    imgs = np.load(a.cache, mmap_mode="r")
    cs = pd.read_csv(a.cache_split).reset_index(drop=True)
    if len(cs) != len(imgs):
        raise SystemExit(f"cache has {len(imgs)} rows, cache-split has {len(cs)}")
    pos = pd.Series(cs.index.values, index=cs.filepath.values)
    u = m[~m.is_copy].sort_values(["folder", "num"]).reset_index(drop=True)
    missing = set(u.filepath) - set(pos.index)
    if missing:
        raise SystemExit(f"{len(missing)} manifest files are not in {a.cache_split}")
    T = thumbs(np.asarray(imgs[pos.loc[u.filepath].values]))   # rows follow u

    pairs = []
    for f, g in u.groupby("folder", sort=False):
        idx = g.index.values
        for i, j in zip(idx[:-1], idx[1:]):
            same = u.patient_id[i] == u.patient_id[j]
            gap = int(u.num[j] - u.num[i])
            kind = "boundary" if not same else ("within_series_jump" if gap > a.series_gap
                                                else "within")
            pairs.append({"folder": f, "file_a": u.filepath[i], "file_b": u.filepath[j],
                          "gap": gap, "kind": kind, "group_a": u.patient_id[i],
                          "group_b": u.patient_id[j],
                          "corr": float(T[i] @ T[j])})
    P = pd.DataFrame(pairs)
    P["dissim"] = 1 - P["corr"]
    P.to_csv(out / "continuity_pairs.csv", index=False)

    lines = []
    core = P[P.kind.isin(["boundary", "within"])]
    auc_all = roc_auc_score(core.kind == "boundary", core.dissim)
    lines.append(f"Consecutive-file pairs: {len(P)} ({(P.kind == 'boundary').sum()} filename "
                 f"boundaries, {(P.kind == 'within').sum()} within groups, "
                 f"{(P.kind == 'within_series_jump').sum()} jumps inside a group)")
    lines.append(f"Image correlation, median: within groups {P[P.kind == 'within']['corr'].median():.3f}; "
                 f"across filename boundaries {P[P.kind == 'boundary']['corr'].median():.3f}")
    lines.append(f"AUC of image dissimilarity for telling boundaries from within-group pairs: {auc_all:.3f}")

    frows = []
    amb = set(gs[gs.ratio < a.merge_ratio].folder)
    for f, g in P.groupby("folder"):
        nb = int((g.kind == "boundary").sum())
        if nb == 0:
            continue
        cand = g[g.kind != "within_series_jump"].sort_values("dissim", ascending=False)
        top = cand.head(nb)
        agree = int((top.kind == "boundary").sum())
        ranks = cand.reset_index(drop=True)
        br = (ranks.index[ranks.kind == "boundary"] + 1).tolist()
        w = g[g.kind == "within"]
        top10 = int(sum(r <= 0.10 * len(cand) for r in br))
        frows.append({"folder": f, "ambiguous_gaps": f in amb, "boundaries": nb,
                      "in_top10pct": top10,
                      "agree_top_drops": agree, "agreement": agree / nb,
                      "boundary_ranks": " ".join(map(str, br)),
                      "within_pairs": len(w),
                      "auc_folder": roc_auc_score(g[g.kind != "within_series_jump"].kind == "boundary",
                                                  g[g.kind != "within_series_jump"].dissim)
                      if len(w) else np.nan})
    F = pd.DataFrame(frows).sort_values(["ambiguous_gaps", "agreement"], ascending=[False, True])
    F.to_csv(out / "continuity_folders.csv", index=False)
    tot_b = F.boundaries.sum()
    lines.append(f"Filename boundaries among the 10% most dissimilar consecutive pairs of their "
                 f"folder: {F.in_top10pct.sum()} of {F.boundaries.sum()}")
    lines.append(f"Filename boundaries that are also among the folder's largest image-similarity "
                 f"drops: {F.agree_top_drops.sum()} of {tot_b} ({F.agree_top_drops.sum() / tot_b:.1%})")
    fa = F[F.ambiguous_gaps]
    if len(fa):
        lines.append(f"  in folders with ambiguous gaps (ratio < {a.merge_ratio:g}): "
                     f"{fa.agree_top_drops.sum()} of {fa.boundaries.sum()}")

    # ---------------- conservative grouping
    newpid = {}
    merged = 0
    for f, g in m.groupby("folder"):
        if f not in amb:
            continue
        uu = g[~g.is_copy].sort_values("num")
        within = np.diff(uu.num.values)[uu.patient_id.values[1:] == uu.patient_id.values[:-1]]
        lim = a.merge_ratio * within.max()
        cur = uu.patient_id.values[0]
        prev_num, prev_pid = uu.num.values[0], uu.patient_id.values[0]
        newpid[prev_pid] = cur
        for num, pid in zip(uu.num.values[1:], uu.patient_id.values[1:]):
            if pid != prev_pid:
                if num - prev_num < lim:
                    merged += 1                 # ambiguous cut -> merge
                else:
                    cur = pid
                newpid[pid] = newpid.get(pid, cur)
            prev_num, prev_pid = num, pid
    cons = m[["filepath", "patient_id"]].copy()
    cons["patient_id"] = cons.patient_id.map(lambda p: newpid.get(p, p))
    cons.to_csv(out / "groups_conservative.csv", index=False)
    lines.append(f"Conservative grouping: {merged} ambiguous cuts removed in {len(amb)} folders; "
                 f"{m.patient_id.nunique()} -> {cons.patient_id.nunique()} groups "
                 f"(groups_conservative.csv)")

    pd.set_option("display.width", 220)
    txt = ["GAP STATISTICS (sorted by ratio; NaN = one group in the folder)",
           gs.round(3).to_string(index=False), "", "SCAN CONTINUITY", *lines, "",
           "PER FOLDER", F.round(3).to_string(index=False)]
    (out / "gap_validation.txt").write_text("\n".join(txt))
    print("\n".join(txt))


if __name__ == "__main__":
    main()

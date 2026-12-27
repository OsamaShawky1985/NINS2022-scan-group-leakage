# -*- coding: utf-8 -*-
"""
p1_make_slice_split.py - one row per slice with the folds of the component split.

Takes the fold of every patient group from reruns/split_group.csv (written by
p1_rerun_heads.py) and writes it to every slice of split_cv5_dedup.csv. The result has
the same columns as split_cv5_dedup.csv, so it can be used wherever a per-slice split is
needed (for example header_check.py --split split_cv5_component.csv).

  python p1_make_slice_split.py --split split_cv5_dedup.csv --groups-split reruns/split_group.csv
                                --out split_cv5_component.csv
"""
import argparse

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="split_cv5_dedup.csv")
    ap.add_argument("--groups-split", default="reruns/split_group.csv", dest="groups_split")
    ap.add_argument("--out", default="split_cv5_component.csv")
    a = ap.parse_args()

    s = pd.read_csv(a.split)
    s["patient_id"] = s.patient_id.astype(str)
    g = pd.read_csv(a.groups_split)
    g["patient_id"] = g.patient_id.astype(str)
    fold = g.set_index("patient_id").fold
    missing = set(s.patient_id) - set(fold.index)
    if missing:
        raise SystemExit(f"{len(missing)} groups of {a.split} have no fold in {a.groups_split}")
    out = s.copy()
    out["fold"] = out.patient_id.map(fold).astype(int)
    out.to_csv(a.out, index=False)

    per = out.groupby("fold").agg(slices=("filepath", "size"), groups=("patient_id", "nunique"),
                                  tumor_slices=("label", "sum"))
    print(per.to_string())
    spread = out.groupby("patient_id").fold.nunique()
    print(f"groups in more than one fold: {(spread > 1).sum()}")
    print(f"wrote {a.out} ({len(out)} slices)")


if __name__ == "__main__":
    main()

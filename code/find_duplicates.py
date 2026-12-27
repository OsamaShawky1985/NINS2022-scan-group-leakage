# -*- coding: utf-8 -*-
"""
find_duplicates.py - pixel-identical copies in NINS2022 (Sections 3.3 and 4.1).

Files with the same decoded-pixel MD5 form one duplicate class. One copy per class is
kept (the first file name in sorted order) and the others are removed. Groups that
share a duplicate class are later kept in one fold (component split, p1_rerun_heads.py).

  python find_duplicates.py --fingerprint ../data/fingerprint.csv --manifest ../data/manifest.csv
                            --out ../data

Outputs: duplicates.csv (filepath, patient_id, hash; every file in a class with 2+ files),
exclude_list.csv (removed copies), split check against data/split_cv5_dedup.csv if present.
"""
import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fingerprint", default="../data/fingerprint.csv")
    ap.add_argument("--manifest", default="../data/manifest.csv")
    ap.add_argument("--out", default="../data")
    a = ap.parse_args()
    out = Path(a.out)

    fp = pd.read_csv(a.fingerprint)[["filepath", "pixel_md5"]]
    m = pd.read_csv(a.manifest).merge(fp, on="filepath", how="left")
    if m.pixel_md5.isna().any():
        raise SystemExit(f"{int(m.pixel_md5.isna().sum())} manifest files are missing from the fingerprint")
    m = m.rename(columns={"pixel_md5": "hash"}).sort_values("filepath")
    size = m.groupby("hash").filepath.transform("size")
    dup = m[size > 1][["filepath", "patient_id", "hash"]]
    dup.to_csv(out / "duplicates.csv", index=False)
    removed = m[m.duplicated("hash", keep="first")][["filepath"]]
    removed.to_csv(out / "exclude_list.csv", index=False)

    cross = dup.groupby("hash").patient_id.nunique()
    print(f"duplicate rows {len(dup)}, classes {dup.hash.nunique()}, removed {len(removed)}; "
          f"classes spanning 2+ groups: {int((cross > 1).sum())}")
    kept = m[~m.filepath.isin(removed.filepath)]
    print(f"kept {len(kept)} slices in {kept.patient_id.nunique()} groups")
    ref = out / "split_cv5_dedup.csv"
    if ref.exists():
        r = set(pd.read_csv(ref).filepath)
        k = set(kept.filepath)
        print(f"check vs {ref.name}: same files = {r == k} (only here {len(k - r)}, only there {len(r - k)})")


if __name__ == "__main__":
    main()

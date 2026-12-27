# -*- coding: utf-8 -*-
"""
dataset_fingerprint.py - fingerprint of the NINS2022 release used in the paper.

For every image: folder, file name, size in bytes, MD5 of the file, and MD5 of the
decoded pixels (used to find pixel-identical copies). A single release hash (MD5 over
the sorted list of file MD5s) identifies the exact dataset version.

  python dataset_fingerprint.py --root "path/to/NINS2022" --out ../data/fingerprint.csv

Compare your copy with ours: python dataset_fingerprint.py --root ... --check ../data/fingerprint.csv
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def md5(b):
    return hashlib.md5(b).hexdigest()


def fingerprint(root):
    rows = []
    for d in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        for f in sorted(d.iterdir()):
            if f.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            raw = f.read_bytes()
            with Image.open(f) as im:
                px = np.asarray(im)
            rows.append({"filepath": f"{d.name}\\{f.name}", "bytes": len(raw),
                         "file_md5": md5(raw),
                         "pixel_md5": md5(str(px.shape).encode() + px.tobytes())})
    return pd.DataFrame(rows)


def release_hash(df):
    return md5("\n".join(sorted(df.file_md5)).encode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="../data/fingerprint.csv")
    ap.add_argument("--check", default=None, help="compare with a saved fingerprint.csv")
    a = ap.parse_args()
    df = fingerprint(a.root)
    print(f"{len(df)} files in {df.filepath.str.split(chr(92)).str[0].nunique()} folders")
    print(f"release hash: {release_hash(df)}")
    if a.check:
        ref = pd.read_csv(a.check)
        mg = ref.merge(df, on="filepath", how="outer", suffixes=("_ref", ""), indicator=True)
        same = (mg._merge == "both") & (mg.file_md5_ref == mg.file_md5)
        print(f"identical: {int(same.sum())} / {len(ref)}; missing: {int((mg._merge == 'left_only').sum())}; "
              f"extra: {int((mg._merge == 'right_only').sum())}; changed: {int(((mg._merge == 'both') & ~same).sum())}")
        print(f"reference release hash: {release_hash(ref)}")
    else:
        df.to_csv(a.out, index=False)
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
reconstruct_groups.py - rebuild scan groups in NINS2022 from the acquisition
numbers in the file names (Section 3.2 of the paper).

Within each diagnosis folder, the numeric file stems are sorted. Slices of one scan
have nearly consecutive numbers (usual step 16); a new scan starts after a large jump.
For a folder with N groups (N = the per-folder patient count published with the
dataset, column "groups" of data/folder_label_mapping.csv), the N - 1 largest gaps are cut.
Files with a suffix (e.g. "12345_1.jpg") are copies of the base number and join the
base file's group. Ties between equal gaps are broken by the lower position.

  python reconstruct_groups.py --root "path/to/NINS2022" --mapping ../data/folder_label_mapping.csv
                               --out manifest.csv

Output: manifest.csv with filepath, patient_id, label, diagnosis.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


def group_folder(stems, n_groups):
    nums = pd.Series(stems).str.extract(r"^(\d+)")[0].astype("int64").values
    base = np.unique(nums)
    if n_groups > 1:
        gaps = np.diff(base)
        order = np.lexsort((np.arange(len(gaps)), -gaps))   # largest first, ties: lower position
        cuts = np.sort(order[: n_groups - 1])
        gid = np.zeros(len(base), int)
        for c in cuts:
            gid[c + 1:] += 1
    else:
        gid = np.zeros(len(base), int)
    lut = dict(zip(base, gid))
    return np.array([lut[n] for n in nums])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="NINS2022 folder with one sub-folder per diagnosis")
    ap.add_argument("--mapping", default="../data/folder_label_mapping.csv",
                    help="folder, label (1 = tumor), groups (published patient count)")
    ap.add_argument("--out", default="manifest.csv")
    a = ap.parse_args()

    mp = pd.read_csv(a.mapping).set_index("folder")
    counts, labels = mp["groups"].to_dict(), mp["label"].to_dict()
    rows = []
    for d in sorted(p for p in Path(a.root).iterdir() if p.is_dir()):
        files = sorted(f.name for f in d.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
        stems = [f.rsplit(".", 1)[0] for f in files]
        gid = group_folder(stems, int(counts[d.name]))
        tag = re.sub(r"[^A-Za-z0-9]+", "-", d.name)[:30]
        for f, g in zip(files, gid):
            rows.append({"filepath": f"{d.name}\\{f}", "patient_id": f"{tag}_p{g + 1:02d}",
                         "label": int(labels[d.name]), "diagnosis": d.name})
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"{len(rows)} files, {pd.DataFrame(rows).patient_id.nunique()} groups -> {a.out}")


if __name__ == "__main__":
    main()

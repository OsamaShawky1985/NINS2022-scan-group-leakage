# -*- coding: utf-8 -*-
"""
header_check.py — are the classes separable from file metadata alone?

Vangala et al. (arXiv:2610.00421) found that in public brain-tumour MRI
corpora, file-header features containing no anatomy separated tumour from
no-tumour at 0.959 balanced accuracy — on a par with fine-tuned ResNets. That
happens when the two classes were collected or exported differently, so the
model can read provenance instead of pathology.

This script tests NINS2022 for the same artifact. It trains a small classifier
on metadata only — file size, pixel dimensions, aspect ratio, bit depth, JPEG
quantisation, mean/std intensity — with no anatomical content whatsoever,
using the same patient-exclusive folds as the main experiments.

    python header_check.py --root "D:/path/to/NINS" --split split_cv5.csv

Interpretation:
    balanced accuracy near 0.50  -> no artifact; results reflect anatomy
    balanced accuracy above 0.70 -> a provenance shortcut exists and must be
                                    reported; model results are confounded
"""

import argparse
import os
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def features(path):
    """Metadata only — nothing that describes anatomy."""
    st = os.stat(path)
    f = {"file_size": st.st_size}
    try:
        with Image.open(path) as im:
            w, h = im.size
            f["width"] = w
            f["height"] = h
            f["aspect"] = w / h if h else 0.0
            f["n_pixels"] = w * h
            f["bytes_per_pixel"] = st.st_size / (w * h) if w * h else 0.0
            f["mode"] = {"L": 0, "RGB": 1, "RGBA": 2, "P": 3}.get(im.mode, 4)
            q = getattr(im, "quantization", None)
            f["jpeg_q0"] = float(np.mean(q[0])) if q and 0 in q else -1.0
            f["jpeg_q1"] = float(np.mean(q[1])) if q and 1 in q else -1.0
            # coarse global statistics: still no spatial/anatomical content
            a = np.asarray(im.convert("L"), dtype=np.float32)
            f["mean"] = float(a.mean())
            f["std"] = float(a.std())
            f["p01"] = float(np.percentile(a, 1))
            f["p99"] = float(np.percentile(a, 99))
    except Exception:
        for k in ("width", "height", "aspect", "n_pixels", "bytes_per_pixel",
                  "mode", "jpeg_q0", "jpeg_q1", "mean", "std", "p01", "p99"):
            f.setdefault(k, -1.0)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="split_cv5.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.split)
    if "aug_index" in df.columns:
        df = df[df.aug_index == 0].reset_index(drop=True)

    print("reading metadata for %d files..." % len(df))
    rows = []
    for i, rel in enumerate(df.filepath):
        rows.append(features(os.path.join(args.root, rel)))
        if (i + 1) % 1000 == 0:
            print("  %d / %d" % (i + 1, len(df)), flush=True)

    X = pd.DataFrame(rows).fillna(-1.0)
    y = df.label.values
    print("\n%d metadata features, %d slices, %.1f%% positive\n"
          % (X.shape[1], len(X), 100 * y.mean()))

    bal, auc = [], []
    for k in sorted(df.fold.unique()):
        te = (df.fold == k).values
        tr = ~te
        clf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                     random_state=42, n_jobs=-1)
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        b = balanced_accuracy_score(y[te], (p >= 0.5).astype(int))
        a = roc_auc_score(y[te], p) if len(np.unique(y[te])) > 1 else np.nan
        bal.append(b)
        auc.append(a)
        print("fold %d  balanced acc %.4f   AUC %.4f" % (k, b, a))

    mb, ma = float(np.mean(bal)), float(np.nanmean(auc))
    print("\n" + "=" * 60)
    print("METADATA-ONLY  balanced accuracy %.4f +/- %.4f   AUC %.4f"
          % (mb, float(np.std(bal)), ma))
    print("=" * 60)

    if mb >= 0.70:
        print("\nARTIFACT PRESENT. File metadata alone separates the classes.")
        print("Tumour and non-tumour images differ in provenance, so model")
        print("results may reflect acquisition source rather than anatomy.")
        print("This must be reported, and compared against your model's")
        print("balanced accuracy (0.518 patient-exclusive).")
    elif mb >= 0.60:
        print("\nWEAK ARTIFACT. Some provenance signal; worth reporting.")
    else:
        print("\nNO ARTIFACT. Metadata does not separate the classes;")
        print("your results are not explained by file properties.")

    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                 random_state=42, n_jobs=-1).fit(X, y)
    imp = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\nmost informative metadata features:")
    print(imp.head(8).to_string())

    X.assign(label=y, fold=df.fold.values).to_csv("header_features.csv", index=False)
    print("\nwrote header_features.csv")


if __name__ == "__main__":
    main()

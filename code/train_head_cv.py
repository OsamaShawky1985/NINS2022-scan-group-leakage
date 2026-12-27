# -*- coding: utf-8 -*-
"""
train_head_cv.py — group-exclusive 5-fold training of the MLP head on cached
VGG16 features.

Backbone frozen, features precomputed by extract_features.py, so each fold
trains in seconds rather than hours. Architecture matches Table 4:

    512-d GAP feature -> BN -> Dense(512) ReLU -> Drop(0.4)
                            -> BN -> Dense(256) ReLU -> Drop(0.3)
                            -> Dense(1) sigmoid

    python train_head_cv.py --features features.npy

Augmented rows (aug_index > 0) are used for TRAINING ONLY. Validation and test
always use the clean copies, so reported metrics are never measured on
augmented data.

Outputs per fold: preds_fold{k}.csv, history_fold{k}.csv, head_fold{k}.keras
"""

import argparse
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks

SEED = 42
DENSE_1, DENSE_2 = 512, 256
DROPOUT_1, DROPOUT_2 = 0.4, 0.3
LEARNING_RATE = 0.001
BATCH_SIZE = 32
MONITOR = "val_loss"
EARLY_STOP_PATIENCE = 15
LR_PLATEAU_FACTOR, LR_PLATEAU_PATIENCE = 0.5, 7
VAL_FRACTION = 0.15


def build_head(dim=512):
    m = models.Sequential([
        layers.Input(shape=(dim,)),
        layers.BatchNormalization(),
        layers.Dense(DENSE_1, activation="relu", name="dense_512"),
        layers.Dropout(DROPOUT_1),
        layers.BatchNormalization(),
        layers.Dense(DENSE_2, activation="relu", name="dense_256"),
        layers.Dropout(DROPOUT_2),
        layers.Dense(1, activation="sigmoid", name="output"),
    ], name="mlp_head")
    m.compile(optimizer=optimizers.RMSprop(learning_rate=LEARNING_RATE),
              loss="binary_crossentropy",
              metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features.npy")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=BATCH_SIZE)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)

    F = np.load(args.features)
    R = pd.read_csv(args.features.replace(".npy", ".csv")).reset_index(drop=True)
    if len(F) != len(R):
        raise SystemExit("features/rows length mismatch")
    print("features %s   clean rows %d   augmented rows %d"
          % (F.shape, int((R.aug_index == 0).sum()), int((R.aug_index > 0).sum())))

    json.dump({
        "backbone": "VGG16 (ImageNet), frozen, truncated after block5_pool",
        "features": "512-d global average pooling of block5_pool",
        "head": "BN-Dense(512)-Drop(0.4)-BN-Dense(256)-Drop(0.3)-Dense(1,sigmoid)",
        "optimizer": "RMSprop", "learning_rate": LEARNING_RATE,
        "batch_size": args.batch, "epochs_max": args.epochs,
        "early_stopping": "%s patience %d" % (MONITOR, EARLY_STOP_PATIENCE),
        "lr_scheduler": "ReduceLROnPlateau %.2f / %d" % (LR_PLATEAU_FACTOR, LR_PLATEAU_PATIENCE),
        "checkpoint_selection": "best %s" % MONITOR,
        "decision_threshold": 0.50,
        "class_weighting": "balanced (inverse class frequency)",
        "augmentation": "applied before feature extraction; training rows only",
        "cv": "group-exclusive %d-fold" % args.folds,
        "seed": args.seed,
    }, open("run_config_head.json", "w"), indent=2)

    clean = R.aug_index == 0
    summary = []

    for k in range(args.folds):
        print("\n" + "=" * 60)
        print("FOLD %d" % k)
        print("=" * 60)

        test_m = clean & (R.fold == k)
        pool = R[R.fold != k]

        pats = pool[pool.aug_index == 0].groupby("patient_id").label.max()
        rng = np.random.default_rng(args.seed + k)
        val_pats = set()
        for lab in (0, 1):
            grp = pats[pats == lab].index.to_numpy()
            rng.shuffle(grp)
            val_pats |= set(grp[:max(1, int(round(VAL_FRACTION * len(grp))))])

        val_m = clean & (R.fold != k) & R.patient_id.isin(val_pats)
        train_m = (R.fold != k) & ~R.patient_id.isin(val_pats)   # clean + augmented

        tr_p = set(R.patient_id[train_m])
        va_p = set(R.patient_id[val_m])
        te_p = set(R.patient_id[test_m])
        assert not (tr_p & va_p) and not (tr_p & te_p) and not (va_p & te_p)

        Xtr, ytr = F[train_m.values], R.label[train_m].values.astype("float32")
        Xva, yva = F[val_m.values], R.label[val_m].values.astype("float32")
        Xte, yte = F[test_m.values], R.label[test_m].values.astype("float32")

        print("train %5d rows / %3d patients (%.1f%% pos, incl. augmented)"
              % (len(Xtr), len(tr_p), 100 * ytr.mean()))
        print("val   %5d rows / %3d patients (%.1f%% pos)"
              % (len(Xva), len(va_p), 100 * yva.mean()))
        print("test  %5d rows / %3d patients (%.1f%% pos)"
              % (len(Xte), len(te_p), 100 * yte.mean()))

        n0, n1 = int((ytr == 0).sum()), int((ytr == 1).sum())
        if n0 == 0 or n1 == 0:
            raise SystemExit("fold %d training set has only one class" % k)
        cw = {0: len(ytr) / (2.0 * n0), 1: len(ytr) / (2.0 * n1)}
        print("class weights: %s" % {a: round(b, 3) for a, b in cw.items()})

        model = build_head(F.shape[1])
        model.fit(Xtr, ytr, validation_data=(Xva, yva),
                  epochs=args.epochs, batch_size=args.batch,
                  class_weight=cw, shuffle=True, verbose=2,
                  callbacks=[
                      callbacks.ModelCheckpoint("head_fold%d.keras" % k,
                                                monitor=MONITOR,
                                                save_best_only=True, verbose=0),
                      callbacks.EarlyStopping(monitor=MONITOR,
                                              patience=EARLY_STOP_PATIENCE,
                                              restore_best_weights=True, verbose=1),
                      callbacks.ReduceLROnPlateau(monitor=MONITOR,
                                                  factor=LR_PLATEAU_FACTOR,
                                                  patience=LR_PLATEAU_PATIENCE, verbose=0),
                      callbacks.CSVLogger("history_fold%d.csv" % k),
                  ])

        prob = model.predict(Xte, verbose=0).ravel()
        out = R.loc[test_m, ["filepath", "patient_id"]].copy()
        if "diagnosis" in R.columns:
            out["diagnosis"] = R.loc[test_m, "diagnosis"].values
        out["y_true"] = yte
        out["y_prob"] = prob
        out.to_csv("preds_fold%d.csv" % k, index=False)

        acc = float(((prob >= 0.5).astype(int) == yte).mean())
        summary.append(acc)
        print("fold %d slice accuracy %.4f  -> preds_fold%d.csv" % (k, acc, k))

        tf.keras.backend.clear_session()

    print("\n" + "=" * 60)
    print("slice accuracy across folds: %.4f +/- %.4f"
          % (float(np.mean(summary)), float(np.std(summary))))
    print("=" * 60)
    print("\nNow run per fold:")
    for k in range(args.folds):
        print("  python patient_split.py evaluate --preds preds_fold%d.csv --json fold%d.json" % (k, k))


if __name__ == "__main__":
    main()

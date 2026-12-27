# -*- coding: utf-8 -*-
"""
p1_rerun_heads.py - all Paper 1 reruns asked for by the reviewers, from cached features.

What it does (each item = a reviewer comment):
  * duplicates are already removed (features_dedup.*), and groups linked by a shared
    duplicate image are kept in ONE fold (component split)               -> R1-2
  * the split rule is deterministic and documented (no hidden seed)       -> R1-4
  * all backbones trained with the SAME head, schedule and protocol, with
    and without augmentation                                              -> R1-6
  * several prespecified seeds                                            -> R1-5
  * validation predictions are saved, so thresholds and aggregation rules
    can be chosen on inner-validation patients only (p1_eval_reruns.py)   -> R1-7, R1-8
  * image-level protocol rerun with the same seeds, for paired comparison -> R1-5
  * a sensitivity run without clinically ambiguous categories             -> R2-5

Head and training settings are identical to train_head_cv.py (Table 4).

Usage (one line; give every backbone you have):
  python p1_rerun_heads.py --feat vgg16=features_dedup.npy
                           --feat resnet50=features_resnet50_dedup.npy
                           --feat densenet121=features_densenet121_dedup.npy
                           --duplicates duplicates.csv --out reruns

Each features .npy needs the .csv next to it (filepath, patient_id, label, fold,
aug_index[, diagnosis]). Rows with aug_index > 0 are augmented copies; if a backbone
has none, it runs without augmentation only.

Outputs in --out:
  split_group.csv          component-respecting group-exclusive split (all slices)
  split_group_noambig.csv  same rule, ambiguous categories removed
  fold_composition.csv     groups and slices per fold and partition (for Table A2)
  preds.csv                one row per slice x run x seed x fold x part (val / test)
  run_config.json          every setting used
Re-running skips runs already present in preds.csv (safe to stop and resume).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = [42, 43, 44]
DENSE_1, DENSE_2 = 512, 256
DROPOUT_1, DROPOUT_2 = 0.4, 0.3
LEARNING_RATE = 0.001
BATCH_SIZE = 32
EPOCHS = 200
EARLY_STOP_PATIENCE = 15
LR_PLATEAU_FACTOR, LR_PLATEAU_PATIENCE = 0.5, 7
VAL_FRACTION = 0.15
N_FOLDS = 5

# R2-5: categories whose tumor / non-tumor status is clinically ambiguous
AMBIGUOUS = [
    "Brain tumor operated with ventricular hemorrhage",
    "Brain tumor - Recurrenceremnant of previous lesion",
    "Post-operative Status with Small Hemorrhage",
    "Postoperative encephalomalacia",
    "Left Retro-orbital Haemangioma",
]


# ----------------------------------------------------------------------------- splits
def components(groups, dup_csv):
    """Union-find: groups that share any pixel-identical image form one unit."""
    parent = {g: g for g in groups}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if dup_csv and Path(dup_csv).exists():
        d = pd.read_csv(dup_csv)
        for _, g in d.groupby("hash"):
            ids = [p for p in g.patient_id.astype(str) if p in parent]
            for a, b in zip(ids, ids[1:]):
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[ra] = rb
    else:
        print("WARNING: no duplicates file - every group is its own unit")
    return {g: find(g) for g in groups}


def group_split(rows, dup_csv):
    """Deterministic group-exclusive split over duplicate-linked units.
    1) tumor units, largest first, each to the fold with the fewest tumor units
       (ties: fewest slices, then lowest fold number);
    2) non-tumor units, largest first, each to the fold with the fewest slices
       (ties: fewest units, then lowest fold number)."""
    g = rows.groupby("patient_id").agg(label=("label", "max"), n=("filepath", "size"))
    unit = components(list(g.index), dup_csv)
    g["unit"] = g.index.map(unit)
    u = g.groupby("unit").agg(label=("label", "max"), n=("n", "sum"))
    u = u.reset_index().sort_values(["n", "unit"], ascending=[False, True])
    n_units = np.zeros(N_FOLDS, int)
    n_pos = np.zeros(N_FOLDS, int)
    n_sl = np.zeros(N_FOLDS, int)
    fold_of = {}
    for _, r in u[u.label == 1].iterrows():
        k = min(range(N_FOLDS), key=lambda j: (n_pos[j], n_sl[j], j))
        fold_of[r.unit] = k
        n_pos[k] += 1; n_units[k] += 1; n_sl[k] += r.n
    for _, r in u[u.label == 0].iterrows():
        k = min(range(N_FOLDS), key=lambda j: (n_sl[j], n_units[j], j))
        fold_of[r.unit] = k
        n_units[k] += 1; n_sl[k] += r.n
    g["fold"] = g.unit.map(fold_of)
    return g[["unit", "fold"]]


def inner_val(u, seed, k):
    """15% of the tumor units and 15% of the non-tumor units (at least one each).
    u: label per unit in the outer training pool."""
    rng = np.random.default_rng(seed * 100 + k)
    val_units = set()
    for lab in (0, 1):
        ids = np.array(sorted(u[u == lab].index))
        rng.shuffle(ids)
        val_units |= set(ids[:max(1, int(round(VAL_FRACTION * len(ids))))])
    return val_units


# ----------------------------------------------------------------------------- model
def train_and_predict(Xtr, ytr, Xva, yva, X_pred_list, seed):
    if os.environ.get("P1_TEST_BACKEND") == "sklearn":       # quick test without TF
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(max_iter=300, class_weight="balanced").fit(Xtr, ytr)
        return [m.predict_proba(X)[:, 1] for X in X_pred_list]
    import tensorflow as tf
    from tensorflow.keras import layers, models, optimizers, callbacks
    tf.keras.backend.clear_session()
    tf.random.set_seed(seed)
    np.random.seed(seed)
    m = models.Sequential([
        layers.Input(shape=(Xtr.shape[1],)),
        layers.BatchNormalization(),
        layers.Dense(DENSE_1, activation="relu"), layers.Dropout(DROPOUT_1),
        layers.BatchNormalization(),
        layers.Dense(DENSE_2, activation="relu"), layers.Dropout(DROPOUT_2),
        layers.Dense(1, activation="sigmoid"),
    ])
    m.compile(optimizer=optimizers.RMSprop(learning_rate=LEARNING_RATE),
              loss="binary_crossentropy")
    n0, n1 = int((ytr == 0).sum()), int((ytr == 1).sum())
    cw = {0: len(ytr) / (2.0 * n0), 1: len(ytr) / (2.0 * n1)}      # training rows only
    m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=EPOCHS, batch_size=BATCH_SIZE,
          class_weight=cw, shuffle=True, verbose=0,
          callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=EARLY_STOP_PATIENCE,
                                             restore_best_weights=True),
                     callbacks.ReduceLROnPlateau(monitor="val_loss", factor=LR_PLATEAU_FACTOR,
                                                 patience=LR_PLATEAU_PATIENCE)])
    return [m.predict(X, verbose=0).ravel() for X in X_pred_list]


# ----------------------------------------------------------------------------- main
def load(path):
    F = np.load(path)
    R = pd.read_csv(path.replace(".npy", ".csv")).reset_index(drop=True)
    if len(F) != len(R):
        raise SystemExit(f"{path}: features and rows differ in length")
    R["patient_id"] = R.patient_id.astype(str)
    if "aug_index" not in R:
        R["aug_index"] = 0
    return F, R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", action="append", required=True, help="name=features.npy")
    ap.add_argument("--duplicates", default="duplicates.csv")
    ap.add_argument("--split", default="split_cv5_dedup.csv",
                    help="slice list to use (duplicates removed); feature rows of other files "
                         "are dropped, so feature files that still hold duplicates also work")
    ap.add_argument("--groups", default=None,
                    help="optional csv (filepath, patient_id) that replaces the groups, e.g. "
                         "gapcheck/groups_conservative.csv for the alternative-grouping rerun")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--runs", nargs="+",
                    default=["group", "group_aug", "image", "image_aug", "noambig"],
                    help="group: all backbones, no augmentation; group_aug: backbones with "
                         "augmented rows; image / image_aug: image-level protocol (first "
                         "backbone); noambig: group protocol without ambiguous categories")
    ap.add_argument("--out", default="reruns")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    keep_files = None
    if a.split and Path(a.split).exists():
        sp_df = pd.read_csv(a.split)
        keep_files = set(sp_df.filepath)
        sp_diag = sp_df.set_index("filepath").get("diagnosis")
    feats = {}
    for f in a.feat:
        name, path = f.split("=", 1)
        F, R = load(path)
        if keep_files is not None:
            m = R.filepath.isin(keep_files).values
            if (~m).any():
                print(f"{name}: dropped {int((~m).sum())} rows not in {a.split}")
            F, R = F[m], R[m].reset_index(drop=True)
            if "diagnosis" not in R and sp_diag is not None:
                R["diagnosis"] = R.filepath.map(sp_diag)
        if a.groups:
            gmap = pd.read_csv(a.groups).set_index("filepath").patient_id.astype(str)
            R["patient_id"] = R.filepath.map(gmap).fillna(R.patient_id).values
        feats[name] = (F, R)
    first = list(feats)[0]
    base = feats[first][1]
    clean0 = base[base.aug_index == 0]
    if "diagnosis" not in clean0:
        clean0 = clean0.assign(diagnosis=clean0.filepath.str.split(r"[\\/]").str[0])
    diag = clean0.set_index("filepath").diagnosis

    # splits (built once, on the first backbone's clean rows; all backbones must share files)
    for name, (F, R) in feats.items():
        if set(R.filepath[R.aug_index == 0]) != set(clean0.filepath):
            raise SystemExit(f"{name}: different slice set from {first}")
    splits = {"group": group_split(clean0, a.duplicates)}
    keep = ~clean0.diagnosis.isin(AMBIGUOUS)
    splits["noambig"] = group_split(clean0[keep], a.duplicates)
    for nm, sp in splits.items():
        sp.to_csv(out / f"split_{nm if nm == 'group' else 'group_' + nm}.csv")
    multi = splits["group"].groupby("unit").size()
    print(f"Group split: {splits['group'].shape[0]} groups in {multi.size} units "
          f"({(multi > 1).sum()} units join several groups)")

    # fold composition (R1-4 / Table A2)
    comp_rows = []

    preds_path = out / "preds.csv"
    done = set()
    if preds_path.exists():
        old = pd.read_csv(preds_path, usecols=["run", "backbone", "seed"])
        done = set(map(tuple, old.drop_duplicates().values.tolist()))

    plan = []
    for run in a.runs:
        aug = run.endswith("_aug")
        proto = "image" if run.startswith("image") else "group"
        names = [first] if proto == "image" else list(feats)
        for name in names:
            if aug and not (feats[name][1].aug_index > 0).any():
                continue
            for seed in a.seeds:
                plan.append((run, proto, aug, name, seed))
    print(f"{len(plan)} runs planned ({len([p for p in plan if (p[0], p[3], p[4]) in done])} already done)")

    json.dump({"seeds": a.seeds, "runs": a.runs, "backbones": {k: f for k, f in
               (x.split("=", 1) for x in a.feat)},
               "head": "BN-Dense(512)-Drop(0.4)-BN-Dense(256)-Drop(0.3)-Dense(1,sigmoid)",
               "optimizer": "RMSprop", "learning_rate": LEARNING_RATE, "batch": BATCH_SIZE,
               "epochs_max": EPOCHS, "early_stopping": f"val_loss patience {EARLY_STOP_PATIENCE}",
               "lr_plateau": f"{LR_PLATEAU_FACTOR} / {LR_PLATEAU_PATIENCE}",
               "class_weights": "balanced, from training rows only",
               "inner_validation": "15% of tumor and 15% of non-tumor units, >=1 each, "
                                   "rng(seed*100+fold)",
               "split_rule": group_split.__doc__.strip(), "ambiguous": AMBIGUOUS},
              open(out / "run_config.json", "w"), indent=2)

    for run, proto, aug, name, seed in plan:
        if (run, name, seed) in done:
            continue
        F, R = feats[name]
        R = R.copy()
        if run == "noambig":
            sp = splits["noambig"]
            sel = R.patient_id.isin(sp.index)
        else:
            sp = splits["group"]
            sel = pd.Series(True, index=R.index)
        if not aug:
            sel &= R.aug_index == 0
        R = R[sel]
        Fs = F[sel.values]
        clean = (R.aug_index == 0).values
        if proto == "group":
            R["fold"] = R.patient_id.map(sp.fold).values
            R["unit"] = R.patient_id.map(sp.unit).values
        else:  # image-level: slices shuffled into folds; augmented copies follow their source
            rng = np.random.default_rng(seed)
            files = np.array(sorted(R.filepath[clean]))
            rng.shuffle(files)
            fmap = {f: i % N_FOLDS for i, f in enumerate(files)}
            R["fold"] = R.filepath.map(fmap).values
            R["unit"] = R.filepath.values          # every slice is its own unit
        out_rows = []
        for k in range(N_FOLDS):
            test_m = clean & (R.fold == k).values
            pool = R[(R.fold != k).values & clean]
            val_units = inner_val(pool.groupby("unit").label.max(), seed, k)
            val_m = clean & (R.fold != k).values & R.unit.isin(val_units).values
            train_m = (R.fold != k).values & ~R.unit.isin(val_units).values
            tr_p = set(R.patient_id[train_m]); va_p = set(R.patient_id[val_m])
            te_p = set(R.patient_id[test_m])
            if proto == "group":
                assert not (tr_p & va_p) and not (tr_p & te_p) and not (va_p & te_p)
            ytr = R.label.values[train_m].astype("float32")
            yva = R.label.values[val_m].astype("float32")
            pv, pt = train_and_predict(Fs[train_m], ytr, Fs[val_m], yva,
                                       [Fs[val_m], Fs[test_m]], seed)
            for part, m, p in (("val", val_m, pv), ("test", test_m, pt)):
                o = R.loc[m, ["filepath", "patient_id", "label"]].copy()
                o["y_prob"] = p
                o["part"], o["fold"] = part, k
                out_rows.append(o)
            if run in ("group", "group_aug", "noambig") and seed == a.seeds[0] and name == first:
                for part, m in (("train", train_m), ("val", val_m), ("test", test_m)):
                    d = R[m]
                    cl = d[d.aug_index == 0]
                    comp_rows.append({"run": run, "fold": k + 1, "part": part,
                                      "tumor_groups": cl[cl.label == 1].patient_id.nunique(),
                                      "nontumor_groups": cl[cl.label == 0].patient_id.nunique(),
                                      "tumor_slices": int((cl.label == 1).sum()),
                                      "nontumor_slices": int((cl.label == 0).sum()),
                                      "augmented_rows": int((d.aug_index > 0).sum())})
        res = pd.concat(out_rows)
        res.insert(0, "seed", seed); res.insert(0, "backbone", name); res.insert(0, "run", run)
        res["diagnosis"] = res.filepath.map(diag).values
        res.to_csv(preds_path, mode="a", header=not preds_path.exists(), index=False)
        t = res[res.part == "test"]
        from sklearn.metrics import roc_auc_score
        print(f"  {run:10s} {name:12s} seed {seed}: test slice AUC {roc_auc_score(t.label, t.y_prob):.3f}")

    if comp_rows:
        pd.DataFrame(comp_rows).to_csv(out / "fold_composition.csv", index=False)
    print(f"\nDone. Next: python p1_eval_reruns.py --out {a.out}")


if __name__ == "__main__":
    main()

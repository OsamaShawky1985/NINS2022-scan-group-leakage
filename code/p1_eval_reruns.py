# -*- coding: utf-8 -*-
"""
p1_eval_reruns.py - every number the revised Paper 1 needs, from reruns/preds.csv.

All choices are made on INNER-VALIDATION patients of each fold only, then applied
unchanged to that fold's test patients (R1-7, R1-8):
  * slice threshold   = Youden-optimal threshold on the fold's validation slices
  * patient threshold = Youden-optimal threshold on the fold's validation patients
                        (mean rule)
  * aggregation rule  = highest validation patient AUC (ties -> mean, prespecified)
  * operating points  = highest threshold reaching sensitivity 0.5 / 0.8 / 0.9 on the
                        fold's validation slices
Confidence intervals: bootstrap of whole patients (2,000 resamples, tumor and non-tumor
patients resampled separately), also for slice-level scores (R1-5). Pooled AUC combines
separately trained fold models, so fold-wise AUC (mean, SD) is reported beside it.
Results over seeds: mean and SD; paired differences are averaged over the shared seeds
inside each bootstrap resample.

  python p1_eval_reruns.py --out reruns            [--boot 2000]

Writes in --out: eval_main.csv, eval_seeds.csv, eval_rules.csv, eval_paired.csv,
eval_oppoints.csv and eval_summary.txt
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

RULES = ["mean", "median", "max", "p90", "top3", "top5", "top10", "frac50", "frac70"]
SENS_TARGETS = [0.5, 0.8, 0.9]


# ----------------------------------------------------------------------------- helpers
def agg(df, rule):
    """Patient score from slice probabilities. top-k with fewer than k slices = mean of all;
    p90 = linear interpolation (numpy default)."""
    g = df.groupby("patient_id").y_prob
    if rule == "mean":
        s = g.mean()
    elif rule == "median":
        s = g.median()
    elif rule == "max":
        s = g.max()
    elif rule == "p90":
        s = g.quantile(0.9)
    elif rule.startswith("top"):
        k = int(rule[3:])
        s = g.apply(lambda x: np.sort(x.values)[-k:].mean())
    elif rule.startswith("frac"):
        t = int(rule[4:]) / 100
        s = g.apply(lambda x: (x.values > t).mean())
    lab = df.groupby("patient_id").label.max()
    return pd.DataFrame({"score": s, "label": lab})


def youden(y, p):
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    return float(np.clip(thr[np.argmax(j)], 0, 1))


def thr_for_sens(y, p, target):
    pos = np.sort(p[y == 1])[::-1]
    if len(pos) == 0:
        return 0.5
    k = int(np.ceil(target * len(pos))) - 1
    return float(pos[min(max(k, 0), len(pos) - 1)])


def binm(y, yhat):
    tp = int(((yhat == 1) & (y == 1)).sum()); fn = int(((yhat == 0) & (y == 1)).sum())
    tn = int(((yhat == 0) & (y == 0)).sum()); fp = int(((yhat == 1) & (y == 0)).sum())
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * prec * sens / (prec + sens) if prec and sens and not np.isnan(prec) else 0.0
    return {"sens": sens, "spec": spec, "ba": (sens + spec) / 2, "precision": prec, "f1": f1}


def wauc(y, p, w):
    if len(np.unique(y[w > 0])) < 2:
        return np.nan
    return roc_auc_score(y, p, sample_weight=w)


def wauc_many(y, p, W):
    """Weighted AUC for every row of W (B x n) at once; ties count one half."""
    y = np.asarray(y).astype(bool)
    order = np.argsort(p, kind="mergesort")
    ps, ys, Ws = np.asarray(p)[order], y[order], W[:, order]
    # tie blocks
    starts = np.r_[0, np.flatnonzero(np.diff(ps)) + 1]
    neg = Ws * ~ys
    pos = Ws * ys
    negb = np.add.reduceat(neg, starts, axis=1)
    posb = np.add.reduceat(pos, starts, axis=1)
    below = np.cumsum(negb, axis=1) - negb
    num = (posb * (below + 0.5 * negb)).sum(1)
    den = pos.sum(1) * neg.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


class PatientBoot:
    """Stratified bootstrap of whole patients -> per-row weights."""

    def __init__(self, patients, labels, B, seed=2026):
        rng = np.random.default_rng(seed)
        pats = np.array(patients)
        lab = np.array(labels)
        self.index = {p: i for i, p in enumerate(pats)}
        self.W = np.zeros((B, len(pats)))
        for c in (0, 1):
            ids = np.where(lab == c)[0]
            draws = rng.choice(ids, size=(B, len(ids)), replace=True)
            for b in range(B):
                np.add.at(self.W[b], draws[b], 1)

    def rows(self, patient_col):
        idx = np.array([self.index[p] for p in patient_col])
        return self.W[:, idx]


def ci(vals):
    v = np.array(vals, float)
    v = v[~np.isnan(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)


# ----------------------------------------------------------------------------- per run
def evaluate_one(d):
    """d: preds of one run x backbone x seed. Returns test-level rows and summaries."""
    te, va = d[d.part == "test"], d[d.part == "val"]
    out_slices, out_pats, rule_choice, fold_auc = [], [], [], []
    for k, tk in te.groupby("fold"):
        vk = va[va.fold == k]
        t_sl = youden(vk.label.values, vk.y_prob.values)
        v_mean = agg(vk, "mean")
        t_pt = youden(v_mean.label.values, v_mean.score.values)
        aucs = {}
        for r in RULES:
            vr = agg(vk, r)
            aucs[r] = roc_auc_score(vr.label, vr.score) if vr.label.nunique() == 2 else np.nan
        best = max(RULES, key=lambda r: (np.nan_to_num(aucs[r], nan=-1), r == "mean"))
        rule_choice.append(best)
        s = tk.copy()
        s["thr_slice"] = t_sl
        for tg in SENS_TARGETS:
            s[f"thr_s{int(tg * 100)}"] = thr_for_sens(vk.label.values, vk.y_prob.values, tg)
        out_slices.append(s)
        pt = agg(tk, "mean").rename(columns={"score": "mean"})
        for r in RULES:
            pt[r] = agg(tk, r).score
        pt["chosen"] = pt[best]
        pt["thr_pat"] = t_pt
        pt["fold"] = k
        out_pats.append(pt)
        fold_auc.append(roc_auc_score(tk.label, tk.y_prob) if tk.label.nunique() == 2 else np.nan)
    S = pd.concat(out_slices)
    P = pd.concat(out_pats)
    P.index.name = "patient_id"
    return S, P.reset_index(), rule_choice, fold_auc


def pooled(S, P):
    """One row per patient. Under the image-level protocol a patient's slices are spread over
    several test folds: the patient score is then the mean of ALL its out-of-fold slices, and
    the patient threshold the mean of the fold thresholds involved."""
    if not P.patient_id.duplicated().any():
        return P
    g = S.groupby("patient_id")
    Q = pd.DataFrame({"label": g.label.max(), "mean": g.y_prob.mean()})
    Q["chosen"] = Q["mean"]
    Q["thr_pat"] = P.groupby("patient_id").thr_pat.mean()
    return Q.reset_index()


def point_metrics(S, P):
    P = pooled(S, P)
    m = {"slice_auc": roc_auc_score(S.label, S.y_prob),
         "pat_auc_mean": roc_auc_score(P.label, P["mean"]),
         "pat_auc_chosen": roc_auc_score(P.label, P["chosen"]),
         "slice_brier": float(((S.y_prob - S.label) ** 2).mean()),
         "pat_brier": float(((P["mean"] - P.label) ** 2).mean())}
    for k, v in binm(S.label.values, (S.y_prob >= S.thr_slice).astype(int).values).items():
        m["slice_" + k] = v
    for k, v in binm(P.label.values, (P["mean"] >= P.thr_pat).astype(int).values).items():
        m["pat_" + k] = v
    m["pat_tumor_detected_at_0.5"] = int(((P["mean"] >= 0.5) & (P.label == 1)).sum())
    return m


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reruns")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out)
    files = [f for f in ("preds.csv", "preds_finetune.csv", "preds_extra.csv") if (out / f).exists()]
    D = pd.concat([pd.read_csv(out / f) for f in files], ignore_index=True)
    print("read " + ", ".join(files))
    D["patient_id"] = D.patient_id.astype(str)

    res = {}            # (run, backbone, seed) -> (S, P, rules, fold_auc)
    seed_rows = []
    for key, d in D.groupby(["run", "backbone", "seed"]):
        S, P, rules, fauc = evaluate_one(d)
        res[key] = (S, P, rules, fauc)
        m = point_metrics(S, P)
        m.update(dict(zip(["run", "backbone", "seed"], key)))
        m["fold_auc_mean"], m["fold_auc_sd"] = float(np.nanmean(fauc)), float(np.nanstd(fauc))
        m["rules_chosen"] = " ".join(rules)
        seed_rows.append(m)
    seeds = pd.DataFrame(seed_rows)
    lead = ["run", "backbone", "seed"]
    seeds = seeds[lead + [c for c in seeds.columns if c not in lead]]
    seeds.to_csv(out / "eval_seeds.csv", index=False)

    # bootstrap objects per patient set (group and image runs share patients; noambig differs)
    boots = {}

    def boot_for(P):
        pk = tuple(sorted(set(P.patient_id)))
        if pk not in boots:
            lab = P.groupby("patient_id").label.max()
            boots[pk] = PatientBoot(lab.index, lab.values, a.boot)
        return boots[pk]

    # main table: mean over seeds + CI of the seed-averaged statistic
    main_rows = []
    for (run, bb), g in seeds.groupby(["run", "backbone"]):
        keys = [(run, bb, s) for s in g.seed]
        P0 = pooled(res[keys[0]][0], res[keys[0]][1])
        bt = boot_for(P0)
        bs = {"slice_auc": [], "pat_auc_mean": [], "slice_ba": [], "pat_ba": []}
        Wsl = [bt.rows(res[k][0].patient_id.values) for k in keys]
        Wpt = [bt.rows(pooled(res[k][0], res[k][1]).patient_id.values) for k in keys]
        acc = {n: [] for n in bs}
        for i, k in enumerate(keys):
            S, P = res[k][0], pooled(res[k][0], res[k][1])
            ws, wp = Wsl[i], Wpt[i]
            acc["slice_auc"].append(wauc_many(S.label.values, S.y_prob.values, ws))
            acc["pat_auc_mean"].append(wauc_many(P.label.values, P["mean"].values, wp))
            for nm, W_, yh, y in (("slice_ba", ws, (S.y_prob >= S.thr_slice).values, S.label.values),
                                  ("pat_ba", wp, (P["mean"] >= P.thr_pat).values, P.label.values)):
                se = (W_ * (yh & (y == 1))).sum(1) / np.maximum((W_ * (y == 1)).sum(1), 1e-9)
                sp = (W_ * (~yh & (y == 0))).sum(1) / np.maximum((W_ * (y == 0)).sum(1), 1e-9)
                acc[nm].append((se + sp) / 2)
        for n in bs:
            bs[n] = list(np.nanmean(np.vstack(acc[n]), axis=0))
        row = {"run": run, "backbone": bb, "n_seeds": len(keys)}
        for c in seeds.columns:
            if c in lead or c == "rules_chosen":
                continue
            row[c] = g[c].mean()
            row[c + "_sd_seeds"] = g[c].std(ddof=1) if len(g) > 1 else np.nan
        for n, v in bs.items():
            row[n + "_ci_lo"], row[n + "_ci_hi"] = ci(v)
        main_rows.append(row)
        print(f"  {run:10s} {bb:12s} slice AUC {row['slice_auc']:.3f} "
              f"({row['slice_auc_ci_lo']:.3f}-{row['slice_auc_ci_hi']:.3f})  "
              f"patient AUC {row['pat_auc_mean']:.3f}")
    main = pd.DataFrame(main_rows)
    main.to_csv(out / "eval_main.csv", index=False)

    # aggregation rules (R1-8): patient AUC per rule, mean over seeds, paired diff vs mean
    rule_rows = []
    for (run, bb), g in seeds.groupby(["run", "backbone"]):
        keys = [(run, bb, s) for s in g.seed]
        bt = boot_for(res[keys[0]][1])
        Wp = [bt.rows(res[k][1].patient_id.values) for k in keys]
        chosen = pd.Series(sum((res[k][2] for k in keys), [])).value_counts()
        for r in RULES:
            pts = [roc_auc_score(res[k][1].label, res[k][1][r]) for k in keys]
            dd = np.vstack([wauc_many(res[k][1].label.values, res[k][1][r].values, Wp[i]) -
                            wauc_many(res[k][1].label.values, res[k][1]["mean"].values, Wp[i])
                            for i, k in enumerate(keys)])
            lo, hi = ci(np.nanmean(dd, axis=0))
            rule_rows.append({"run": run, "backbone": bb, "rule": r, "pat_auc": np.mean(pts),
                              "diff_vs_mean": np.mean(pts) - np.mean(
                                  [roc_auc_score(res[k][1].label, res[k][1]["mean"]) for k in keys]),
                              "diff_ci_lo": lo, "diff_ci_hi": hi,
                              "times_chosen_on_val": int(chosen.get(r, 0)),
                              "folds_x_seeds": 5 * len(keys)})
    pd.DataFrame(rule_rows).to_csv(out / "eval_rules.csv", index=False)

    # paired comparisons (R1-5, R1-6)
    comps = []
    bbs = sorted(seeds.backbone.unique())
    ref = "vgg16" if "vgg16" in bbs else bbs[0]
    for aug in ("", "_aug"):
        comps.append((("image" + aug, ref), ("group" + aug, ref), "image-level minus group-exclusive"))
    for bb in bbs:
        if bb != ref:
            comps.append((("group", bb), ("group", ref), f"{bb} minus {ref}"))
        comps.append((("group_aug", bb), ("group", bb), f"{bb}: augmentation minus none"))
    if ("finetune", "vgg16_ft") in set(zip(seeds.run, seeds.backbone)):
        comps.append((("finetune", "vgg16_ft"), ("group", ref), f"fine-tuned VGG16 minus frozen {ref} head"))
    for run in ("extra_lr", "extra_mil"):
        for bb in bbs:
            if (run, bb) in set(zip(seeds.run, seeds.backbone)):
                comps.append(((run, bb), ("group", bb), f"{bb}: {run} minus MLP head"))
    pair_rows = []
    for A, B, label in comps:
        sa = set(seeds[(seeds.run == A[0]) & (seeds.backbone == A[1])].seed)
        sb = set(seeds[(seeds.run == B[0]) & (seeds.backbone == B[1])].seed)
        common = sorted(sa & sb)
        if not common:
            continue
        bt = boot_for(pooled(*res[(B[0], B[1], common[0])][:2]))
        for metric in ("slice_auc", "pat_auc_mean"):
            pt, bd = [], []
            for s in common:
                Sa, Pa = res[(A[0], A[1], s)][:2]
                Sb, Pb = res[(B[0], B[1], s)][:2]
                Pa, Pb = pooled(Sa, Pa), pooled(Sb, Pb)
                if metric == "slice_auc":
                    xa, xb = (Sa.label.values, Sa.y_prob.values), (Sb.label.values, Sb.y_prob.values)
                    wa, wb = bt.rows(Sa.patient_id.values), bt.rows(Sb.patient_id.values)
                else:
                    xa, xb = (Pa.label.values, Pa["mean"].values), (Pb.label.values, Pb["mean"].values)
                    wa, wb = bt.rows(Pa.patient_id.values), bt.rows(Pb.patient_id.values)
                pt.append(roc_auc_score(*xa) - roc_auc_score(*xb))
                bd.append(wauc_many(*xa, wa) - wauc_many(*xb, wb))
            lo, hi = ci(np.nanmean(np.vstack(bd), axis=0))
            pair_rows.append({"comparison": label, "a": f"{A[0]}/{A[1]}", "b": f"{B[0]}/{B[1]}",
                              "metric": metric, "seeds": len(common), "diff": np.mean(pt),
                              "ci_lo": lo, "ci_hi": hi})
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(out / "eval_paired.csv", index=False)

    # operating points on validation-chosen thresholds (R1-7)
    op_rows = []
    for (run, bb, s), (S, P, _, _) in res.items():
        for tg in SENS_TARGETS:
            m = binm(S.label.values, (S.y_prob >= S[f"thr_s{int(tg * 100)}"]).astype(int).values)
            op_rows.append({"run": run, "backbone": bb, "seed": s, "val_sensitivity_target": tg,
                            "test_sens": m["sens"], "test_spec": m["spec"], "test_ba": m["ba"]})
    ops = pd.DataFrame(op_rows).groupby(["run", "backbone", "val_sensitivity_target"]).mean(
        numeric_only=True).drop(columns="seed").reset_index()
    ops.to_csv(out / "eval_oppoints.csv", index=False)

    # summary
    pd.set_option("display.width", 200)
    cols = ["run", "backbone", "n_seeds", "slice_auc", "slice_auc_ci_lo", "slice_auc_ci_hi",
            "fold_auc_mean", "fold_auc_sd", "pat_auc_mean", "pat_auc_mean_ci_lo",
            "pat_auc_mean_ci_hi", "pat_auc_chosen", "slice_ba", "slice_sens", "slice_spec",
            "slice_precision", "slice_f1", "slice_brier", "pat_ba", "pat_sens", "pat_spec",
            "pat_tumor_detected_at_0.5"]
    txt = ["MAIN (mean over seeds; CI = patient bootstrap of the seed-averaged value)",
           main[[c for c in cols if c in main]].round(3).to_string(index=False), "",
           "PAIRED DIFFERENCES", pairs.round(3).to_string(index=False), "",
           "AGGREGATION RULES", pd.DataFrame(rule_rows).round(3).to_string(index=False), "",
           "OPERATING POINTS (threshold reaching the target sensitivity on validation slices)",
           ops.round(3).to_string(index=False)]
    (out / "eval_summary.txt").write_text("\n".join(txt))
    print("\n".join(txt))


if __name__ == "__main__":
    main()

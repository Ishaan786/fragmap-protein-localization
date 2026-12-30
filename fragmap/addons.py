# Add-on analyses: "I am not sure" (conformal), signal-vs-prefix biology check, simple fix.
import numpy as np
import pandas as pd

from . import analysis, conformal, cuts, metrics
from .data import HIDE_GROUPS, K, signal_indices
from .heads import Head

POOL = ("full", "N", "C", "M", "S")
FRAG_POOL = ("N", "C", "M", "S")


def _rows(ctx, part, cut_names):
    ids = [cuts.CUT_ID[c] for c in cut_names]
    return np.flatnonzero((ctx.part_of_vid == part) & np.isin(ctx.V["cut"], ids))


# ------------------------------------------------------------------ "I am not sure"
def conformal_heads(ctx, X, C_by_fold, log=print):
    """For each test partition k: train on three partitions, keep (k+2)%5 for calibration, test on k.

    The head is the same logistic regression as the main analysis, trained on full-length proteins only,
    with the regularization strength chosen in the main cross-validation for fold k.
    """
    out = []
    for k in ctx.fold_ids:
        c = (k + 2) % 5
        tr = np.flatnonzero((ctx.part != k) & (ctx.part != c))
        head = Head(C_by_fold[k]).fit(X[ctx.full_vid[tr]], ctx.y[tr])
        rc, rk = _rows(ctx, c, POOL), _rows(ctx, k, POOL)
        out.append({"k": k, "c": c, "rc": rc, "rk": rk,
                    "pc": analysis._predict_rows(head, X, rc), "pk": analysis._predict_rows(head, X, rk),
                    "converged": head.converged})
        log("  conformal head, test partition %d, calibration partition %d, train rows %d, converged=%s"
            % (k, c, len(tr), head.converged))
    return out


def _regime_records(ctx, folds, alpha, cal_cuts, test_cuts, method):
    V = ctx.V
    cal_ids, test_ids = [cuts.CUT_ID[c] for c in cal_cuts], [cuts.CUT_ID[c] for c in test_cuts]
    recs = []
    for f in folds:
        mc, mk = np.isin(V["cut"][f["rc"]], cal_ids), np.isin(V["cut"][f["rk"]], test_ids)
        vc, pc, vk, pk = f["rc"][mc], f["pc"][mc], f["rk"][mk], f["pk"][mk]
        sc = conformal.lac_scores(pc, ctx.y[V["pid"][vc]])
        bc, bk = conformal.length_bin(V["n"][vc]), conformal.length_bin(V["n"][vk])
        qh = conformal.mondrian_qhat(sc, bc, alpha) if method == "mondrian" else conformal.global_qhat(sc, alpha)
        sets = conformal.prediction_sets(pk, bk, qh)
        yk = ctx.y[V["pid"][vk]]
        size = sets.sum(axis=1)
        cov = sets[np.arange(len(yk)), yk]
        single = size == 1
        recs.append({"pid": V["pid"][vk], "bin": bk, "cut": V["cut"][vk], "cov": cov, "size": size,
                     "single": single, "single_ok": single & cov, "empty": size == 0})
    return {k: np.concatenate([r[k] for r in recs]) for k in recs[0]}


def _ratio(Wd, pid, num, den, n_all):
    a = np.bincount(pid, weights=num.astype(np.float64), minlength=n_all)
    b = np.bincount(pid, weights=den.astype(np.float64), minlength=n_all)
    if b.sum() == 0:
        return np.nan, (np.nan, np.nan)
    point = a.sum() / b.sum()
    denb = Wd @ b
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (Wd @ a) / denb
    return float(point), metrics.percentile_ci(boot)


def _summarize(ctx, Wd, rec, gid, names, regime):
    rows = []
    n_all = len(ctx.y)
    for g, name in names:
        m = gid == g if g is not None else np.ones(len(rec["pid"]), dtype=bool)
        if not m.any():
            continue
        pid = rec["pid"][m]
        one = np.ones(m.sum())
        row = {"regime": regime, "group": name, "n_fragments": int(m.sum()), "n_proteins": int(len(np.unique(pid)))}
        for col, num, den in (("coverage", rec["cov"][m], one), ("mean_set_size", rec["size"][m], one),
                              ("singleton_share", rec["single"][m], one),
                              ("singleton_accuracy", rec["single_ok"][m], rec["single"][m]),
                              ("empty_share", rec["empty"][m], one)):
            p, (lo, hi) = _ratio(Wd, pid, num, den, n_all)
            row[col], row[col + "_lo"], row[col + "_hi"] = p, lo, hi
        rows.append(row)
    return rows


REGIMES = [
    ("mondrian_cal_all_test_all", POOL, POOL, "mondrian"),
    ("global_cal_all_test_all", POOL, POOL, "global"),
    ("mondrian_cal_NC_test_MS", ("N", "C"), ("M", "S"), "mondrian"),
    ("global_cal_NC_test_MS", ("N", "C"), ("M", "S"), "global"),
    ("mondrian_cal_MS_test_NC", ("M", "S"), ("N", "C"), "mondrian"),
    ("global_cal_full_test_fragments", ("full",), FRAG_POOL, "global"),
    ("mondrian_cal_full_test_fragments", ("full",), FRAG_POOL, "mondrian"),
]


def conformal_tables(ctx, folds, W, alpha=0.1):
    """Coverage etc. by observed-length bin (and by cut type) for every regime."""
    Wd = W.astype(np.float64)
    by_bin, by_cut = [], []
    bin_names = [(b, conformal.BIN_NAMES[b]) for b in range(conformal.N_BINS)] + [(None, "all")]
    cut_names = [(cuts.CUT_ID[c], c) for c in POOL]
    for name, cal_cuts, test_cuts, method in REGIMES:
        rec = _regime_records(ctx, folds, alpha, cal_cuts, test_cuts, method)
        by_bin += _summarize(ctx, Wd, rec, rec["bin"], bin_names, name)
        by_cut += _summarize(ctx, Wd, rec, rec["cut"], cut_names, name)
    for rows in (by_bin, by_cut):
        for r in rows:
            r["alpha"] = alpha
    return pd.DataFrame(by_bin), pd.DataFrame(by_cut)


# ------------------------------------------------------------------ signal vs. prefix length
def _vid_of(ctx, cut, k):
    V = ctx.V
    m = (V["cut"] == cuts.CUT_ID[cut]) & np.isclose(V["param"], float(k))
    out = np.full(len(ctx.y), -1, dtype=np.int64)
    out[V["pid"][m]] = np.flatnonzero(m)
    return out


REL_BINS = [(-1e9, -10, "prefix ends more than 10 before the signal ends"),
            (-10, 0, "prefix ends 1-10 before the signal ends"),
            (0, 10, "prefix covers the signal by 0-9 residues"),
            (10, 30, "prefix covers the signal by 10-29 residues"),
            (30, 1e9, "prefix covers the signal by 30 or more")]


def signal_prefix_table(ctx, signals, proba, W, groups=("SP", "MT")):
    """Accuracy and true-class probability of N-terminal prefixes (first k residues) in relation to where the
    annotated signal ends. One row per (signal group, relative-length bin). Descriptive only."""
    Wd = W.astype(np.float64)
    n_all = len(ctx.y)
    pid_of = dict(zip(ctx.P["acc"], ctx.P["pid"]))
    vids = {k: _vid_of(ctx, "Nk", k) for k in cuts.ABS_K}
    rows = []
    for g in groups:
        types = HIDE_GROUPS[g][0]
        recs = []
        for acc, t, ann in zip(signals["acc"], signals["types"], signals["ann"]):
            if t not in types:
                continue
            idx = signal_indices(ann, g)
            if len(idx) == 0:
                continue
            pid = pid_of[acc]
            end = int(idx.max()) + 1
            for k in cuts.ABS_K:
                v = vids[k][pid]
                if v < 0:
                    continue
                p = proba[v]
                recs.append((pid, k - end, float(p[ctx.y[pid]]), float(p.argmax() == ctx.y[pid])))
        if not recs:
            continue
        a = np.array(recs)
        pid, rel, ptrue, ok = a[:, 0].astype(np.int64), a[:, 1], a[:, 2], a[:, 3]
        for lo_, hi_, label in REL_BINS:
            m = (rel >= lo_) & (rel < hi_)
            if not m.any():
                continue
            row = {"group": g, "bin": label, "n_pairs": int(m.sum()), "n_proteins": int(len(np.unique(pid[m])))}
            for col, num in (("accuracy", ok[m]), ("p_true", ptrue[m])):
                pnt, (lo, hi) = _ratio(Wd, pid[m], num, np.ones(m.sum()), n_all)
                row[col], row[col + "_lo"], row[col + "_hi"] = pnt, lo, hi
            rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ simple fix
def simple_fix(ctx, X, C_by_fold, W, configs, n_aug=6, seed=0, log=print):
    """configs: {name: tuple of cut names to draw training fragments from}. Returns {name: (result, curves)}."""
    out = {}
    for cname, cut_names in configs.items():
        log(" simple fix '%s': fragments from %s, %d per protein" % (cname, cut_names, n_aug))
        res = analysis.cv_augmented(ctx, X, cut_names, n_aug, C_by_fold, seed=seed, log=log)
        out[cname] = (res, analysis.compute_curves(ctx, res["proba"], W, name=cname))
    return out


def gain_table(cur_new, cur_base, cut_names=cuts.FRAC_CUTS, fracs=cuts.FRACS):
    """Macro-F1 of the new head minus the old head, with paired bootstrap intervals; 'full' included."""
    rows = []
    keys = [("full", 1.0)] + [(c, f) for c in cut_names for f in fracs]
    for key in keys:
        d, lo, hi = analysis.paired_diff(cur_new, key, cur_base, key)
        rows.append({"new": cur_new.name, "base": cur_base.name, "cut": key[0], "param": key[1],
                     "f1_base": cur_base.point(*key), "f1_new": cur_new.point(*key), "gain": d, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def mean_gain(cur_new, cur_base, cut_name, fracs):
    """Gain averaged over fractions, with a paired bootstrap interval."""
    dn = np.mean([cur_new.f1(cut_name, f) for f in fracs], axis=0)
    db = np.mean([cur_base.f1(cut_name, f) for f in fracs], axis=0)
    pt = np.mean([cur_new.point(cut_name, f) for f in fracs]) - np.mean([cur_base.point(cut_name, f) for f in fracs])
    lo, hi = metrics.percentile_ci(dn - db)
    return float(pt), lo, hi

# Data build, model evaluation and result saving shared by the composition baselines (run here)
# and by the ESM-2 runs (run on Colab).
import json
import os

import numpy as np
import pandas as pd

from . import analysis, conformal, cuts, data, metrics
from .data import CLASSES, K

# Fingerprints of the inputs and of the variant table, checked on every run.
EXPECTED = {
    "loc_sha256": "29a07b293fed2994a966b70bdcd6bacc59915b8b01fa200cb2b07d8db18384a2",
    "sig_sha256": "a2d856807aae050f18ce5b6cc65e1034305b6f1c588a79bf0ee8695e50afc707",
    "n_proteins": 19129,
    "n_variants": 1349000,
    "variant_table_sha256": "30ed5cfd30f596a49bd0fa94c9db60634720ab24531934495eca8b971550b369",
}
BOOT_B = 1000
BOOT_SEED = 20261225


def build_data(loc_csv, sig_csv, check=True):
    """Everything deterministic that depends only on the two DeepLoc 2.0 CSV files."""
    loc_h, sig_h = data.file_sha256(loc_csv), data.file_sha256(sig_csv)
    P, rep = data.load_localization(loc_csv)
    S, srep = data.load_signals(sig_csv, P)
    V = cuts.build_variant_table(P)
    H, hinfo = cuts.build_hide_table(P, S)
    info = {"loc_sha256": loc_h, "sig_sha256": sig_h, "n_proteins": int(len(P)),
            "n_variants": int(len(V["pid"])),
            "variant_table_sha256": cuts.table_hash(V, P["acc"].tolist()),
            "hide_table_sha256": cuts.table_hash(H, [a for a, _ in hinfo["kept"]]),
            "n_hide_rows": int(len(H["pid"])), "n_hide_proteins": int(len(hinfo["kept"])),
            "hide_dropped": [list(map(str, d)) for d in hinfo["dropped"]],
            "data_report": rep, "signal_report": srep}
    if check:
        bad = {k: (info[k], v) for k, v in EXPECTED.items() if info[k] != v}
        if bad:
            raise ValueError("input or table fingerprints differ from the pre-registered ones: %s" % bad)
    return P, S, V, H, info


def make_ctx(P, V, H):
    ctx = analysis.Ctx(P, V, H)
    W = metrics.bootstrap_weights(ctx.part, BOOT_B, BOOT_SEED)
    return ctx, W


def majority_proba(ctx):
    """Always predicts the most frequent training class of each fold."""
    proba = np.full((ctx.nv, K), np.nan, dtype=np.float32)
    for k in ctx.fold_ids:
        tr = ctx.part != k
        maj = int(np.bincount(ctx.y[tr], minlength=K).argmax())
        rows = np.flatnonzero((ctx.part_of_vid == k) & ctx.has_feat)
        proba[rows] = 0.0
        proba[rows, maj] = 1.0
    return proba


def evaluate(ctx, W, proba, probaH, name):
    """All summaries that come from one set of out-of-fold probabilities."""
    out = {"name": name}
    cur = analysis.compute_curves(ctx, proba, W, name=name)
    cur_long = analysis.compute_curves(ctx, proba, W, min_L=301, name=name, only=("full", "Nk", "Ck"))
    out["cur"], out["cur_long"] = cur, cur_long
    out["curves"] = cur.df()
    out["l90"] = analysis.l90_table(cur)
    out["k90"] = analysis.k90_table(cur_long)
    out["settle"], out["settle_f50"] = analysis.settle_table(ctx, proba, W, name=name)
    if probaH is not None and ctx.H is not None:
        out["hide"] = analysis.hide_effects(ctx, proba, probaH, W, name=name)
    return out


def save_eval(outdir, ev):
    os.makedirs(outdir, exist_ok=True)
    name = ev["name"]
    ev["curves"].to_csv(os.path.join(outdir, "curves_%s.csv" % name), index=False)
    ev["l90"].to_csv(os.path.join(outdir, "l90_%s.csv" % name), index=False)
    ev["k90"].to_csv(os.path.join(outdir, "k90_%s.csv" % name), index=False)
    if "settle" in ev:
        ev["settle"].to_csv(os.path.join(outdir, "settle_%s.csv" % name), index=False)
        ev["settle_f50"].to_csv(os.path.join(outdir, "settle_f50_%s.csv" % name), index=False)
    if "hide" in ev:
        ev["hide"].to_csv(os.path.join(outdir, "hide_%s.csv" % name), index=False)
    np.savez_compressed(os.path.join(outdir, "curves_%s.npz" % name), **ev["cur"].pack())
    np.savez_compressed(os.path.join(outdir, "curves_long_%s.npz" % name), **ev["cur_long"].pack())


def load_eval_curves(outdir, name):
    cur = analysis.Curves.unpack(dict(np.load(os.path.join(outdir, "curves_%s.npz" % name))), name)
    cur_long = analysis.Curves.unpack(dict(np.load(os.path.join(outdir, "curves_long_%s.npz" % name))), name)
    return cur, cur_long


FIX_CONFIGS = {"aug_all": ("N", "C", "M", "S"), "aug_NC": ("N", "C")}


def head_info(res):
    return {"C_by_fold": {int(k): float(v) for k, v in res["C"].items()},
            "inner_macro_f1": {int(k): {str(c): float(s) for c, s in t.items()} for k, t in res["inner"].items()},
            "converged": {int(k): bool(v) for k, v in res["converged"].items()}}


def run_addons(ctx, W, X, res, ev, name, outdir, S, do_fix=True, n_aug=6, log=print):
    """'I am not sure' tables, signal-vs-prefix table and (optionally) the simple-fix comparison for one model."""
    from . import addons
    os.makedirs(outdir, exist_ok=True)
    folds = addons.conformal_heads(ctx, X, res["C"], log=log)
    conv = {int(f["k"]): bool(f["converged"]) for f in folds}
    for alpha in (0.1, 0.2):
        by_bin, by_cut = addons.conformal_tables(ctx, folds, W, alpha=alpha)
        for df, tag in ((by_bin, "by_length"), (by_cut, "by_cut")):
            df.insert(0, "head", name)
            df.to_csv(os.path.join(outdir, "conformal_%s_%s_alpha%02d.csv" % (tag, name, int(round(alpha * 100)))), index=False)
    spt = addons.signal_prefix_table(ctx, S, res["proba"], W)
    spt.insert(0, "head", name)
    spt.to_csv(os.path.join(outdir, "signal_prefix_%s.csv" % name), index=False)
    out = {"conformal_converged": conv}
    if do_fix:
        fix = addons.simple_fix(ctx, X, res["C"], W, FIX_CONFIGS, n_aug=n_aug, log=lambda *a: None)
        out["fix_converged"] = {c: {int(k): bool(v) for k, v in r["converged"].items()} for c, (r, _) in fix.items()}
        for cname, (r, cur) in fix.items():
            np.savez_compressed(os.path.join(outdir, "curves_%s_%s.npz" % (name, cname)), **cur.pack())
            g = addons.gain_table(cur, ev["cur"])
            g.insert(0, "head", name)
            g.to_csv(os.path.join(outdir, "fix_gain_%s_%s.csv" % (name, cname)), index=False)
    return out


def json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def dump_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=json_default, sort_keys=True)

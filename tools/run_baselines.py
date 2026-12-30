# Rebuilds the composition-only baselines (majority class, B1, B2, B3) from the two DeepLoc 2.0 CSV files with the same
# functions the ESM-2 runs use, and optionally compares every file it writes with a folder of saved results.
#
# Run:  python run_baselines.py <loc_csv> <sig_csv> <out_dir> [<saved_results_dir_to_compare>]
# About 15 minutes on 2 CPUs and 8 GB of memory. Needs no GPU and no protein model.
import json
import os
import platform
import resource
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from fragmap import analysis, cuts, features, pipeline  # noqa: E402

HEADS = ("B1", "B2", "B3")


def maxrss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def run(loc_csv, sig_csv, out_dir, log=print):
    """Writes the same result files as the ESM-2 runs (curves, L90, K90, hide-the-clue, settle, conformal, simple fix)."""
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    P, S, V, H, info = pipeline.build_data(loc_csv, sig_csv, check=True)
    ctx, W = pipeline.make_ctx(P, V, H)
    log("data built and fingerprints checked | proteins %d | variants %d | edited sequences %d"
        % (len(P), len(V["pid"]), len(H["pid"])))

    # the classifier that always answers the most frequent training class of each fold
    ev = pipeline.evaluate(ctx, W, pipeline.majority_proba(ctx), None, name="majority")
    pipeline.save_eval(out_dir, ev)
    log("majority class done")

    t1 = time.time()
    X_all = features.featurize_variants(P, V, kinds=HEADS)
    XH_all = features.featurize_seq_iter(cuts.hide_sequences(P, S, H), len(H["pid"]), kinds=HEADS)
    log("composition features for %d variants and %d edited sequences in %.0f s" % (ctx.nv, len(H["pid"]), time.time() - t1))

    heads = {}
    seconds = {}
    for name in HEADS:
        t2 = time.time()
        log("=== %s ===" % name)
        res = analysis.cv_full_trained(ctx, X_all[name], XH_all[name], log=log)
        ev = pipeline.evaluate(ctx, W, res["proba"], res["probaH"], name=name)
        pipeline.save_eval(out_dir, ev)
        add = pipeline.run_addons(ctx, W, X_all[name], res, ev, name, out_dir, S, do_fix=True, log=log)
        heads[name] = {"head": pipeline.head_info(res), **add}
        seconds[name] = round(time.time() - t2)
        log("%s finished in %d s" % (name, seconds[name]))
    pipeline.dump_json(os.path.join(out_dir, "heads_baselines.json"), heads)
    import sklearn
    run_info = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "sklearn": sklearn.__version__, "seconds_total": round(time.time() - t0), "seconds_per_head": seconds,
                "maxrss_gb": round(maxrss_gb(), 2), "table_hash": info["variant_table_sha256"]}
    pipeline.dump_json(os.path.join(out_dir, "run_info_baselines.json"), run_info)
    log("done: %s" % json.dumps(run_info))
    return run_info


# ------------------------------------------------------------------ comparison with saved results
def _max_diff_array(a, b):
    """(max absolute difference, shapes agree). Non-numeric arrays count as 0 when equal and 1 when not."""
    if a.shape != b.shape:
        return float("inf"), False
    if a.dtype.kind in "fc" or b.dtype.kind in "fc":
        a, b = a.astype(np.float64), b.astype(np.float64)
        both_nan = np.isnan(a) & np.isnan(b)
        one_nan = np.isnan(a) ^ np.isnan(b)
        if one_nan.any():
            return float("inf"), True
        d = np.abs(np.where(both_nan, 0.0, a) - np.where(both_nan, 0.0, b))
        return float(d.max()) if d.size else 0.0, True
    same = pd.Series(a.ravel()).equals(pd.Series(b.ravel()))       # equal NaNs in equal places count as equal
    return (0.0 if same else 1.0), True


def _max_diff_json(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return float("inf")
        return max([_max_diff_json(a[k], b[k]) for k in a] or [0.0])
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return float("inf")
        return max([_max_diff_json(x, y) for x, y in zip(a, b)] or [0.0])
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b))
    return 0.0 if a == b else 1.0


def compare_file(path_new, path_old):
    """Largest absolute difference between two result files of the same name (inf when the layout differs)."""
    if path_old.endswith(".csv"):
        da, db = pd.read_csv(path_old), pd.read_csv(path_new)
        if list(da.columns) != list(db.columns) or da.shape != db.shape:
            return float("inf")
        worst = 0.0
        for c in da.columns:
            d, _ = _max_diff_array(da[c].to_numpy(), db[c].to_numpy())
            worst = max(worst, d)
        return worst
    if path_old.endswith(".npz"):
        with np.load(path_old) as za, np.load(path_new) as zb:
            if sorted(za.files) != sorted(zb.files):
                return float("inf")
            return max([_max_diff_array(za[k], zb[k])[0] for k in za.files] or [0.0])
    if path_old.endswith(".json"):
        with open(path_old) as fa, open(path_new) as fb:
            return _max_diff_json(json.load(fa), json.load(fb))
    return 0.0


def compare_dirs(new_dir, old_dir, tol=1e-6):
    """Compares every file of `old_dir` with the file of the same name in `new_dir`."""
    rows = []
    for f in sorted(os.listdir(old_dir)):
        pn, po = os.path.join(new_dir, f), os.path.join(old_dir, f)
        if not os.path.isfile(po):
            continue
        if not os.path.exists(pn):
            rows.append({"file": f, "max_abs_diff": float("inf"), "status": "missing in the new run"})
            continue
        d = compare_file(pn, po)
        rows.append({"file": f, "max_abs_diff": d,
                     "status": "identical" if d == 0 else ("within tolerance" if d <= tol else "DIFFERENT")})
    extra = sorted(f for f in os.listdir(new_dir) if os.path.isfile(os.path.join(new_dir, f))
                   and not os.path.exists(os.path.join(old_dir, f)))
    df = pd.DataFrame(rows)
    return df, extra


def main(loc_csv, sig_csv, out_dir, compare_dir=None):
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, "run_baselines_log.txt"), "a")

    def log(*a):
        msg = " ".join(str(x) for x in a)
        logf.write(time.strftime("%H:%M:%S ") + msg + "\n")
        logf.flush()
        print(msg, flush=True)

    run(loc_csv, sig_csv, out_dir, log=log)
    if compare_dir:
        df, extra = compare_dirs(out_dir, compare_dir)
        df.to_csv(os.path.join(out_dir, "comparison_with_saved.csv"), index=False)
        log("compared %d saved files: %s" % (len(df), df["status"].value_counts().to_dict()))
        log("largest difference over all files: %.3g" % df["max_abs_diff"].replace(np.inf, np.nan).max())
        bad = df[df["status"].isin(["DIFFERENT", "missing in the new run"])]
        for _, r in bad.iterrows():
            log("  %s: %s (max abs diff %s)" % (r["file"], r["status"], r["max_abs_diff"]))
        log("files only in the new run: %s" % extra)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)

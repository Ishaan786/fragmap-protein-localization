# Exploratory tables of the final write-up (not pre-registered), written from the saved result files.
#
# Usage:
#   python tools/make_exploratory.py --base results/baselines --esm results/esm --out exploratory/
#
# Writes four CSV files:
#   exploratory_size_effects.csv                       paired macro-F1 differences between ESM-2 sizes
#   exploratory_fold_by_fold_H1_3sizes.csv             first-part advantage in each of the five test partitions
#   exploratory_vs_best_counting_baseline_3sizes.csv   ESM-2 against the best of B1, B2, B3, cell by cell
#   exploratory_per_class_recall_precision_3sizes.csv  recall and precision per compartment from short ends
# Every number comes from the confusion matrices, per-partition scores and bootstrap draws saved by the runs
# (all groups share the same bootstrap weights, so the differences are paired). Nothing is trained here.
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fragmap import analysis, final_analysis, metrics  # noqa: E402
from fragmap.data import CLASSES  # noqa: E402

SIZES = ("8M", "35M", "150M")
BASES = ("B1", "B2", "B3")
FRACS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

PIECES = [  # label, (cut, param) in the main curves
    ("first part, 30% kept", ("N", 0.3)),
    ("last part, 30% kept", ("C", 0.3)),
    ("middle, 30% kept", ("M", 0.3)),
    ("scattered, 30% kept", ("S", 0.3)),
    ("scattered, 50% kept", ("S", 0.5)),
    ("whole protein", ("full", 1.0)),
]
SHORT_ENDS = [
    ("whole protein", ("full", 1.0)),
    ("first 10 residues", ("Nk", 10.0)),
    ("last 10 residues", ("Ck", 10.0)),
    ("first 30 residues", ("Nk", 30.0)),
    ("last 30 residues", ("Ck", 30.0)),
]


def size_effects(st):
    rows = []
    for big, small in (("35M", "8M"), ("150M", "35M"), ("150M", "8M")):
        cb, cs = st.cur(big), st.cur(small)
        for label, key in PIECES:
            d, lo, hi = analysis.paired_diff(cb, key, cs, key)
            rows.append({"bigger": big, "smaller": small, "pieces": label, "difference": d, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def fold_by_fold(st):
    rows = []
    for head in list(SIZES) + ["B3"]:
        c = st.cur(head)
        for f in (0.2, 0.3):
            for name, other in (("first part minus last part", "C"), ("first part minus middle", "M")):
                d = c.fold_f1[analysis.pkey("N", f)] - c.fold_f1[analysis.pkey(other, f)]
                rows.append({"head": head, "comparison": name, "frac": f, "folds_positive": int((d > 0).sum()),
                             "n_folds": int(len(d)), "min_fold_diff": float(d.min()), "max_fold_diff": float(d.max()),
                             "mean_fold_diff": float(d.mean())})
    return pd.DataFrame(rows)


def vs_best_baseline(st):
    base = {b: st.cur(b) for b in BASES}
    rows = []
    for head in SIZES:
        c = st.cur(head)
        cells = [("full", 1.0)] + [(cut, f) for cut in ("N", "C", "M", "S") for f in FRACS]
        for cut, f in cells:
            best = max(BASES, key=lambda b: base[b].point(cut, f))     # best by point estimate, first one on ties
            d, lo, hi = analysis.paired_diff(c, (cut, f), base[best], (cut, f))
            rows.append({"head": head, "cut": cut, "frac": f, "best_counting_baseline": best,
                         "esm_macro_f1": c.point(cut, f), "baseline_macro_f1": base[best].point(cut, f),
                         "difference": d, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def per_class(st):
    rows = []
    for head in SIZES:
        c = st.cur(head)
        for label, key in SHORT_ENDS:
            k = analysis.pkey(*key)
            conf = c.conf[k]
            rec = metrics.recall_from_conf(conf)
            n_pred = conf.sum(axis=0)
            total = conf.sum()
            for i, cls in enumerate(CLASSES):
                lo, hi = metrics.percentile_ci(c.boot_recall[k][:, i])
                rows.append({"head": head, "pieces": label, "class": cls, "n_true": int(conf[i].sum()),
                             "recall": float(rec[i]), "recall_lo": lo, "recall_hi": hi,
                             "precision": float(conf[i, i] / n_pred[i]) if n_pred[i] > 0 else float("nan"),
                             "n_predicted": int(n_pred[i]), "share_predicted_as_class": float(n_pred[i] / total)})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--esm", required=True)
    ap.add_argument("--out", required=True, help="folder for the four CSV files (made if missing)")
    a = ap.parse_args(argv)
    st = final_analysis.Store(a.base, a.esm)
    missing = [h for h in list(SIZES) + list(BASES) if not st.has(h)]
    if missing:
        sys.exit("results missing for: %s" % ", ".join(missing))
    os.makedirs(a.out, exist_ok=True)
    jobs = [("exploratory_size_effects.csv", size_effects),
            ("exploratory_fold_by_fold_H1_3sizes.csv", fold_by_fold),
            ("exploratory_vs_best_counting_baseline_3sizes.csv", vs_best_baseline),
            ("exploratory_per_class_recall_precision_3sizes.csv", per_class)]
    for name, fn in jobs:
        df = fn(st)
        df.to_csv(os.path.join(a.out, name), index=False)
        print("wrote %s (%d rows)" % (os.path.join(a.out, name), len(df)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Markdown tables of the main results, straight from the saved result files (no model is trained here).
#
# Usage:
#   python make_tables.py --base <folder with the baseline results> --esm <folder with <tag>/ ESM-2 results>
#                         --out results_tables.md [--models B1,B2,B3,8M,35M,150M]
# Every head in --models that has results gets its rows. Run it again after the ESM-2 results are unpacked.
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402

from fragmap import analysis, cuts, final_analysis  # noqa: E402
from fragmap.figures import GROUP_SHORT, MODEL_STYLE  # noqa: E402

CUT_LABEL = {"N": "first part", "C": "last part", "M": "middle", "S": "scattered"}
BIN_KEYS = ["<20", "20-39", "40-79", "80-149", "150-299", ">=300"]


def name(m):
    return MODEL_STYLE.get(m, {}).get("label", m)


def ci(v, lo, hi, nd=3, sign=False):
    f = "%+.*f" if sign else "%.*f"
    return (f + " [" + f + ", " + f + "]") % (nd, v, nd, lo, nd, hi)


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def t_whole(st, models):
    rows = []
    for m in ["majority"] + models:
        if not st.has(m):
            continue
        p = st.cur(m).pt[analysis.pkey("full", 1.0)]
        rows.append([name(m), ci(p["macro_f1"], p["f1_lo"], p["f1_hi"], 3), ci(p["accuracy"], p["acc_lo"], p["acc_hi"], 3),
                     "{:,}".format(int(p["n_proteins"]))])
    return table(["Head", "Macro-F1, whole protein [95% interval]", "Accuracy [95% interval]", "Proteins"], rows)


def t_fractions(st, models, fracs=(0.1, 0.3, 0.5, 0.9)):
    rows = []
    for m in models:
        if not st.has(m):
            continue
        c = st.cur(m)
        for f in fracs:
            rows.append([name(m), "%.1f" % f] + ["%.3f" % c.point(cut, f) for cut in cuts.FRAC_CUTS])
        rows.append([name(m), "1.0 (whole)"] + ["%.3f" % c.point("full", 1.0)] * 4)
    return table(["Head", "Fraction kept"] + [CUT_LABEL[c] for c in cuts.FRAC_CUTS], rows)


def t_paired(st, models, f=0.3):
    rows = []
    for m in models:
        if not st.has(m):
            continue
        c = st.cur(m)
        cells = []
        for a, b in (("N", "C"), ("N", "M"), ("N", "S"), ("S", "M")):
            d, lo, hi = analysis.paired_diff(c, (a, f), c, (b, f))
            cells.append(ci(d, lo, hi, 3, sign=True))
        rows.append([name(m)] + cells)
    return table(["Head", "first - last", "first - middle", "first - scattered", "scattered - middle"], rows)


def t_l90(st, models):
    rows = []
    for m in models:
        t = st.csv(m, "l90_%s.csv")
        if t is None:
            continue
        t = t.set_index("cut")
        cells = []
        for cut in cuts.FRAC_CUTS:
            r = t.loc[cut]
            s = ci(r["l90"], r["l90_lo"], r["l90_hi"], 3)
            cells.append(s + (" (reached already at 0.1)" if bool(r["censored_at_0.1"]) else ""))
        rows.append([name(m)] + cells)
    return table(["Head"] + [CUT_LABEL[c] for c in cuts.FRAC_CUTS], rows)


def t_k90(st, models):
    rows = []
    for m in models:
        if not st.has_file(m, "k90_%s.csv"):
            continue
        t = st.csv(m, "k90_%s.csv").set_index("cut")
        rows.append([name(m)] + [("%g [%g, %g]" % (t.loc[c, "k90_residues"], t.loc[c, "k90_lo"], t.loc[c, "k90_hi"])
                                  if pd.notna(t.loc[c, "k90_residues"]) else "not reached by 300") for c in ("Nk", "Ck")])
    return table(["Head", "first k residues", "last k residues"], rows)


def t_hide(st, m):
    t = st.csv(m, "hide_%s.csv")
    if t is None:
        return ""
    rows = []
    for g in ("SP", "MT", "PTS", "CHTH", "NLS"):
        r0 = t[t["group"] == g]
        if r0.empty:
            continue
        cells = []
        for e in ("del", "shuf", "gs"):
            r = r0[r0["edit"] == e]
            cells.append(ci(r["diff"].iloc[0], r["diff_lo"].iloc[0], r["diff_hi"].iloc[0], 3, sign=True) if len(r) else "")
        rows.append(["%s (%s), n = %d%s" % (GROUP_SHORT[g], g, int(r0["n_proteins"].iloc[0]),
                                            {"CHTH": ", not pre-registered", "NLS": ", secondary"}.get(g, ""))] + cells)
    return table(["Signal group", "Delete it", "Shuffle its letters", "Overwrite with Gly-Ser"], rows)


def t_biology(st, m, ks=(10, 30)):
    """Recall per compartment when only the first k or the last k residues are given, next to the whole-protein recall."""
    c = st.cur(m)
    full = analysis.class_recall_table(c, "full", 1.0).set_index("class")
    parts = {}
    for k in ks:
        parts[("N", k)] = analysis.class_recall_table(c, "Nk", k).set_index("class")
        parts[("C", k)] = analysis.class_recall_table(c, "Ck", k).set_index("class")
    rows = []
    for cl in full.index:
        r = full.loc[cl]
        cells = [ci(r["recall"], r["lo"], r["hi"], 3)]
        for k in ks:
            for cut in ("N", "C"):
                t = parts[(cut, k)].loc[cl]
                cells.append(ci(t["recall"], t["lo"], t["hi"], 3))
        rows.append(["%s (n = %s)" % (cl, "{:,}".format(int(r["n_true"])))] + cells)
    hdr = ["Compartment", "Whole protein"] + ["%s %d residues" % ("First" if cut == "N" else "Last", k)
                                              for k in ks for cut in ("N", "C")]
    return table(hdr, rows)


def t_conformal(st, m, tag="alpha10"):
    t = st.csv(m, "conformal_by_length_%s_" + tag + ".csv")
    if t is None:
        return ""
    reg = {k: t[t["regime"] == k].set_index("group") for k in
           ("global_cal_full_test_fragments", "global_cal_all_test_all", "mondrian_cal_all_test_all")}
    rows = []
    for b in BIN_KEYS:
        rows.append([b.replace(">=", "\u2265"),
                     "%.3f" % reg["global_cal_full_test_fragments"].loc[b, "coverage"],
                     "%.3f" % reg["global_cal_all_test_all"].loc[b, "coverage"],
                     "%.3f" % reg["mondrian_cal_all_test_all"].loc[b, "coverage"],
                     "%.2f" % reg["global_cal_all_test_all"].loc[b, "mean_set_size"],
                     "%.2f" % reg["mondrian_cal_all_test_all"].loc[b, "mean_set_size"]])
    return table(["Piece length (residues)", "Coverage: one cutoff from whole proteins", "Coverage: one cutoff, all lengths",
                  "Coverage: one cutoff per length bin", "Compartments named: one cutoff", "Compartments named: per bin"], rows)


def t_fix(st, m, fracs=(0.2, 0.5)):
    rows = []
    for cfg, label in (("aug_all", "pieces of all four kinds"), ("aug_NC", "first and last pieces only")):
        t = st.csv(m, "fix_gain_%s_" + cfg + ".csv")
        if t is None:
            continue
        cells = []
        for cut in cuts.FRAC_CUTS:
            for f in fracs:
                r = t[(t["cut"] == cut) & ((t["param"] - f).abs() < 1e-9)]
                cells.append(ci(r["gain"].iloc[0], r["lo"].iloc[0], r["hi"].iloc[0], 3, sign=True) if len(r) else "")
        r = t[t["cut"] == "full"].iloc[0]
        rows.append([label] + cells + [ci(r["gain"], r["lo"], r["hi"], 3, sign=True)])
    hdr = ["Trained on"] + ["%s, %.0f%%" % (CUT_LABEL[c], 100 * f) for c in cuts.FRAC_CUTS for f in fracs] + ["whole protein"]
    return table(hdr, rows)


def t_settle(st, models):
    rows = []
    for m in models:
        t = st.csv(m, "settle_f50_%s.csv")
        if t is None:
            continue
        t = t[t["class"] == "all"].set_index("cut")
        rows.append([name(m)] + ["%.1f [%.1f, %.1f]" % (t.loc[c, "f50"], t.loc[c, "f50_lo"], t.loc[c, "f50_hi"])
                                 for c in cuts.FRAC_CUTS] + ["%.3f" % t["right_at_full_length"].iloc[0]])
    return table(["Head"] + [CUT_LABEL[c] for c in cuts.FRAC_CUTS] + ["Share right with the whole protein"], rows)


def build(st, models, focus):
    parts = ["## Whole protein\n\n" + t_whole(st, models),
             "## Macro-F1 when only part of the protein is kept (point values; intervals are in curves_*.csv)\n\n" + t_fractions(st, models),
             "## Differences between kinds of piece at 30% kept (paired, 95% bootstrap interval)\n\n" + t_paired(st, models),
             "## L90: smallest fraction of the protein that keeps 90% of the whole-protein macro-F1\n\n" + t_l90(st, models),
             "## K90: fewest residues that keep 90% of the whole-protein macro-F1 (proteins longer than 300 residues)\n\n" + t_k90(st, models)]
    for m in models:
        h = t_hide(st, m)
        if h:
            parts.append("## Hide the clue, %s: loss of the right compartment's probability, signal edit minus random-block edit\n\n%s" % (name(m), h))
    for m in [x for x in models if x == focus or x in ("B3",)][:2]:
        parts.append("## Biology check, %s: recall by compartment from the first and the last residues\n\n%s" % (name(m), t_biology(st, m)))
    for m in [x for x in models if x == focus or x in ("B3",)][:2]:
        c = t_conformal(st, m)
        if c:
            parts.append("## \"I am not sure\", %s, 90%% target\n\n%s" % (name(m), c))
    for m in [x for x in models if st.has_file(x, "fix_gain_%s_aug_all.csv")]:
        parts.append("## Simple fix, %s: change in macro-F1 from training on pieces\n\n%s" % (name(m), t_fix(st, m)))
    parts.append("## Settling (exploratory): fraction at which half of the proteins that end up right have settled\n\n" + t_settle(st, models))
    return "\n\n".join(parts) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--esm", default="none_yet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="B1,B2,B3,8M,35M,150M")
    ap.add_argument("--focus", default="")
    a = ap.parse_args(argv)
    st = final_analysis.Store(a.base, a.esm)
    models = [m for m in a.models.split(",") if st.has(m)]
    if not models:
        sys.exit("no results found")
    text = build(st, models, a.focus or "B3")
    with open(a.out, "w") as f:
        f.write(text)
    print(text)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

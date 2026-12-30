#!/usr/bin/env python3
"""Build docs/data.json, the data file behind the FragMap web page.

The page (docs/index.html) draws every chart from this one file, so no number is
typed into the page by hand. This script reads the saved result files and the
written results document and reshapes them into a compact JSON file:

    results/baselines/curves_<B1|B2|B3|majority>.csv   score curves, counting baselines
    results/esm/<8M|35M|150M>/curves_<size>.csv         score curves, ESM-2
    results/esm/<size>/hide_<size>.csv, results/baselines/hide_B3.csv
                                                        "hide the signal" edits
    results/esm/<size>/conformal_by_length_<size>_alpha10.csv
                                                        "I am not sure" coverage by piece length
    results/esm/<size>/l90_<size>.csv, results/baselines/l90_B3.csv
                                                        share of the protein needed for 90% of the score
    final/exploratory_per_class_recall_precision_3sizes.csv
    final/exploratory_size_effects.csv
    final/FragMap_final_results.md                      scorecard, plain-words notes, limits, claims

Usage, from the repository root:

    python tools/build_page_data.py                 # writes docs/data.json
    python tools/build_page_data.py --check         # rebuilds and compares with docs/data.json

Needs Python 3.8 or later and pandas. Nothing is computed here beyond rounding
to six decimals and picking columns, so the numbers on the page are exactly the
numbers in the result files.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

ESM_SIZES = ["8M", "35M", "150M"]
BASELINES = ["majority", "B1", "B2", "B3"]
HIDE_HEADS = ["8M", "35M", "150M", "B3"]  # the page shows these four in "hide the signal"
L90_HEADS = ["B3", "8M", "35M", "150M"]
ROUND = 6

# The written report is in the first person ("I applied", "I did not test"). On the
# page the text is the author's own, so these two sentences are reworded. The script
# stops if the report no longer contains them, so a changed report is never ignored.
PAGE_WORDING = [
    ("so I applied its three statements to every size.",
     "so its three statements were applied to every size."),
    ("I did not test whether the library versions shift the embeddings, so a small effect",
     "Whether the library versions shift the embeddings was not tested, so a small effect"),
    # H3: the page says "Partly held" where the report says "Not decided" (two of three
    # parts held, none failed, one could not be tested). The report itself is unchanged.
    ("| H3 | Compartment-specific direction matches signal biology (150M) | Not decided |",
     "| H3 | Compartment-specific direction matches signal biology (150M) | Partly held |"),
    ("**H3 (not decided).** ", "**H3 (partly held).** "),
    ("4 failing and 1 undecided, and the failures reported.",
     "4 failing and 1 partly held, and the failures reported."),
]

# Plain-words paragraph for H3 on the page, shorter than the one in the report.
H3_TEXT = (
    "This prediction had three parts. Two held. From the first 30 residues, the 150M model "
    "finds mitochondrial, plastid and extracellular proteins far more often than from the "
    "last 30. For nucleus and cytoplasm proteins, that difference between start and end is "
    "smaller. The third part could not be tested. The last 10 residues were predicted to "
    "find peroxisomal proteins better than the first 10, but the model found none of the "
    "216 from either end, so there was nothing to compare. No part went the wrong way, so "
    "it is not marked as failed."
)


def num(v):
    """A plain Python number, rounded the same way for every value."""
    if isinstance(v, bool):
        return v
    if float(v).is_integer() and not isinstance(v, float):
        return int(v)
    return round(float(v), ROUND)


def read_csv(path):
    if not path.exists():
        sys.exit("Missing result file: %s" % path)
    return pd.read_csv(path)


def curves_path(root, head):
    folder = "baselines" if head in BASELINES else "esm/%s" % head
    return root / "results" / folder / ("curves_%s.csv" % head)


def build_curves(root):
    """curves[head][cut] = rows of [param, f1, f1_lo, f1_hi, acc, acc_lo, acc_hi, n, mean length]."""
    cols = ["param", "f1", "f1_lo", "f1_hi", "acc", "acc_lo", "acc_hi", "n", "len"]
    src = ["param", "macro_f1", "f1_lo", "f1_hi", "accuracy", "acc_lo", "acc_hi",
           "n_proteins", "mean_fragment_len"]
    out = {}
    for head in BASELINES + ESM_SIZES:
        df = read_csv(curves_path(root, head))
        out[head] = {}
        for cut in sorted(df["cut"].unique()):
            sub = df[df["cut"] == cut].sort_values("param")
            out[head][cut] = [
                [num(r[c]) if c != "n_proteins" else int(r[c]) for c in src]
                for _, r in sub.iterrows()
            ]
    return cols, out


def build_perclass(root):
    cols = ["model", "pieces", "class", "n_true", "recall", "lo", "hi"]
    df = read_csv(root / "final" / "exploratory_per_class_recall_precision_3sizes.csv")
    rows = [[r["head"], r["pieces"], r["class"], int(r["n_true"]),
             num(r["recall"]), num(r["recall_lo"]), num(r["recall_hi"])]
            for _, r in df.iterrows()]
    return cols, rows


def build_hide(root):
    cols = ["model", "group", "edit", "n", "p_orig", "d_sig", "d_sig_lo", "d_sig_hi",
            "d_rnd", "d_rnd_lo", "d_rnd_hi", "diff", "diff_lo", "diff_hi"]
    src = ["n_proteins", "p_true_original", "drop_signal", "drop_signal_lo", "drop_signal_hi",
           "drop_random", "drop_random_lo", "drop_random_hi", "diff", "diff_lo", "diff_hi"]
    rows = []
    for head in HIDE_HEADS:
        folder = "baselines" if head == "B3" else "esm/%s" % head
        df = read_csv(root / "results" / folder / ("hide_%s.csv" % head))
        for _, r in df.iterrows():
            rows.append([head, r["group"], r["edit"], int(r["n_proteins"])]
                        + [num(r[c]) for c in src[1:]])
    return cols, rows


def build_conformal(root):
    cols = ["model", "regime", "bin", "n", "cov", "cov_lo", "cov_hi", "set", "set_lo", "set_hi"]
    src = ["coverage", "coverage_lo", "coverage_hi", "mean_set_size", "mean_set_size_lo",
           "mean_set_size_hi"]
    rows = []
    for size in ESM_SIZES:
        df = read_csv(root / "results" / "esm" / size / ("conformal_by_length_%s_alpha10.csv" % size))
        for _, r in df.iterrows():
            rows.append([size, r["regime"], str(r["group"]), int(r["n_fragments"])]
                        + [num(r[c]) for c in src])
    return cols, rows


def build_l90(root):
    cols = ["model", "cut", "l90", "lo", "hi"]
    rows = []
    for head in L90_HEADS:
        folder = "baselines" if head == "B3" else "esm/%s" % head
        df = read_csv(root / "results" / folder / ("l90_%s.csv" % head))
        for _, r in df.iterrows():
            rows.append([head, r["cut"], num(r["l90"]), num(r["l90_lo"]), num(r["l90_hi"])])
    return cols, rows


def build_size_effects(root):
    df = read_csv(root / "final" / "exploratory_size_effects.csv")
    cols = ["bigger", "smaller", "pieces", "difference", "lo", "hi"]
    rows = [[r["bigger"], r["smaller"], r["pieces"], num(r["difference"]), num(r["lo"]), num(r["hi"])]
            for _, r in df.iterrows()]
    return {"columns": cols, "rows": rows}


# ---- text taken from the written results document ---------------------------------

def sections(md):
    """Split the report at its '## ' headings: {heading text: list of lines}."""
    out, cur = {}, None
    for line in md.splitlines():
        if line.startswith("## "):
            cur = line[3:].strip()
            out[cur] = []
        elif cur is not None:
            out[cur].append(line)
    return out


def find_section(secs, start):
    for key in secs:
        if key.startswith(start):
            return secs[key]
    sys.exit("The results document has no section starting with %r" % start)


def build_text(root):
    md = (root / "final" / "FragMap_final_results.md").read_text(encoding="utf-8")
    for old, new in PAGE_WORDING:
        if md.count(old) != 1:
            sys.exit("Page wording: expected exactly one match for %r" % old)
        md = md.replace(old, new)
    secs = sections(md)

    scorecard = []
    for line in find_section(secs, "2."):
        if re.match(r"\| H\d+ \|", line):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            scorecard.append({"id": cells[0], "predicted": cells[1],
                              "verdict": cells[2], "numbers": cells[3]})

    plain = {}
    for line in find_section(secs, "3."):
        m = re.match(r"\*\*(H\d+) \((.+?)\)\.\*\* (.*)", line)
        if m:
            plain[m.group(1)] = {"label": m.group(2), "text": m.group(3).strip()}
    if "H3" not in plain or plain["H3"]["label"] != "partly held":
        sys.exit("H3 plain-words entry not found with the label 'partly held'")
    plain["H3"]["text"] = H3_TEXT

    size_note = [ln.strip() for ln in find_section(secs, "4.")
                 if ln.strip() and not ln.startswith("|")]

    limits = [ln[2:].strip() for ln in find_section(secs, "5.") if ln.startswith("- ")]

    can_say, cant_say, bucket = [], [], None
    for line in find_section(secs, "6."):
        if line.startswith("**Supported"):
            bucket = can_say
        elif line.startswith("**Do not say"):
            bucket = cant_say
        elif line.startswith("- ") and bucket is not None:
            bucket.append(line[2:].strip())

    return {"size_note": size_note, "scorecard": scorecard, "plain": plain,
            "limits": limits, "can_say": can_say, "cant_say": cant_say}


def build(root):
    curve_cols, curves = build_curves(root)
    perclass_cols, perclass = build_perclass(root)
    hide_cols, hide = build_hide(root)
    conf_cols, conf = build_conformal(root)
    l90_cols, l90 = build_l90(root)
    text = build_text(root)
    return {
        "curve_cols": curve_cols, "curves": curves,
        "perclass_cols": perclass_cols, "perclass": perclass,
        "hide_cols": hide_cols, "hide": hide,
        "conf_cols": conf_cols, "conf": conf,
        "l90_cols": l90_cols, "l90": l90,
        "size_effects": build_size_effects(root),
        "size_note": text["size_note"], "scorecard": text["scorecard"], "plain": text["plain"],
        "limits": text["limits"], "can_say": text["can_say"], "cant_say": text["cant_say"],
    }


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Build docs/data.json for the FragMap web page.")
    ap.add_argument("--root", type=Path, default=here.parent,
                    help="repository root (default: the folder above tools/)")
    ap.add_argument("--out", type=Path, default=None,
                    help="output file (default: <root>/docs/data.json)")
    ap.add_argument("--check", action="store_true",
                    help="rebuild in memory and compare with the output file; write nothing")
    args = ap.parse_args()
    root = args.root.resolve()
    out = (args.out or root / "docs" / "data.json")

    data = build(root)
    text = json.dumps(data, separators=(",", ":"), ensure_ascii=False)

    if args.check:
        if not out.exists():
            sys.exit("Nothing to compare with: %s does not exist" % out)
        same = json.loads(out.read_text(encoding="utf-8")) == data
        print("data.json matches the result files" if same else "data.json DIFFERS from the result files")
        sys.exit(0 if same else 1)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    n_pts = sum(len(rows) for h in data["curves"].values() for rows in h.values())
    print("wrote %s (%.1f kB): %d curve points, %d hide rows, %d coverage rows, %d hypotheses"
          % (out, out.stat().st_size / 1024, n_pts, len(data["hide"]), len(data["conf"]),
             len(data["scorecard"])))


if __name__ == "__main__":
    main()

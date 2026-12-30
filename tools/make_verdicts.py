# Evaluate the pre-registered hypotheses H1-H11 (HYPOTHESES.md) from the saved result files and write the verdict table.
#
# Usage:
#   python tools/make_verdicts.py --base results/baselines --esm results/esm --out verdicts_final.csv
#
# Nothing here trains a model: the verdicts are computed from the .npz / .csv files written by the runs
# (fragmap/final_analysis.py holds the rule for each hypothesis). The verdict label "NOT SUPPORTED (interval includes 0)"
# is what the write-up calls "not decided".
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from fragmap import final_analysis  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="folder with the baseline results (curves_B1.npz, ...)")
    ap.add_argument("--esm", required=True, help="folder with <tag>/curves_<tag>.npz for ESM-2 (8M, 35M, 150M)")
    ap.add_argument("--out", required=True, help="CSV file to write")
    a = ap.parse_args(argv)
    st = final_analysis.Store(a.base, a.esm)
    if not st.sizes():
        sys.exit("no ESM-2 results found in %s" % a.esm)
    df = final_analysis.all_verdicts(st)
    df.to_csv(a.out, index=False)
    for _, r in df.iterrows():
        print("%-4s %s" % (r["id"], r["verdict"]))
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

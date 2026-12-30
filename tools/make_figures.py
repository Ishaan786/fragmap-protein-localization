# Draw the eight figures of the fragment information map from saved result files (plain matplotlib).
#
# Usage:
#   python make_figures.py --base <folder with the baseline results> --esm <folder with <tag>/ ESM-2 results>
#                          --out <folder for the PNG files> [--models B1,B2,B3,8M,35M,150M] [--focus 35M]
#
# Figures 1-4 compare every head in --models that has results. Figures 5-8 show one head (--focus; default 35M when
# its results exist, else B3). Nothing here computes a statistic: the figures read the saved curves and tables.
# Run it again after the ESM-2 results are unpacked and the ESM-2 curves are added to the same figures.
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

from fragmap import figures, final_analysis  # noqa: E402

# Text sizes used for the delivered figures: 11 for titles and axis labels, 10 for legends, 9 for tick labels.
STYLE = {
    "font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "legend.fontsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "normal", "axes.titlelocation": "left", "legend.frameon": False,
    "xtick.direction": "out", "ytick.direction": "out", "savefig.bbox": "tight", "pdf.fonttype": 42,
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="folder with curves_B1.npz, l90_B1.csv, ... (baselines)")
    ap.add_argument("--esm", default="none_yet", help="folder with <tag>/curves_<tag>.npz for ESM-2 (8M, 35M, 150M)")
    ap.add_argument("--out", required=True, help="folder for the figures (made if missing)")
    ap.add_argument("--models", default="B1,B2,B3,8M,35M,150M")
    ap.add_argument("--focus", default="", help="head shown in figures 5-8")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args(argv)

    plt.rcParams.update(STYLE)
    plt.rcParams["savefig.dpi"] = a.dpi
    os.makedirs(a.out, exist_ok=True)
    st = final_analysis.Store(a.base, a.esm)
    models = [m for m in a.models.split(",") if st.has(m)]
    if not models:
        sys.exit("no results found for any of: %s (looked in %s and %s)" % (a.models, a.base, a.esm))
    focus = a.focus or ("35M" if st.has("35M") else "B3")
    fix_model = next((m for m in ("35M", focus, "B3") if st.has_file(m, "fix_gain_%s_aug_all.csv")), focus)
    print("heads in figures 1-4:", ", ".join(models), "| focus for 5, 6, 8:", focus, "| focus for 7:", fix_model)

    plan = [
        ("fig1_information_map.png", lambda: figures.fig_information_map(st, models)),
        ("fig2_L90.png", lambda: figures.fig_l90(st, [m for m in models if st.has_file(m, "l90_%s.csv")])),
        ("fig3_absolute_length.png", lambda: figures.fig_absolute(st, [m for m in models if st.has_file(m, "curves_long_%s.npz")])),
        ("fig4_hide_the_clue.png", lambda: figures.fig_hide(st, [m for m in models if st.has_file(m, "hide_%s.csv")])),
        ("fig5_biology_check.png", lambda: figures.fig_biology(st, focus)),
        ("fig6_not_sure.png", lambda: figures.fig_notsure(st, focus)),
        ("fig7_simple_fix.png", lambda: figures.fig_fix(st, fix_model)),
        ("fig8_settle.png", lambda: figures.fig_settle(st, focus)),
    ]
    done, skipped = [], []
    for name, draw in plan:
        try:
            fig = draw()
        except Exception as e:  # a missing result file must not stop the other figures
            skipped.append(name)
            print("SKIPPED %s: %s: %s" % (name, type(e).__name__, e))
            plt.close("all")
            continue
        fig.savefig(os.path.join(a.out, name))
        plt.close(fig)
        done.append(name)
        print("saved", os.path.join(a.out, name))
    print("%d figures saved, %d skipped" % (len(done), len(skipped)))
    return 0 if not skipped else 1


if __name__ == "__main__":
    sys.exit(main())

# Figures for the fragment information map. Plain matplotlib, no other dependency.
# Every function reads saved result files (curves_*.npz, *.csv written by pipeline.save_eval / run_addons)
# through final_analysis.Store and returns a matplotlib figure. Nothing here computes a statistic that is not
# already in a saved file; the only arithmetic is picking rows and reading intervals.
# The caller sets the text sizes (rcParams) and saves the figure; see tools/make_figures.py.
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import analysis, cuts
from .data import CLASSES

# ---------------------------------------------------------------- colours, markers, names
CUT_COLOR = {"N": "#0072B2", "C": "#CC7A00", "M": "#009E73", "S": "#CC79A7"}
CUT_MARK = {"N": "o", "C": "s", "M": "D", "S": "^"}
CUT_NAME = {"N": "first part (N-terminal end)", "C": "last part (C-terminal end)",
            "M": "middle part", "S": "scattered residues, order kept"}
CUT_SHORT = {"N": "first part", "C": "last part", "M": "middle part", "S": "scattered"}

MODEL_STYLE = {
    "majority": dict(color="#303030", ls=(0, (4, 3)), marker=None, label="always the commonest class",
                     long="always the commonest class", lw=1.0),
    "B1": dict(color="#8c8c8c", ls="-", marker="o", label="B1 letter counts", long="B1: letter frequencies (20 numbers)"),
    "B2": dict(color="#666666", ls="-", marker="s", label="B2 + letter pairs", long="B2: + letter-pair frequencies (420)"),
    "B3": dict(color="#3b3b3b", ls="-", marker="^", label="B3 + both ends", long="B3: whole + first 30 + last 30 (60)"),
    "8M": dict(color="#a07fc0", ls="-", marker="D", label="ESM-2 8M", long="ESM-2 8M (320 numbers)"),
    "35M": dict(color="#7b3fa0", ls="-", marker="v", label="ESM-2 35M", long="ESM-2 35M (480 numbers)"),
    "150M": dict(color="#4a1486", ls="-", marker="P", label="ESM-2 150M", long="ESM-2 150M (640 numbers)"),
}
GROUP_NAME = {"SP": "signal peptide (SP)", "MT": "mitochondrial transit peptide (MT)",
              "PTS": "peroxisome targeting signal (PTS)", "CHTH": "chloroplast / thylakoid transit (CHTH)",
              "NLS": "nuclear localisation signal (NLS)"}
GROUP_SHORT = {"SP": "Signal peptide", "MT": "Mitochondrial transit peptide", "PTS": "Peroxisome targeting signal",
               "CHTH": "Chloroplast / thylakoid transit", "NLS": "Nuclear localisation signal"}
# HYPOTHESES.md (H6) names SP, MT and PTS as primary and only NLS as secondary; CHTH is an extra group that the
# analysis also reports, so the figure says so.
GROUP_ROLE = {"SP": "primary", "MT": "primary", "PTS": "primary", "CHTH": "not pre-registered", "NLS": "secondary"}
EDIT_TITLE = {"del": "Delete the signal", "shuf": "Shuffle its letters", "gs": "Overwrite with Gly-Ser"}
BIN_LABELS = ["<20", "20-39", "40-79", "80-149", "150-299", "\u2265300"]
BIN_KEYS = ["<20", "20-39", "40-79", "80-149", "150-299", ">=300"]
INK = "#303030"
GRID = "#d9d9d9"


def _style(m):
    return MODEL_STYLE.get(m, dict(color="#555555", ls="-", marker="o", label=m, long=m))


def _base_size():
    return float(plt.rcParams["font.size"])


def _panel_letter(ax, letter, dx=-0.16, dy=1.04):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight="bold", fontsize=_base_size() + 1,
            ha="left", va="bottom")


def _suptitle(fig, text):
    fig.suptitle(text, x=0.0, ha="left", fontweight="regular", fontsize=plt.rcParams["axes.titlesize"])


def _model_handles(models, majority=False, band=None):
    hs = []
    for m in models:
        s = _style(m)
        hs.append(Line2D([], [], color=s["color"], ls=s["ls"], marker=s["marker"], ms=5, lw=1.6, label=s["label"]))
    if majority:
        s = _style("majority")
        hs.append(Line2D([], [], color=s["color"], ls=s["ls"], lw=1.2, label=s["label"]))
    if band:
        hs.append(Patch(facecolor="#888888", alpha=0.25, lw=0, label=band))
    return hs


def _pt(c, cut, f, col):
    return c.pt[analysis.pkey(cut, f)][col]


def _fmt_n(n):
    return "{:,}".format(int(n))


# ---------------------------------------------------------------- 1. the information map
def fig_information_map(st, models, figsize=(8.0, 6.6)):
    """Macro-F1 against the fraction of the protein kept, one panel per kind of piece (N, C, M, S)."""
    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=True, sharey=True, layout="constrained")
    xs = list(cuts.FRACS) + [1.0]
    n = st.cur(models[0]).point("full", 1.0, "n_proteins")
    maj = st.cur("majority").point("full", 1.0) if st.has("majority") else None
    top = 0.0
    for ax, cut, letter in zip(axes.ravel(), cuts.FRAC_CUTS, "abcd"):
        for m in models:
            c, s = st.cur(m), _style(m)
            y = [c.point(cut, f) for f in cuts.FRACS] + [c.point("full", 1.0)]
            lo = [_pt(c, cut, f, "f1_lo") for f in cuts.FRACS] + [_pt(c, "full", 1.0, "f1_lo")]
            hi = [_pt(c, cut, f, "f1_hi") for f in cuts.FRACS] + [_pt(c, "full", 1.0, "f1_hi")]
            ax.fill_between(xs, lo, hi, color=s["color"], alpha=0.22, lw=0)
            ax.plot(xs, y, color=s["color"], ls=s["ls"], marker=s["marker"], ms=4.5, lw=1.5)
            top = max(top, max(hi))
        if maj is not None:
            ax.axhline(maj, color=INK, lw=1.0, ls=_style("majority")["ls"])
        ax.set_title("Keep the " + CUT_NAME[cut], loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        _panel_letter(ax, letter)
    axes[0, 0].set_ylim(0, np.ceil(top * 20) / 20 + 0.02)
    axes[0, 0].set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    for ax in axes[1]:
        ax.set_xlabel("Fraction of the protein kept (1.0 = whole protein)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Macro-F1, 10 compartments")
    _suptitle(fig, "How much of a protein is enough to name its compartment? (n = %s proteins)" % _fmt_n(n))
    fig.legend(handles=_model_handles(models, majority=maj is not None, band="95% interval over proteins"),
               loc="outside lower center", ncols=3, frameon=False)
    return fig


# ---------------------------------------------------------------- 2. L90
def fig_l90(st, models, figsize=None):
    """Smallest fraction of the protein that keeps 90% of the same model's whole-protein macro-F1."""
    rows = len(models)
    fig, ax = plt.subplots(figsize=figsize or (8.0, 1.5 + 0.95 * rows), layout="constrained")
    tabs = {m: st.csv(m, "l90_%s.csv").set_index("cut") for m in models}
    lo_all = min(t["l90_lo"].min() for t in tabs.values())
    offs = np.linspace(-0.27, 0.27, 4)
    any_cens = False
    for i, m in enumerate(models):
        for j, cut in enumerate(cuts.FRAC_CUTS):
            r = tabs[m].loc[cut]
            y = i + offs[j]
            cens = bool(r["censored_at_0.1"])
            any_cens |= cens
            ax.errorbar([r["l90"]], [y], xerr=[[r["l90"] - r["l90_lo"]], [r["l90_hi"] - r["l90"]]], fmt="none",
                        ecolor=CUT_COLOR[cut], elinewidth=1.4, capsize=2.5, zorder=2)
            ax.plot([r["l90"]], [y], marker=CUT_MARK[cut], ms=7, color=CUT_COLOR[cut],
                    mfc="white" if cens else CUT_COLOR[cut], mec=CUT_COLOR[cut], mew=1.4, ls="none", zorder=3)
    ax.set_yticks(range(rows))
    ax.set_yticklabels([_style(m)["long"] for m in models])
    ax.set_ylim(rows - 0.5, -0.5)
    x0 = max(0.0, np.floor((lo_all - 0.05) * 10) / 10)
    ax.set_xlim(x0, 1.02)
    ax.set_xticks(np.arange(np.ceil(x0 * 10) / 10, 1.001, 0.1))
    ax.xaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Smallest fraction of the protein that keeps 90% of the whole-protein score\n(lower = needs less of the protein)")
    n = st.cur(models[0]).point("full", 1.0, "n_proteins")
    _suptitle(fig, "How much of the protein does each model need? n = %s proteins, bars = 95%% interval" % _fmt_n(n))
    hs = [Line2D([], [], color=CUT_COLOR[c], marker=CUT_MARK[c], ms=7, lw=1.4, label=CUT_SHORT[c]) for c in cuts.FRAC_CUTS]
    if any_cens:
        hs.append(Line2D([], [], color="#555555", marker="o", mfc="white", ms=7, ls="none",
                         label="open: already reached at 0.1"))
    fig.legend(handles=hs, loc="outside lower center", ncols=len(hs), frameon=False)
    return fig


# ---------------------------------------------------------------- 3. absolute lengths
def fig_absolute(st, models, figsize=(8.0, 4.3)):
    """Macro-F1 from the first / last k residues, on proteins longer than 300 residues only."""
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True, layout="constrained")
    ks = [float(k) for k in cuts.ABS_K]
    n = st.cur(models[0], long=True).point("full", 1.0, "n_proteins")
    top = 0.0
    for ax, cut, letter, title in zip(axes, ("Nk", "Ck"), "ab", ("First k residues", "Last k residues")):
        for m in models:
            c, s = st.cur(m, long=True), _style(m)
            ok = [k for k in ks if c.has(cut, k)]
            y = [c.point(cut, k) for k in ok]
            lo = [_pt(c, cut, k, "f1_lo") for k in ok]
            hi = [_pt(c, cut, k, "f1_hi") for k in ok]
            ax.fill_between(ok, lo, hi, color=s["color"], alpha=0.22, lw=0)
            ax.plot(ok, y, color=s["color"], ls=s["ls"], marker=s["marker"], ms=4.5, lw=1.5)
            ax.axhline(c.point("full", 1.0), color=s["color"], lw=1.0, ls=(0, (1, 2)))
            top = max(top, max(hi), _pt(c, "full", 1.0, "f1_hi"))
        ax.set_xscale("log")
        ax.set_xticks([10, 20, 30, 50, 100, 200, 300])
        ax.set_xticklabels(["10", "20", "30", "50", "100", "200", "300"])
        ax.minorticks_off()
        ax.set_title(title, loc="left")
        ax.set_xlabel("Residues kept (k)")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        _panel_letter(ax, letter)
    axes[0].set_ylabel("Macro-F1, 10 compartments")
    axes[0].set_ylim(0, np.ceil(top * 20) / 20 + 0.02)
    _suptitle(fig, "A fixed number of residues, on long proteins (L > 300, n = %s proteins)" % _fmt_n(n))
    hs = _model_handles(models, band="95% interval over proteins")
    hs.append(Line2D([], [], color="#555555", ls=(0, (1, 2)), lw=1.2, label="dotted: whole protein"))
    fig.legend(handles=hs, loc="outside lower center", ncols=3, frameon=False)
    return fig


# ---------------------------------------------------------------- 4. hide the clue
def fig_hide(st, models, figsize=(8.6, 4.6)):
    """Drop in the true-class probability after editing the annotated signal, minus the same edit on a
    random block of the same length."""
    tabs = {m: st.csv(m, "hide_%s.csv") for m in models}
    models = [m for m in models if tabs[m] is not None]
    groups = [g for g in GROUP_NAME if any(g in set(t["group"]) for t in tabs.values())]
    edits = [e for e in ("del", "shuf", "gs") if any(e in set(t["edit"]) for t in tabs.values())]
    fig, axes = plt.subplots(1, len(edits), figsize=figsize, sharey=True, layout="constrained")
    axes = np.atleast_1d(axes)
    offs = np.linspace(-0.25, 0.25, len(models)) if len(models) > 1 else np.array([0.0])
    n_of = {}
    for ax, e, letter in zip(axes, edits, "abc"):
        for i, m in enumerate(models):
            s, t = _style(m), tabs[m]
            for k, g in enumerate(groups):
                r = t[(t["group"] == g) & (t["edit"] == e)]
                if r.empty:
                    continue
                r = r.iloc[0]
                n_of[g] = int(r["n_proteins"])
                y = k + offs[i]
                ax.errorbar([r["diff"]], [y], xerr=[[r["diff"] - r["diff_lo"]], [r["diff_hi"] - r["diff"]]], fmt="none",
                            ecolor=s["color"], elinewidth=1.3, capsize=2.2, zorder=2)
                ax.plot([r["diff"]], [y], marker=s["marker"], ms=5.5, color=s["color"], ls="none", zorder=3)
        ax.axvline(0, color=INK, lw=1.0)
        ax.set_title(EDIT_TITLE[e], loc="left")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        _panel_letter(ax, letter, dx=-0.10 if letter != "a" else -0.16)
    axes[0].set_yticks(range(len(groups)))
    axes[0].set_yticklabels(["%s\n%s, n = %s%s" % (GROUP_SHORT[g], g, _fmt_n(n_of.get(g, 0)),
                                                  "" if GROUP_ROLE[g] == "primary" else ", " + GROUP_ROLE[g]) for g in groups])
    axes[0].set_ylim(len(groups) - 0.5, -0.5)
    for ax in axes:
        ax.set_xlabel("Signal minus random")
    _suptitle(fig, "Hiding the address label: probability of the right compartment lost when the signal is edited,\n"
                   "minus the loss when a random block of the same length is edited (right of 0 = the signal mattered more)")
    fig.legend(handles=_model_handles(models), loc="outside lower center", ncols=3, frameon=False)
    return fig


# ---------------------------------------------------------------- 5. biology check
def fig_biology(st, model, ks=(10, 30), figsize=(8.4, 5.0)):
    """Per-compartment recall from the first k and the last k residues, with the whole-protein recall as a tick."""
    c = st.cur(model)
    fig, axes = plt.subplots(1, len(ks), figsize=figsize, sharey=True, layout="constrained")
    axes = np.atleast_1d(axes)
    ypos = np.arange(len(CLASSES))
    full = analysis.class_recall_table(c, "full", 1.0)
    for ax, k, letter in zip(axes, ks, "ab"):
        tn = analysis.class_recall_table(c, "Nk", k)
        tc = analysis.class_recall_table(c, "Ck", k)
        for cut, t, dy in (("N", tn, -0.17), ("C", tc, 0.17)):
            ax.errorbar(t["recall"], ypos + dy, xerr=[t["recall"] - t["lo"], t["hi"] - t["recall"]], fmt="none",
                        ecolor=CUT_COLOR[cut], elinewidth=1.3, capsize=2.2, zorder=2)
            ax.plot(t["recall"], ypos + dy, ls="none", marker=CUT_MARK[cut], ms=6, color=CUT_COLOR[cut], zorder=3)
        ax.plot(full["recall"], ypos, ls="none", marker="|", ms=14, mew=1.8, color=INK, zorder=1)
        ax.set_title("First vs last %d residues" % k, loc="left")
        ax.set_xlim(-0.03, 1.0)          # room for markers at recall 0, which would otherwise be cut by the axis
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("Recall")
        _panel_letter(ax, letter, dx=-0.08 if letter != "a" else -0.30)
    n_true = full["n_true"].astype(int).tolist()
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(["%s (n = %s)" % (cl, _fmt_n(n)) for cl, n in zip(CLASSES, n_true)])
    axes[0].set_ylim(len(CLASSES) - 0.5, -0.5)
    _suptitle(fig, "Which compartments does each end of the protein give away? (%s)\n"
                   "Recall = share of a compartment's proteins that the model finds" % _style(model)["label"])
    hs = [Line2D([], [], color=CUT_COLOR["N"], marker="o", ms=6, lw=1.3, label="first k residues"),
          Line2D([], [], color=CUT_COLOR["C"], marker="s", ms=6, lw=1.3, label="last k residues"),
          Line2D([], [], color=INK, marker="|", ms=12, mew=1.8, ls="none", label="whole protein")]
    fig.legend(handles=hs, loc="outside lower center", ncols=3, frameon=False)
    return fig


# ---------------------------------------------------------------- 6. "I am not sure"
REGIME_STYLE = [
    ("global_cal_full_test_fragments", "#8c8c8c", "o", "one threshold, set on whole proteins"),
    ("global_cal_all_test_all", "#CC7A00", "s", "one threshold for all lengths"),
    ("mondrian_cal_all_test_all", "#0072B2", "D", "one threshold per length bin"),
    ("mondrian_cal_NC_test_MS", "#009E73", "^", "per bin, set on ends, tested on the rest"),
]


def fig_notsure(st, model, alpha_tag="alpha10", target=0.9, figsize=(8.6, 4.4)):
    """Coverage and size of the 'I am not sure' answer by the length of the piece the model sees."""
    t = st.csv(model, "conformal_by_length_%s_" + alpha_tag + ".csv")
    fig, axes = plt.subplots(1, 2, figsize=figsize, layout="constrained")
    x = np.arange(len(BIN_KEYS))
    handles = []
    for key, col, mk, label in REGIME_STYLE:
        r = t[t["regime"] == key].set_index("group")
        if not all(b in r.index for b in BIN_KEYS):
            continue
        for ax, c, lo, hi in ((axes[0], "coverage", "coverage_lo", "coverage_hi"),
                              (axes[1], "mean_set_size", "mean_set_size_lo", "mean_set_size_hi")):
            ax.fill_between(x, [r.loc[b, lo] for b in BIN_KEYS], [r.loc[b, hi] for b in BIN_KEYS], color=col, alpha=0.2, lw=0)
            ax.plot(x, [r.loc[b, c] for b in BIN_KEYS], color=col, marker=mk, ms=5, lw=1.5)
        handles.append(Line2D([], [], color=col, marker=mk, ms=5, lw=1.5, label=label))
    axes[0].axhline(target, color=INK, lw=1.0, ls=(0, (4, 3)))
    axes[0].text(0.02, target + 0.012, "promised 90%", transform=axes[0].get_yaxis_transform(), ha="left", va="bottom", color=INK)
    axes[0].set_ylim(0.3, 1.0)
    axes[0].set_ylabel("Share of cases covered")
    axes[1].set_ylabel("Compartments in the answer (of 10)")
    axes[1].set_ylim(0, 10.5)
    for ax, title, letter in zip(axes, ("Does the answer keep its promise?", "How many compartments does it name?"), "ab"):
        ax.set_xticks(x)
        ax.set_xticklabels(BIN_LABELS)
        ax.set_xlabel("Length of the piece the model sees (residues)")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        _panel_letter(ax, letter)
    _suptitle(fig, "\u201cI am not sure\u201d needs the fragment length (%s, 90%% target)\n"
                   "Covered = the true compartment is inside the answer" % _style(model)["label"])
    handles.append(Patch(facecolor="#888888", alpha=0.25, lw=0, label="95% interval over proteins"))
    fig.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)
    return fig


# ---------------------------------------------------------------- 7. the simple fix
def fig_fix(st, model, configs=("aug_all", "aug_NC"), figsize=(8.6, 4.4)):
    """Gain in macro-F1 from training the head on pieces as well as whole proteins."""
    tabs = {c: st.csv(model, "fix_gain_%s_" + c + ".csv") for c in configs}
    configs = [c for c in configs if tabs[c] is not None]
    fig, axes = plt.subplots(1, len(configs), figsize=figsize, sharey=True, layout="constrained")
    axes = np.atleast_1d(axes)
    title = {"aug_all": "Pieces of all four kinds",
             "aug_NC": "First and last pieces only"}
    lo_all, hi_all = 0.0, 0.0
    for ax, cfg, letter in zip(axes, configs, "ab"):
        t = tabs[cfg]
        for cut in cuts.FRAC_CUTS:
            r = t[t["cut"] == cut].sort_values("param")
            lo_all, hi_all = min(lo_all, r["lo"].min()), max(hi_all, r["hi"].max())
            ax.fill_between(r["param"], r["lo"], r["hi"], color=CUT_COLOR[cut], alpha=0.2, lw=0)
            ax.plot(r["param"], r["gain"], color=CUT_COLOR[cut], marker=CUT_MARK[cut], ms=4.5, lw=1.5)
        r = t[t["cut"] == "full"].iloc[0]
        ax.errorbar([1.0], [r["gain"]], yerr=[[r["gain"] - r["lo"]], [r["hi"] - r["gain"]]], fmt="none", ecolor=INK,
                    elinewidth=1.3, capsize=2.5)
        ax.plot([1.0], [r["gain"]], marker="*", ms=9, color=INK, ls="none")
        lo_all, hi_all = min(lo_all, r["lo"]), max(hi_all, r["hi"])
        ax.axhline(0, color=INK, lw=1.0)
        ax.set_title(title.get(cfg, cfg), loc="left")
        ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel("Fraction of the protein kept (1.0 = whole protein)")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        _panel_letter(ax, letter)
    pad = 0.15 * (hi_all - lo_all)
    axes[0].set_ylim(lo_all - pad, hi_all + pad)
    axes[0].set_ylabel("Change in macro-F1")
    _suptitle(fig, "A simple fix: show the head pieces while it learns (%s)\n"
                   "Change in macro-F1 against a head trained on whole proteins only; panel = kinds of pieces used in training" % _style(model)["label"])
    hs = [Line2D([], [], color=CUT_COLOR[c], marker=CUT_MARK[c], ms=5, lw=1.5, label=CUT_SHORT[c]) for c in cuts.FRAC_CUTS]
    hs.append(Line2D([], [], color=INK, marker="*", ms=9, ls="none", label="whole protein"))
    hs.append(Patch(facecolor="#888888", alpha=0.25, lw=0, label="95% interval over proteins"))
    fig.legend(handles=hs, loc="outside lower center", ncols=3, frameon=False)
    return fig


# ---------------------------------------------------------------- 8. when does the model make up its mind (exploratory)
def fig_settle(st, model, figsize=(8.6, 4.6)):
    """Share of proteins that are right at fraction f and stay right at every larger fraction (settled), and the
    fraction at which half of the proteins that end up right have settled, by compartment."""
    cur = st.csv(model, "settle_%s.csv")
    f50 = st.csv(model, "settle_f50_%s.csv")
    fig, axes = plt.subplots(1, 2, figsize=figsize, layout="constrained", gridspec_kw={"width_ratios": [1.0, 1.15]})
    a0, a1 = axes
    allc = cur[cur["class"] == "all"]
    n = int(allc["n_proteins"].iloc[0])
    for cut in cuts.FRAC_CUTS:
        r = allc[allc["cut"] == cut].sort_values("fraction")
        a0.fill_between(r["fraction"], r["settled_lo"], r["settled_hi"], color=CUT_COLOR[cut], alpha=0.2, lw=0)
        a0.plot(r["fraction"], r["settled"], color=CUT_COLOR[cut], marker=CUT_MARK[cut], ms=4.5, lw=1.5)
    full_acc = float(allc["accuracy"].iloc[allc["fraction"].argmax()])
    a0.axhline(full_acc, color=INK, lw=1.0, ls=(0, (4, 3)))
    a0.text(0.02, full_acc + 0.006, "right with the whole protein", transform=a0.get_yaxis_transform(), ha="left", va="bottom", color=INK)
    a0.set_ylim(0, full_acc + 0.08)
    a0.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    a0.set_xlabel("Fraction of the protein kept (1.0 = whole protein)")
    a0.set_ylabel("Share of all proteins settled")
    a0.set_title("Right here and at every larger fraction", loc="left")
    a0.grid(axis="y", color=GRID, lw=0.6)
    a0.set_axisbelow(True)
    _panel_letter(a0, "a")
    # f50 by compartment: first part vs last part
    cl = [c for c in CLASSES if c in set(f50["class"])]
    ypos = np.arange(len(cl))
    for cut, dy in (("N", -0.17), ("C", 0.17)):
        r = f50[(f50["cut"] == cut) & (f50["class"].isin(cl))].set_index("class").loc[cl]
        a1.errorbar(r["f50"], ypos + dy, xerr=[(r["f50"] - r["f50_lo"]).clip(lower=0), (r["f50_hi"] - r["f50"]).clip(lower=0)],
                    fmt="none", ecolor=CUT_COLOR[cut], elinewidth=1.3, capsize=2.2, zorder=2)
        a1.plot(r["f50"], ypos + dy, ls="none", marker=CUT_MARK[cut], ms=6, color=CUT_COLOR[cut], zorder=3)
    a1.set_yticks(ypos)
    a1.set_yticklabels(cl)
    a1.set_ylim(len(cl) - 0.5, -0.5)
    a1.set_xlim(0, 1.02)
    a1.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    a1.set_xlabel("Fraction at which half have settled")
    a1.set_title("By compartment (lower = decided earlier)", loc="left")
    a1.grid(axis="x", color=GRID, lw=0.6)
    a1.set_axisbelow(True)
    _panel_letter(a1, "b", dx=-0.40)
    _suptitle(fig, "When does the model make up its mind? %s, n = %s proteins (exploratory)\n"
                   "Settled = right at this fraction and at every larger one; 1.0 on the right panel = only with the whole protein" % (_style(model)["label"], _fmt_n(n)))
    hs = [Line2D([], [], color=CUT_COLOR[c], marker=CUT_MARK[c], ms=5, lw=1.5, label=CUT_SHORT[c]) for c in cuts.FRAC_CUTS]
    hs.append(Patch(facecolor="#888888", alpha=0.25, lw=0, label="95% interval over proteins"))
    fig.legend(handles=hs, loc="outside lower center", ncols=3, frameon=False)
    return fig

# Verdicts on the pre-registered hypotheses H1-H11 (see HYPOTHESES.md), computed from saved result files.
# Nothing here trains a model. Every number comes from the .npz / .csv files written by the runs.
import os

import numpy as np
import pandas as pd

from . import analysis, cuts, metrics
from .data import CLASSES

SIZES = ("8M", "35M", "150M")
BASES = ("B1", "B2", "B3")
TOP = "150M"
FR = (0.2, 0.3)

SUPPORTED, FALSIFIED, WEAK, MISSING = "SUPPORTED", "FALSIFIED", "NOT SUPPORTED (interval includes 0)", "NOT TESTABLE (results missing)"


class Store:
    def __init__(self, base_dir, esm_dir, tags=None):
        self.base_dir, self.esm_dir = base_dir, esm_dir
        self.tags = tags or {s: s for s in SIZES}
        self._c = {}

    def _path(self, name, kind):
        """Baselines live flat in base_dir. ESM-2 results are in esm_dir/<tag>/ (the layout of the zip files that the
        Colab notebook writes); a flat esm_dir is accepted too."""
        tag = self.tags.get(name, name)
        if name not in self.tags:
            return os.path.join(self.base_dir, kind % tag)
        nested = os.path.join(self.esm_dir, tag, kind % tag)
        return nested if os.path.isdir(os.path.join(self.esm_dir, tag)) else os.path.join(self.esm_dir, kind % tag)

    def has(self, name):
        return os.path.exists(self._path(name, "curves_%s.npz"))

    def has_file(self, name, kind):
        """True if the result file `kind % tag` (for example "curves_long_%s.npz") exists for this head."""
        return os.path.exists(self._path(name, kind))

    def cur(self, name, long=False):
        key = (name, long)
        if key not in self._c:
            p = self._path(name, "curves_long_%s.npz" if long else "curves_%s.npz")
            self._c[key] = analysis.Curves.unpack(dict(np.load(p)), name)
        return self._c[key]

    def csv(self, name, kind):
        p = self._path(name, kind)
        return pd.read_csv(p) if os.path.exists(p) else None

    def sizes(self):
        return [s for s in SIZES if self.has(s)]


def _f(d, lo, hi, nd=3):
    return "%+.*f [%+.*f, %+.*f]" % (nd, d, nd, lo, nd, hi)


def _row(i, title, verdict, evidence):
    return {"id": i, "hypothesis": title, "verdict": verdict, "evidence": evidence}


def _need(st, names):
    miss = [n for n in names if not st.has(n)]
    return miss


def h1(st):
    sizes = st.sizes()
    if not sizes:
        return _row("H1", "N-terminus beats C-terminus and middle at f=0.2, 0.3", MISSING, "no ESM-2 results")
    ok_all, pos_all, ev = True, True, []
    for s in sizes:
        c = st.cur(s)
        for f in FR:
            for other in ("C", "M"):
                d, lo, hi = analysis.paired_diff(c, ("N", f), c, (other, f))
                ev.append("%s N-%s f=%.1f %s" % (s, other, f, _f(d, lo, hi)))
                ok_all &= lo > 0
                pos_all &= d > 0
    v = SUPPORTED if ok_all else (WEAK if pos_all else FALSIFIED)
    if len(sizes) < 3:
        ev.append("only sizes %s available" % ",".join(sizes))
    return _row("H1", "N-terminus beats C-terminus and middle at f=0.2, 0.3", v, "; ".join(ev))


def _rel_loss(cur, cut, f):
    full = cur.f1("full", 1.0)
    return 1 - cur.f1(cut, f) / full, 1 - cur.point(cut, f) / cur.point("full", 1.0)


def h2(st):
    b1 = st.cur("B1")
    a_ok = b1.point("S", 0.3) >= b1.point("M", 0.3) and b1.point("S", 0.3) >= b1.point("C", 0.3)
    ev = ["B1 at f=0.3: S %.3f, M %.3f, C %.3f" % (b1.point("S", 0.3), b1.point("M", 0.3), b1.point("C", 0.3))]
    sizes = st.sizes()
    if not sizes:
        return _row("H2", "Scatter hurts ESM-2 more than letter counting", MISSING, "; ".join(ev) + "; no ESM-2 results")
    b_ok = True
    rb_draw, rb = _rel_loss(b1, "S", 0.5)
    for s in sizes:
        c = st.cur(s)
        re_draw, re = _rel_loss(c, "S", 0.5)
        lo, hi = metrics.percentile_ci(re_draw - rb_draw)
        ev.append("%s relative loss at S f=0.5: %.3f vs B1 %.3f, difference %s" % (s, re, rb, _f(re - rb, lo, hi)))
        b_ok &= re > rb
    v = SUPPORTED if (a_ok and b_ok) else FALSIFIED
    return _row("H2", "Scatter hurts ESM-2 more than letter counting", v, "; ".join(ev))


def h3(st):
    if not st.has(TOP):
        return _row("H3", "Class-specific direction matches signal biology (150M)", MISSING, "no 150M results")
    c = st.cur(TOP)
    ev, a_bad, b_bad, a_ok, b_ok = [], False, False, True, True
    d, lo, hi = analysis.recall_diff(c, ("Ck", 10), ("Nk", 10), "Peroxisome")
    ev.append("(a) Peroxisome recall last10 - first10 %s" % _f(d, lo, hi))
    a_ok &= lo > 0
    a_bad |= hi < 0
    for cls in ("Mitochondrion", "Plastid", "Extracellular"):
        d, lo, hi = analysis.recall_diff(c, ("Nk", 30), ("Ck", 30), cls)
        ev.append("(b) %s recall first30 - last30 %s" % (cls, _f(d, lo, hi)))
        b_ok &= lo > 0
        b_bad |= hi < 0
    gap = {}
    for cls in ("Nucleus", "Cytoplasm", "Mitochondrion", "Plastid", "Extracellular"):
        i = CLASSES.index(cls)
        ra, rb = c.boot_recall[analysis.pkey("Nk", 30)][:, i], c.boot_recall[analysis.pkey("Ck", 30)][:, i]
        gap[cls] = ra - rb
    c_ok = True
    for small in ("Nucleus", "Cytoplasm"):
        for big in ("Mitochondrion", "Plastid", "Extracellular"):
            dd = gap[small] - gap[big]
            lo, hi = metrics.percentile_ci(dd)
            ev.append("(c) gap %s - gap %s %s" % (small, big, _f(float(np.mean(dd)), lo, hi)))
            c_ok &= float(np.mean(dd)) < 0
    falsified = a_bad or b_bad or not c_ok
    v = SUPPORTED if (a_ok and b_ok and c_ok) else (FALSIFIED if falsified else WEAK)
    return _row("H3", "Class-specific direction matches signal biology (150M)", v, "; ".join(ev))


def h4(st):
    sizes = st.sizes()
    if len(sizes) < 3:
        return _row("H4", "Larger models do not need more of the protein", MISSING, "need all three ESM-2 sizes; have %s" % sizes)
    f1 = [st.cur(s).point("full", 1.0) for s in SIZES]
    l90 = {s: analysis.l90_table(st.cur(s)).set_index("cut").loc["N"] for s in SIZES}
    order_ok = f1[0] < f1[1] < f1[2]
    l_ok = l90["150M"]["l90"] <= l90["8M"]["l90"]
    ev = ["full-length macro-F1 8M/35M/150M: %s" % "/".join("%.3f" % x for x in f1),
          "N-terminal L90 8M/35M/150M: %s" % "/".join("%.3f%s [%.3f, %.3f]" % (l90[s]["l90"], "(<=)" if l90[s]["censored_at_0.1"] else "", l90[s]["l90_lo"], l90[s]["l90_hi"]) for s in SIZES)]
    return _row("H4", "Larger models do not need more of the protein", SUPPORTED if (order_ok and l_ok) else FALSIFIED, "; ".join(ev))


def h5(st):
    miss = _need(st, [TOP] + list(BASES))
    if miss:
        return _row("H5", "ESM-2 150M beats the best counting baseline by >= 0.05 everywhere", MISSING, "missing %s" % miss)
    e = st.cur(TOP)
    cells = [("full", 1.0)] + [(c, f) for c in cuts.FRAC_CUTS for f in cuts.FRACS if f >= 0.2]
    gaps = []
    for key in cells:
        best = max(BASES, key=lambda b: st.cur(b).point(*key))
        d, lo, hi = analysis.paired_diff(e, key, st.cur(best), key)
        gaps.append((key, best, d, lo, hi))
    worst = min(gaps, key=lambda g: g[2])
    n_ok = sum(g[2] >= 0.05 for g in gaps)
    ev = "%d of %d cells at or above +0.05; smallest gain %s at %s=%s (best baseline there %s); largest %s" % (
        n_ok, len(gaps), _f(worst[2], worst[3], worst[4]), worst[0][0], worst[0][1], worst[1],
        _f(*max(gaps, key=lambda g: g[2])[2:5]))
    return _row("H5", "ESM-2 150M beats the best counting baseline by >= 0.05 everywhere", SUPPORTED if n_ok == len(gaps) else FALSIFIED, ev)


def h6(st, hide_names=None):
    sizes = st.sizes()
    rows, ok, ev = 0, True, []
    for s in sizes:
        t = st.csv(s, "hide_%s.csv")
        if t is None:
            continue
        for g in ("SP", "MT", "PTS"):
            r = t[(t.group == g) & (t.edit == "del")]
            if r.empty:
                continue
            r = r.iloc[0]
            rows += 1
            note = "" if r["diff_lo"] > 0 else (" (positive but the interval includes 0)" if r["diff"] > 0 else " (not positive)")
            ev.append("%s %s del: signal minus random %s%s" % (s, g, _f(r["diff"], r["diff_lo"], r["diff_hi"]), note))
            ok &= r["diff_lo"] > 0
        r = t[(t.group == "NLS") & (t.edit == "del")]
        if not r.empty:
            ev.append("(secondary) %s NLS del: %s" % (s, _f(r.iloc[0]["diff"], r.iloc[0]["diff_lo"], r.iloc[0]["diff_hi"])))
    if rows == 0:
        return _row("H6", "Deleting the annotated signal hurts more than a random block", MISSING, "no hide-the-clue results for ESM-2")
    # pre-registered rule: falsified if any primary group at any size has an interval that includes 0 or is negative
    return _row("H6", "Deleting the annotated signal hurts more than a random block", SUPPORTED if ok else FALSIFIED, "; ".join(ev))


def h7(st, size="35M"):
    if not st.has(size) or not os.path.exists(st._path(size, "curves_%s_aug_all.npz")):
        return _row("H7", "Simple fix (35M)", MISSING, "no simple-fix results for %s" % size)
    base = st.cur(size)
    a_all = analysis.Curves.unpack(dict(np.load(st._path(size, "curves_%s_aug_all.npz"))), "aug_all")
    a_nc = analysis.Curves.unpack(dict(np.load(st._path(size, "curves_%s_aug_NC.npz"))), "aug_NC")
    from . import addons
    f03 = (0.1, 0.2, 0.3)
    ev, seen_ok = [], True
    seen_gain = {}
    for cut in cuts.FRAC_CUTS:
        g, lo, hi = addons.mean_gain(a_all, base, cut, f03)
        seen_gain[cut] = g
        ev.append("aug_all %s (f<=0.3) %s" % (cut, _f(g, lo, hi)))
        seen_ok &= g >= 0.03
    d, lo, hi = analysis.paired_diff(a_all, ("full", 1.0), base, ("full", 1.0))
    ev.append("aug_all full-length %s" % _f(d, lo, hi))
    loss_ok = d >= -0.02
    un = {}
    for cut in ("M", "S"):
        g, lo, hi = addons.mean_gain(a_nc, base, cut, f03)
        un[cut] = g
        ev.append("aug_NC (unseen) %s (f<=0.3) %s" % (cut, _f(g, lo, hi)))
    smaller = np.mean([un["M"], un["S"]]) < np.mean([seen_gain["M"], seen_gain["S"]])
    ev.append("unseen M,S gain %.3f vs seen M,S gain %.3f" % (np.mean([un["M"], un["S"]]), np.mean([seen_gain["M"], seen_gain["S"]])))
    v = SUPPORTED if (seen_ok and loss_ok and smaller) else FALSIFIED
    return _row("H7", "Simple fix works for seen cut types, less for unseen (%s)" % size, v, "; ".join(ev))


def h8(st):
    sizes = st.sizes()
    ev, c1, c2, c3, any_ = [], True, True, True, False
    for s in sizes:
        t = st.csv(s, "conformal_by_length_%s_alpha10.csv")
        if t is None:
            continue
        any_ = True
        piv = t[t.group != "all"].pivot(index="regime", columns="group", values="coverage")
        m, g, nc = piv.loc["mondrian_cal_all_test_all"], piv.loc["global_cal_all_test_all"], piv.loc["mondrian_cal_NC_test_MS"]
        ok1 = bool(((m >= 0.88) & (m <= 0.92)).all())
        ok2 = bool(((g - 0.90).abs() > 0.05).any())
        ok3 = bool((nc < 0.85).any())
        c1 &= ok1; c2 &= ok2; c3 &= ok3
        ev.append("%s: per-length calibration coverage %.3f-%.3f (%s); global threshold %.3f-%.3f (%s); calibrated on N,C and tested on M,S %.3f-%.3f (%s)" % (
            s, m.min(), m.max(), "inside 0.88-0.92" if ok1 else "outside", g.min(), g.max(), "off by >0.05" if ok2 else "within 0.05",
            nc.min(), nc.max(), "below 0.85" if ok3 else "not below 0.85"))
    if not any_:
        return _row("H8", "'I am not sure' needs the fragment length", MISSING, "no conformal results for ESM-2")
    return _row("H8", "'I am not sure' needs the fragment length", SUPPORTED if (c1 and c2 and c3) else FALSIFIED,
                "statement 1 %s, statement 2 %s, statement 3 %s. " % (c1, c2, c3) + "; ".join(ev))


def h9(st):
    sizes = st.sizes()
    if not sizes:
        return _row("H9", "A fragment inside the protein remembers the rest", MISSING, "no ESM-2 results")
    ev, ok = [], True
    for s in sizes:
        c = st.cur(s)
        for f in FR:
            d, lo, hi = analysis.paired_diff(c, ("ctxN", f), c, ("N", f))
            ev.append("%s first %d%% in context minus alone %s" % (s, int(f * 100), _f(d, lo, hi)))
            ok &= d >= 0.05
    v = SUPPORTED if ok else FALSIFIED
    return _row("H9", "A fragment inside the protein remembers the rest", v, "; ".join(ev))


def h10(st):
    if not st.has(TOP):
        return _row("H10", "N-terminal advantage is not just the start methionine (150M)", MISSING, "no 150M results")
    c = st.cur(TOP)
    ev, ok1, ok2 = [], True, True
    for f in FR:
        d, lo, hi = analysis.paired_diff(c, ("N0", f), c, ("C", f))
        ev.append("N0 minus C at f=%.1f %s" % (f, _f(d, lo, hi)))
        ok1 &= d > 0
        gap = c.point("N", f) - c.point("C", f)
        closed = c.point("Cm", f) - c.point("C", f)
        ev.append("f=%.1f: N-C gap %.3f, adding M to C closes %.3f (%.0f%%)" % (f, gap, closed, 100 * closed / gap if gap else float("nan")))
        ok2 &= (gap > 0 and closed < 0.5 * gap)
    return _row("H10", "N-terminal advantage is not just the start methionine (150M)", SUPPORTED if (ok1 and ok2) else FALSIFIED, "; ".join(ev))


def h11(st):
    sizes = st.sizes()
    if not sizes or not st.has("majority"):
        return _row("H11", "Order carries information beyond composition", MISSING, "no ESM-2 results")
    maj = st.cur("majority").point("full", 1.0)
    ev, ok = [], True
    for s in sizes:
        c = st.cur(s)
        d, lo, hi = analysis.paired_diff(c, ("full", 1.0), c, ("shuf", 1.0))
        sh = c.point("shuf", 1.0)
        ev.append("%s: full minus shuffled %s; shuffled %.3f vs twice majority %.3f" % (s, _f(d, lo, hi), sh, 2 * maj))
        ok &= (d >= 0.10 and sh > 2 * maj)
    return _row("H11", "Order carries information beyond composition", SUPPORTED if ok else FALSIFIED, "; ".join(ev))


PER_SIZE = ("H1", "H2", "H6", "H8", "H9", "H11")      # hypotheses stated "for each ESM-2 size"


def all_verdicts(st):
    rows = [h1(st), h2(st), h3(st), h4(st), h5(st), h6(st), h7(st), h8(st), h9(st), h10(st), h11(st)]
    sizes = st.sizes()
    for r in rows:
        if r["id"] in PER_SIZE and sizes and len(sizes) < len(SIZES) and r["verdict"] != MISSING:
            r["verdict"] += " [partial: only sizes %s]" % ", ".join(sizes)
    return pd.DataFrame(rows)


def headline_tables(st):
    """Tables for the README: full-length scores, key cells and L90 for every available model."""
    names = ["majority"] + list(BASES) + st.sizes()
    rows = []
    for n in names:
        c = st.cur(n)
        for key in [("full", 1.0), ("N", 0.2), ("C", 0.2), ("M", 0.2), ("S", 0.2), ("N", 0.5), ("C", 0.5), ("shuf", 1.0)]:
            if c.has(*key):
                r = c.pt[analysis.pkey(*key)]
                rows.append({"model": n, "cut": key[0], "param": key[1], "macro_f1": r["macro_f1"], "lo": r["f1_lo"], "hi": r["f1_hi"], "accuracy": r["accuracy"]})
    t1 = pd.DataFrame(rows)
    l90 = pd.concat([analysis.l90_table(st.cur(n)) for n in names if n != "majority"], ignore_index=True)
    return t1, l90

# Cross-validated heads, fragment curves, L90, paired differences, hide-the-clue effects.
# Works on any feature array X indexed by variant id (composition features or ESM-2 embeddings).
import copy

import numpy as np
import pandas as pd

from . import cuts, metrics
from .data import CLASSES, HIDE_GROUP_NAMES, K
from .heads import C_GRID, Head, select_C

FULL = cuts.CUT_ID["full"]
KEY_STRIDE = 10_000_000          # larger than 1000 x the largest parameter (300) so keys never collide


def gkey(cut_id, param):
    return int(cut_id) * KEY_STRIDE + int(round(float(param) * 1000))


def pkey(cut, param):
    """Canonical dictionary key for a (cut name, parameter) group."""
    return (cut, round(float(param), 3))


class Ctx:
    """Proteins P, variant table V (sorted by protein id), optional hide-the-clue table H."""

    def __init__(self, P, V, H=None):
        self.P, self.V, self.H = P, V, H
        self.part = P["partition"].to_numpy()
        self.y = P["label"].to_numpy()
        self.L = P["L"].to_numpy()
        self.nv = len(V["pid"])
        self.part_of_vid = self.part[V["pid"]]
        if np.any(np.diff(V["pid"]) < 0):
            raise ValueError("variant table must be sorted by protein id")
        self.full_vid = np.full(len(P), -1, dtype=np.int64)
        fv = np.flatnonzero(V["cut"] == FULL)
        self.full_vid[V["pid"][fv]] = fv
        if (self.full_vid < 0).any():
            raise ValueError("every protein needs a full-length variant")
        has_seq = np.array([cuts.needs_sequence(c) for c in range(len(cuts.CUTS))])
        self.has_feat = has_seq[V["cut"]]
        self.start = np.searchsorted(V["pid"], np.arange(len(P) + 1))
        self.fold_ids = sorted(int(p) for p in np.unique(self.part))
        if H is not None:
            self.part_of_h = self.part[H["pid"]]

    def group_key(self):
        cut = self.V["cut"].astype(np.int64)
        par = np.rint(self.V["param"] * 1000).astype(np.int64)
        return cut * KEY_STRIDE + par

    def vid_of(self, cut, param):
        """Variant id of the group (cut, param) for every protein; -1 where a protein has no such variant."""
        if getattr(self, "_gk", None) is None:
            self._gk = self.group_key()
        vids = np.flatnonzero(self._gk == gkey(cuts.CUT_ID[cut], param))
        out = np.full(len(self.y), -1, dtype=np.int64)
        out[self.V["pid"][vids]] = vids
        return out

    def with_context_features(self):
        """Copy of this context in which the in-context pieces (ctxN, ctxC) have feature vectors.

        A protein model gives them one (pooled from the whole-protein pass); the composition baselines do not, so they
        keep the original context. Without this the in-context groups are never predicted and the context test (H9)
        cannot be evaluated."""
        c = copy.copy(self)
        c.has_feat = np.ones(self.nv, dtype=bool)
        return c


def _predict_rows(head, X, rows, chunk=50000):
    out = np.empty((len(rows), K), dtype=np.float32)
    for a in range(0, len(rows), chunk):
        out[a:a + chunk] = head.proba(X[rows[a:a + chunk]])
    return out


def cv_full_trained(ctx, X, XH=None, grid=C_GRID, log=print):
    """Leave-one-partition-out heads trained on full-length proteins only.

    C is chosen inside each fold on partition (k+1) % 5, training on the other three.
    Returns proba (nv x K, NaN where not predicted), probaH, the chosen C per fold, convergence flags.
    """
    proba = np.full((ctx.nv, K), np.nan, dtype=np.float32)
    probaH = None
    if XH is not None:
        probaH = np.full((len(ctx.H["pid"]), K), np.nan, dtype=np.float32)
    info = {"C": {}, "inner": {}, "converged": {}}
    for k in ctx.fold_ids:
        v = (k + 1) % 5
        tr_in = np.flatnonzero((ctx.part != k) & (ctx.part != v))
        va = np.flatnonzero(ctx.part == v)
        C, table = select_C(X[ctx.full_vid[tr_in]], ctx.y[tr_in], X[ctx.full_vid[va]], ctx.y[va], grid)
        tr = np.flatnonzero(ctx.part != k)
        head = Head(C).fit(X[ctx.full_vid[tr]], ctx.y[tr])
        rows = np.flatnonzero((ctx.part_of_vid == k) & ctx.has_feat)
        proba[rows] = _predict_rows(head, X, rows)
        if XH is not None:
            hrows = np.flatnonzero(ctx.part_of_h == k)
            probaH[hrows] = _predict_rows(head, XH, hrows)
        info["C"][k], info["inner"][k], info["converged"][k] = C, table, head.converged
        log("  fold %d: C=%g inner macro-F1 %s converged=%s" % (k, C, {c: round(s, 3) for c, s in table.items()}, head.converged))
    return {"proba": proba, "probaH": probaH, **info}


def cv_full_only(ctx, Xfull, grid=C_GRID):
    """Cross-validation on full-length proteins only (Xfull is n_proteins x d). Used as a cheap canary.
    Returns pooled macro-F1 and accuracy of the out-of-fold predictions."""
    pred = np.zeros(len(ctx.y), dtype=np.int64)
    for k in ctx.fold_ids:
        v = (k + 1) % 5
        tr_in = np.flatnonzero((ctx.part != k) & (ctx.part != v))
        va = np.flatnonzero(ctx.part == v)
        C, _ = select_C(Xfull[tr_in], ctx.y[tr_in], Xfull[va], ctx.y[va], grid)
        tr = np.flatnonzero(ctx.part != k)
        te = np.flatnonzero(ctx.part == k)
        pred[te] = Head(C).fit(Xfull[tr], ctx.y[tr]).proba(Xfull[te]).argmax(axis=1)
    return metrics.macro_f1(ctx.y, pred), metrics.accuracy(ctx.y, pred)


def cv_augmented(ctx, X, cut_names, n_aug, C_by_fold, seed=0, XH=None, log=print):
    """Heads trained on the full proteins plus n_aug random fragments per protein drawn from `cut_names`."""
    V = ctx.V
    cand = np.isin(V["cut"], [cuts.CUT_ID[c] for c in cut_names]) & ctx.has_feat
    proba = np.full((ctx.nv, K), np.nan, dtype=np.float32)
    probaH = None
    if XH is not None:
        probaH = np.full((len(ctx.H["pid"]), K), np.nan, dtype=np.float32)
    conv = {}
    for k in ctx.fold_ids:
        rng = np.random.default_rng(1000 * (seed + 1) + k)
        tr = np.flatnonzero(ctx.part != k)
        picks = [ctx.full_vid[tr]]
        for p in tr:
            a, b = ctx.start[p], ctx.start[p + 1]
            c = a + np.flatnonzero(cand[a:b])
            picks.append(rng.choice(c, size=min(n_aug, len(c)), replace=False))
        rows_tr = np.concatenate(picks)
        ytr = ctx.y[V["pid"][rows_tr]]
        head = Head(C_by_fold[k]).fit(X[rows_tr], ytr)
        rows = np.flatnonzero((ctx.part_of_vid == k) & ctx.has_feat)
        proba[rows] = _predict_rows(head, X, rows)
        if XH is not None:
            hrows = np.flatnonzero(ctx.part_of_h == k)
            probaH[hrows] = _predict_rows(head, XH, hrows)
        conv[k] = head.converged
        log("  fold %d: trained on %d rows (C=%g) converged=%s" % (k, len(rows_tr), C_by_fold[k], head.converged))
    return {"proba": proba, "probaH": probaH, "C": dict(C_by_fold), "converged": conv}


# ------------------------------------------------------------------ curves
class Curves:
    """Per (cut, param) group: macro-F1, accuracy, per-class recall, confusion matrix and the
    bootstrap draws behind them (all groups share the same bootstrap weights, so differences are paired)."""

    def __init__(self, name="head"):
        self.name = name
        self.keys = []
        self.pt = {}
        self.boot_f1, self.boot_acc, self.boot_recall, self.conf = {}, {}, {}, {}
        self.fold_f1 = {}

    # --- access
    def has(self, cut, param):
        return pkey(cut, param) in self.pt

    def point(self, cut, param, col="macro_f1"):
        return self.pt[pkey(cut, param)][col]

    def f1(self, cut, param):
        return self.boot_f1[pkey(cut, param)]

    def df(self):
        rows = []
        for k in self.keys:
            d = dict(self.pt[k])
            d.update({"head": self.name, "cut": k[0], "param": k[1]})
            rows.append(d)
        cols = ["head", "cut", "param", "n_proteins", "mean_fragment_len", "macro_f1", "f1_lo", "f1_hi",
                "accuracy", "acc_lo", "acc_hi", "fold_f1_min", "fold_f1_max"]
        return pd.DataFrame(rows)[cols]

    # --- persistence (small npz: confusion matrices and bootstrap draws)
    def pack(self):
        G = len(self.keys)
        d = {
            "cut_id": np.array([cuts.CUT_ID[k[0]] for k in self.keys], dtype=np.int16),
            "param": np.array([k[1] for k in self.keys], dtype=np.float64),
            "conf": np.stack([self.conf[k] for k in self.keys]).astype(np.float64),
            "boot_f1": np.stack([self.boot_f1[k] for k in self.keys], axis=1).astype(np.float32),
            "boot_acc": np.stack([self.boot_acc[k] for k in self.keys], axis=1).astype(np.float32),
            "boot_recall": np.stack([self.boot_recall[k] for k in self.keys], axis=1).astype(np.float32),
            "fold_f1": np.stack([self.fold_f1[k] for k in self.keys]).astype(np.float64),
            "n_proteins": np.array([self.pt[k]["n_proteins"] for k in self.keys], dtype=np.int64),
            "mean_len": np.array([self.pt[k]["mean_fragment_len"] for k in self.keys], dtype=np.float64),
        }
        assert d["conf"].shape == (G, K, K)
        return d

    @classmethod
    def unpack(cls, d, name="head"):
        cur = cls(name)
        for g in range(len(d["cut_id"])):
            k = pkey(cuts.CUTS[int(d["cut_id"][g])], d["param"][g])
            cur.keys.append(k)
            cur.conf[k] = d["conf"][g]
            cur.boot_f1[k] = d["boot_f1"][:, g]
            cur.boot_acc[k] = d["boot_acc"][:, g]
            cur.boot_recall[k] = d["boot_recall"][:, g, :]
            cur.fold_f1[k] = d["fold_f1"][g]
            f1b, accb = cur.boot_f1[k], cur.boot_acc[k]
            f1 = float(metrics.macro_f1_from_conf(d["conf"][g]))
            acc = float(metrics.accuracy_from_conf(d["conf"][g]))
            lo, hi = metrics.percentile_ci(f1b)
            alo, ahi = metrics.percentile_ci(accb)
            cur.pt[k] = {"n_proteins": int(d["n_proteins"][g]), "mean_fragment_len": float(d["mean_len"][g]),
                         "macro_f1": f1, "f1_lo": lo, "f1_hi": hi, "accuracy": acc, "acc_lo": alo, "acc_hi": ahi,
                         "fold_f1_min": float(np.min(d["fold_f1"][g])), "fold_f1_max": float(np.max(d["fold_f1"][g]))}
        return cur


def compute_curves(ctx, proba, W, min_L=None, name="head", only=None):
    """Curves for all sequence variants that have predictions. With min_L, only proteins with L >= min_L.
    `only` (optional): set of cut names to keep, to keep result files small."""
    V = ctx.V
    pred = np.full(ctx.nv, -1, dtype=np.int64)
    ok = ctx.has_feat & np.isfinite(proba[:, 0])
    if only is not None:
        ok &= np.isin(V["cut"], [cuts.CUT_ID[c] for c in only])
    pred[ok] = proba[ok].argmax(axis=1)
    key = ctx.group_key()
    cur = Curves(name)
    for gk in np.unique(key[ok]):
        vids = np.flatnonzero((key == gk) & ok)
        pids = V["pid"][vids]
        if min_L is not None:
            keep = ctx.L[pids] >= min_L
            vids, pids = vids[keep], pids[keep]
        if len(vids) == 0:
            continue
        cut = cuts.CUTS[int(V["cut"][vids[0]])]
        k = pkey(cut, V["param"][vids[0]])
        y, yh = ctx.y[pids], pred[vids]
        Cb = metrics.boot_confusions(y, yh, W[:, pids])
        f1b, accb, recb = metrics.macro_f1_from_conf(Cb), metrics.accuracy_from_conf(Cb), metrics.recall_from_conf(Cb)
        C0 = metrics.confusion(y, yh)
        lo, hi = metrics.percentile_ci(f1b)
        alo, ahi = metrics.percentile_ci(accb)
        pf = ctx.part[pids]
        ff = np.array([metrics.macro_f1(y[pf == p], yh[pf == p]) for p in ctx.fold_ids])
        cur.keys.append(k)
        cur.pt[k] = {"n_proteins": int(len(vids)), "mean_fragment_len": float(V["n"][vids].mean()),
                     "macro_f1": float(metrics.macro_f1_from_conf(C0)), "f1_lo": lo, "f1_hi": hi,
                     "accuracy": float(metrics.accuracy_from_conf(C0)), "acc_lo": alo, "acc_hi": ahi,
                     "fold_f1_min": float(ff.min()), "fold_f1_max": float(ff.max())}
        cur.boot_f1[k], cur.boot_acc[k], cur.boot_recall[k], cur.conf[k], cur.fold_f1[k] = f1b, accb, recb, C0, ff
    return cur


def l90_table(cur, cut_names=cuts.FRAC_CUTS, thr=0.9):
    """L90 with a bootstrap interval for each fraction-based cut type."""
    full_b, full_pt = cur.f1("full", 1.0), cur.point("full", 1.0)
    rows = []
    for cut in cut_names:
        xs = list(cuts.FRACS)
        ys_pt = [cur.point(cut, f) for f in xs]
        ys_b = np.stack([cur.f1(cut, f) for f in xs], axis=1)
        pt, cens = metrics.l90(xs, ys_pt, full_pt, thr)
        draws, cens_d = [], []
        for b in range(ys_b.shape[0]):
            v, c = metrics.l90(xs, ys_b[b], full_b[b], thr)
            draws.append(v)
            cens_d.append(c)
        lo, hi = metrics.percentile_ci(draws)
        rows.append({"head": cur.name, "cut": cut, "l90": pt, "l90_lo": lo, "l90_hi": hi,
                     "censored_at_0.1": bool(cens), "share_boot_censored": float(np.mean(cens_d)),
                     "share_boot_not_reached": float(np.mean(~np.isfinite(draws)))})
    return pd.DataFrame(rows)


def paired_diff(cur_a, key_a, cur_b=None, key_b=None):
    """F1(a) - F1(b) with a paired 95% bootstrap interval. Curves must share bootstrap weights."""
    cur_b = cur_a if cur_b is None else cur_b
    da, db = cur_a.f1(*key_a), cur_b.f1(*key_b)
    lo, hi = metrics.percentile_ci(da - db)
    return cur_a.point(*key_a) - cur_b.point(*key_b), lo, hi


def k90_table(cur_long, thr=0.9):
    """Smallest absolute prefix/suffix length reaching thr x the full-length score, on proteins longer than 300."""
    full_b, full_pt = cur_long.f1("full", 1.0), cur_long.point("full", 1.0)
    rows = []
    for cut in ("Nk", "Ck"):
        ks = [float(k) for k in cuts.ABS_K]
        pt = next((k for k in ks if cur_long.point(cut, k) >= thr * full_pt), np.nan)
        draws = np.full(len(full_b), np.nan)
        for b in range(len(full_b)):
            for k in ks:
                if cur_long.f1(cut, k)[b] >= thr * full_b[b]:
                    draws[b] = k
                    break
        lo, hi = metrics.percentile_ci(draws)
        rows.append({"head": cur_long.name, "cut": cut, "k90_residues": pt, "k90_lo": lo, "k90_hi": hi,
                     "share_boot_not_reached_by_300": float(np.mean(~np.isfinite(draws)))})
    return pd.DataFrame(rows)


def class_recall_table(cur, cut, param):
    """Per-class recall (point and 95% interval) for one group."""
    k = pkey(cut, param)
    pt = metrics.recall_from_conf(cur.conf[k])
    rows = []
    for i, c in enumerate(CLASSES):
        lo, hi = metrics.percentile_ci(cur.boot_recall[k][:, i])
        rows.append({"head": cur.name, "cut": cut, "param": k[1], "class": c, "recall": float(pt[i]),
                     "lo": lo, "hi": hi, "n_true": int(cur.conf[k][i].sum())})
    return pd.DataFrame(rows)


def recall_diff(cur, a, b, cls):
    """Recall(a) - Recall(b) for one class, paired bootstrap. a and b are (cut, param) keys."""
    i = CLASSES.index(cls)
    ka, kb = pkey(*a), pkey(*b)
    ra, rb = cur.boot_recall[ka][:, i], cur.boot_recall[kb][:, i]
    pa = metrics.recall_from_conf(cur.conf[ka])[i]
    pb = metrics.recall_from_conf(cur.conf[kb])[i]
    lo, hi = metrics.percentile_ci(ra - rb)
    return float(pa - pb), lo, hi


# ------------------------------------------------------------------ when does the head make up its mind (exploratory)
SETTLE_CUTS = ("N", "C", "M", "S")


def settle_table(ctx, proba, W, name="head", cut_names=SETTLE_CUTS):
    """EXPLORATORY (not in the pre-registered list). When does a head 'make up its mind'?

    A protein is *settled* at fraction f when its arg-max prediction is the true class at f and at every larger
    fraction of the grid, full length (f = 1.0) included. Proteins that are wrong at full length never settle.
    The settled share is never above the plain accuracy at f: a protein can be right at f and wrong later.
    Returns (curve, f50): `curve` has one row per cut, class ('all' or a compartment) and fraction with the settled
    share and the plain accuracy, each with a 95% bootstrap interval (proteins resampled with the shared weights W);
    `f50` has one row per cut and class with the smallest fraction at which half of the proteins that are right at
    full length have settled."""
    grid = list(cuts.FRACS) + [1.0]
    n = len(ctx.y)
    full_ok = proba[ctx.full_vid].argmax(axis=1) == ctx.y
    groups = [("all", np.arange(n))] + [(c, np.flatnonzero(ctx.y == i)) for i, c in enumerate(CLASSES)]
    curve_rows, f50_rows = [], []
    for cut in cut_names:
        correct = np.zeros((n, len(grid)), dtype=bool)
        for j, f in enumerate(cuts.FRACS):
            vid = ctx.vid_of(cut, f)
            if (vid < 0).any():
                raise ValueError("some proteins have no %s variant at fraction %s" % (cut, f))
            correct[:, j] = proba[vid].argmax(axis=1) == ctx.y
        correct[:, -1] = full_ok
        settled = np.logical_and.accumulate(correct[:, ::-1], axis=1)[:, ::-1]
        for cls, idx in groups:
            Wg = W[:, idx].astype(np.float64)
            den = Wg.sum(axis=1)[:, None]
            s_b, a_b = (Wg @ settled[idx]) / den, (Wg @ correct[idx]) / den
            s_pt, a_pt = settled[idx].mean(axis=0), correct[idx].mean(axis=0)
            s_lo, s_hi = np.percentile(s_b, [2.5, 97.5], axis=0)
            a_lo, a_hi = np.percentile(a_b, [2.5, 97.5], axis=0)
            for j, f in enumerate(grid):
                curve_rows.append({"head": name, "cut": cut, "class": cls, "fraction": f, "n_proteins": int(len(idx)),
                                   "settled": float(s_pt[j]), "settled_lo": float(s_lo[j]), "settled_hi": float(s_hi[j]),
                                   "accuracy": float(a_pt[j]), "accuracy_lo": float(a_lo[j]), "accuracy_hi": float(a_hi[j])})

            def f50(c):
                return grid[int(np.argmax(c >= 0.5 * c[-1]))] if c[-1] > 0 else np.nan
            draws = np.array([f50(c) for c in s_b], dtype=float)
            lo, hi = metrics.percentile_ci(draws)
            f50_rows.append({"head": name, "cut": cut, "class": cls, "n_proteins": int(len(idx)),
                             "right_at_full_length": float(s_pt[-1]), "f50": f50(s_pt), "f50_lo": lo, "f50_hi": hi})
    return pd.DataFrame(curve_rows), pd.DataFrame(f50_rows)


# ------------------------------------------------------------------ hide the clue
def _wmean_ci(W, x):
    """Weighted bootstrap mean of x (proteins) using weight rows W (B x n)."""
    W = np.asarray(W, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    b = (W @ x) / W.sum(axis=1)
    return float(x.mean()), metrics.percentile_ci(b)


def hide_effects(ctx, proba, probaH, W, name="head"):
    """Drop in the probability of the true class after editing the annotated signal, against the same edit
    on a same-length random block (mean over the three random draws). One row per (group, edit)."""
    H = ctx.H
    pid, grp, edit, kind = H["pid"], H["group"], H["edit"], H["kind"]
    y = ctx.y
    n = len(pid)
    p_edit = probaH[np.arange(n), y[pid]].astype(np.float64)
    P_orig = proba[ctx.full_vid[pid]]
    p_orig = P_orig[np.arange(n), y[pid]].astype(np.float64)
    drop = p_orig - p_edit
    ok_orig = P_orig.argmax(axis=1) == y[pid]
    ok_edit = probaH.argmax(axis=1) == y[pid]
    rows = []
    for gi, g in enumerate(HIDE_GROUP_NAMES):
        for ei, e in enumerate(cuts.EDITS):
            m = np.flatnonzero((grp == gi) & (edit == ei))
            if len(m) == 0:
                continue
            o = m[np.lexsort((kind[m], pid[m]))]
            kk = kind[o].reshape(-1, 4)
            pp = pid[o].reshape(-1, 4)
            if not (np.all(kk == np.arange(4)) and np.all(pp == pp[:, :1])):
                raise ValueError("hide table rows are not arranged as 4 kinds per protein")
            pids = pp[:, 0]
            d = drop[o].reshape(-1, 4)
            d_sig, d_rand = d[:, 0], d[:, 1:].mean(axis=1)
            Wg = W[:, pids]
            m_sig, ci_sig = _wmean_ci(Wg, d_sig)
            m_rnd, ci_rnd = _wmean_ci(Wg, d_rand)
            m_dif, ci_dif = _wmean_ci(Wg, d_sig - d_rand)
            was_ok = ok_orig[o].reshape(-1, 4)[:, 0]
            flip_sig = (was_ok & ~ok_edit[o].reshape(-1, 4)[:, 0]).mean()
            flip_rnd = (was_ok[:, None] & ~ok_edit[o].reshape(-1, 4)[:, 1:]).mean()
            rows.append({"head": name, "group": g, "edit": e, "n_proteins": int(len(pids)),
                         "p_true_original": float(p_orig[o].reshape(-1, 4)[:, 0].mean()),
                         "drop_signal": m_sig, "drop_signal_lo": ci_sig[0], "drop_signal_hi": ci_sig[1],
                         "drop_random": m_rnd, "drop_random_lo": ci_rnd[0], "drop_random_hi": ci_rnd[1],
                         "diff": m_dif, "diff_lo": ci_dif[0], "diff_hi": ci_dif[1],
                         "flip_to_wrong_signal": float(flip_sig), "flip_to_wrong_random": float(flip_rnd)})
    return pd.DataFrame(rows)

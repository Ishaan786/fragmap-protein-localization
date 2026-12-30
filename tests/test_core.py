# Unit tests for the model-free parts of fragmap. Run: python -m pytest tests -q
# (or call every test_* function). No network, no model.
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fragmap import conformal, cuts, data, features, metrics  # noqa: E402

SEQ = "ACDEFGHIKLMNPQRSTVWY" * 3


# ------------------------------------------------------------------ cuts
def test_splitmix_is_pinned():
    # If these change, fragments on another machine would silently differ.
    got = [int(v) for v in cuts._u64(cuts._key("P12345", "S|0.30"), 4)]
    assert got == [3538762709023111222, 10545873313793218736, 957284791824575455, 3633328473471468833]
    assert cuts.fragment(SEQ, "P12345", "S", 0.3) == "ADEIKPQSAILNACEPTV"
    assert cuts.fragment(SEQ, "P12345", "shuf", 1.0) == "VNDDYKQWAWHTASGNPTQEFCFKDFCEAPQIYGVMRLIRMETNCKWSIMYPLVLSRHGH"


def test_frac_len_rounds_half_up_and_has_floor():
    assert cuts.frac_len(433, 0.1) == 43
    assert cuts.frac_len(45, 0.1) == 10      # minimum fragment length
    assert cuts.frac_len(25, 0.5) == 13      # 12.5 rounds up (not banker's rounding)
    assert cuts.frac_len(41, 0.9) == 37
    assert cuts.frac_len(8, 0.5) == 8        # never longer than the protein


def test_simple_cuts():
    L = len(SEQ)
    assert cuts.fragment(SEQ, "X", "N", 0.2) == SEQ[:12]
    assert cuts.fragment(SEQ, "X", "C", 0.2) == SEQ[L - 12:]
    assert cuts.fragment(SEQ, "X", "M", 0.3) == "CDEFGHIKLMNPQRSTVW"
    assert cuts.fragment(SEQ, "X", "Nk", 30) == SEQ[:30]
    assert cuts.fragment(SEQ, "X", "Ck", 30) == SEQ[-30:]
    assert cuts.fragment(SEQ, "X", "N0", 0.2) == SEQ[1:13]
    assert cuts.fragment(SEQ, "X", "Cm", 0.2) == "M" + SEQ[-12:]
    assert cuts.fragment(SEQ, "X", "full", 1.0) == SEQ


def test_scatter_is_ordered_subsequence_and_shuffle_is_permutation():
    seq = "".join(np.random.default_rng(0).choice(list(data.AA20), size=300))
    for f in cuts.FRACS:
        frag = cuts.fragment(seq, "Q1", "S", f)
        assert len(frag) == cuts.frac_len(300, f)
        it = iter(seq)
        assert all(ch in it for ch in frag), "scattered fragment must keep original order"
    sh = cuts.fragment(seq, "Q1", "shuf", 1.0)
    assert sorted(sh) == sorted(seq) and sh != seq
    assert cuts.fragment(seq, "Q1", "S", 0.5) == cuts.fragment(seq, "Q1", "S", 0.5)   # deterministic
    assert cuts.fragment(seq, "Q1", "S", 0.5) != cuts.fragment(seq, "Q2", "S", 0.5)   # depends on protein


def test_fragment_length_matches_fragment_for_every_spec():
    rng = np.random.default_rng(1)
    for L in (41, 60, 250, 1000):
        seq = "".join(rng.choice(list(data.AA20), size=L))
        for cut, par in cuts.variant_specs(L):
            if cut in cuts.CTX_CUTS:
                a, b = cuts.context_region(L, cut, par)
                assert b - a == cuts.fragment_length(L, cut, par)
                continue
            assert len(cuts.fragment(seq, "Z", cut, par)) == cuts.fragment_length(L, cut, par), (L, cut, par)


def test_variant_specs_counts():
    s = cuts.variant_specs(1000)
    assert len(s) == 1 + 4 * 9 + 2 * 9 + 2 * 4 + 1 + 2 * 4          # 72 specs for a long protein
    short = cuts.variant_specs(41)
    assert ("Nk", 50.0) not in short and ("Nk", 30.0) in short       # k < L only
    assert all(c in cuts.CUT_ID for c, _ in s)


def test_table_hash_is_stable_and_sensitive():
    import pandas as pd
    P = pd.DataFrame({"pid": [0, 1], "acc": ["A", "B"], "L": [100, 200]})
    V = cuts.build_variant_table(P)
    h1 = cuts.table_hash(V, ["A", "B"])
    assert h1 == cuts.table_hash(cuts.build_variant_table(P), ["A", "B"])
    P2 = P.copy(); P2.loc[1, "L"] = 201
    assert h1 != cuts.table_hash(cuts.build_variant_table(P2), ["A", "B"])


# ------------------------------------------------------------------ hide-the-clue edits
def test_edits():
    seq = "M" + "ACDEFGHIKLMNPQRSTVWY" * 5            # length 101
    idx = np.arange(1, 21)                            # an N-terminal "signal", residue 0 protected
    r = cuts.apply_edit(seq, "H1", idx, "del", "sig")
    assert r == seq[0] + seq[21:] and len(r) == 81
    g = cuts.apply_edit(seq, "H1", idx, "gs", "sig")
    assert len(g) == 101 and g[0] == "M" and g[1:21] == "GS" * 10 and g[21:] == seq[21:]
    s = cuts.apply_edit(seq, "H1", idx, "shuf", "sig")
    assert len(s) == 101 and s[0] == "M" and s[21:] == seq[21:]
    assert sorted(s[1:21]) == sorted(seq[1:21]) and s[1:21] != seq[1:21]


def test_random_block_avoids_signal_and_residue_zero():
    L = 120
    idx = np.arange(1, 26)
    for kind in cuts.HKINDS[1:]:
        a = cuts.random_block("ACC1", kind, L, idx)
        assert a is not None and a >= 1 and a + len(idx) <= L
        assert a >= idx[-1] + 1 or a + len(idx) <= idx[0], "block overlaps the signal"
        assert a == cuts.random_block("ACC1", kind, L, idx)                   # deterministic
    # C-terminal 3-residue signal
    idx2 = np.array([117, 118, 119])
    a = cuts.random_block("ACC2", "r0", 120, idx2)
    assert not (set(range(a, a + 3)) & set(idx2.tolist())) and a >= 1


# ------------------------------------------------------------------ features
def test_features():
    x = features.encode(SEQ)
    c = features.comp20(x)
    assert c.shape == (20,) and abs(c.sum() - 1) < 1e-6 and np.allclose(c, 0.05)
    d = features.dipep400(x)
    assert d.shape == (400,) and abs(d.sum() - 1) < 1e-6
    t = features.termwin60(features.encode("AAAAAAAAAA"))
    assert t.shape == (60,) and abs(t[0] - 1) < 1e-6 and abs(t[20] - 1) < 1e-6 and abs(t[40] - 1) < 1e-6
    for kind, dim in features.FEATURE_SETS.items():
        assert features.featurize([SEQ, SEQ[:15]], kind).shape == (2, dim)


# ------------------------------------------------------------------ metrics
def test_macro_f1_matches_sklearn():
    from sklearn.metrics import accuracy_score, f1_score
    rng = np.random.default_rng(2)
    y = rng.integers(0, 10, 2000)
    yhat = np.where(rng.random(2000) < 0.4, y, rng.integers(0, 10, 2000))
    assert abs(metrics.macro_f1(y, yhat) - f1_score(y, yhat, average="macro", labels=list(range(10)), zero_division=0)) < 1e-12
    assert abs(metrics.accuracy(y, yhat) - accuracy_score(y, yhat)) < 1e-12
    # a class that never occurs and is never predicted counts as F1 = 0 (sklearn labels=... behaviour)
    y2 = np.minimum(y, 8); yh2 = np.minimum(yhat, 8)
    assert abs(metrics.macro_f1(y2, yh2) - f1_score(y2, yh2, average="macro", labels=list(range(10)), zero_division=0)) < 1e-12


def test_bootstrap_weights_and_confusions():
    part = np.repeat(np.arange(5), [30, 40, 50, 60, 70])
    W = metrics.bootstrap_weights(part, 50, seed=3)
    for p in range(5):
        assert np.allclose(W[:, part == p].sum(axis=1), (part == p).sum())
    rng = np.random.default_rng(4)
    y = rng.integers(0, 10, len(part)); yhat = rng.integers(0, 10, len(part))
    ones = np.ones((1, len(part)), dtype=np.float32)
    assert np.allclose(metrics.boot_confusions(y, yhat, ones)[0], metrics.confusion(y, yhat))
    Cb = metrics.boot_confusions(y, yhat, W)
    assert np.allclose(Cb.sum(axis=(1, 2)), len(part))
    # bootstrap mean of macro-F1 is close to the point estimate
    f = metrics.macro_f1_from_conf(Cb)
    assert abs(f.mean() - metrics.macro_f1(y, yhat)) < 0.03


def test_l90():
    xs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    ys = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]      # linear, full = 1.0
    v, cens = metrics.l90(xs, ys, 1.0)
    assert abs(v - 0.9) < 1e-9 and not cens
    v, cens = metrics.l90(xs, [0.95] * 9, 1.0)
    assert v == 0.1 and cens                                   # already above the line at 0.1
    v, cens = metrics.l90(xs, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 1.0)
    assert abs(v - (0.9 + (0.9 - 0.0) / (1.0 - 0.0) * 0.1)) < 1e-9   # crosses between 0.9 and 1.0
    v, cens = metrics.l90(xs, [0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.5], 1.0)
    assert 0.9 < v < 1.0


# ------------------------------------------------------------------ conformal
def test_conformal_coverage_on_calibrated_data():
    rng = np.random.default_rng(5)
    n, K = 30000, 10
    P = rng.dirichlet(np.full(K, 0.3), size=n)
    y = np.array([rng.choice(K, p=p) for p in P])           # labels drawn from the probabilities: perfectly calibrated
    nlen = rng.integers(10, 600, n)
    bins = conformal.length_bin(nlen)
    cal = np.arange(n) < n // 2
    s = conformal.lac_scores(P[cal], y[cal])
    for alpha in (0.1, 0.2):
        qh = conformal.mondrian_qhat(s, bins[cal], alpha)
        sets = conformal.prediction_sets(P[~cal], bins[~cal], qh)
        cov = conformal.evaluate_sets(sets, y[~cal])["coverage"]
        assert abs(cov - (1 - alpha)) < 0.02, (alpha, cov)
        for b in range(conformal.N_BINS):
            m = bins[~cal] == b
            if m.sum() > 500:
                assert abs(conformal.evaluate_sets(sets[m], y[~cal][m])["coverage"] - (1 - alpha)) < 0.04


def test_conformal_quantile_small_n():
    assert conformal.qhat(np.array([0.1, 0.2]), 0.1) == np.inf     # too few points -> abstain everywhere (all classes)
    assert abs(conformal.qhat(np.arange(100) / 100, 0.1) - 0.90) < 1e-12   # k = ceil(101 * 0.9) = 91 -> 91st smallest = 0.90


# ------------------------------------------------------------------ analysis layer
def _toy(n=200, seed=0):
    import pandas as pd
    rng = np.random.default_rng(seed)
    P = pd.DataFrame({"pid": np.arange(n), "acc": ["A%d" % i for i in range(n)],
                      "partition": np.arange(n) % 5, "label": rng.integers(0, 10, n),
                      "L": rng.integers(41, 400, n)})
    return P, cuts.build_variant_table(P)


def test_group_keys_never_collide():
    from fragmap import analysis
    for L in (41, 301, 1000):
        specs = cuts.variant_specs(L)
        keys = {analysis.gkey(cuts.CUT_ID[c], p) for c, p in specs}
        assert len(keys) == len(specs), L
    # the case that collided in an earlier draft: Nk at 150 vs Ck at 50
    assert analysis.gkey(cuts.CUT_ID["Nk"], 150) != analysis.gkey(cuts.CUT_ID["Ck"], 50)


def test_curves_oracle_l90_pack_roundtrip_and_pairing():
    from fragmap import analysis
    P, V = _toy()
    ctx = analysis.Ctx(P, V)
    proba = np.zeros((ctx.nv, 10), dtype=np.float32)
    proba[np.arange(ctx.nv), ctx.y[V["pid"]]] = 1.0
    W = metrics.bootstrap_weights(ctx.part, 40, seed=1)
    cur = analysis.compute_curves(ctx, proba, W, name="oracle")
    n_groups = len({(c, round(p, 3)) for L in P["L"] for c, p in cuts.variant_specs(int(L)) if c not in cuts.CTX_CUTS})
    assert len(cur.keys) == n_groups
    assert abs(cur.point("full", 1.0) - 1.0) < 1e-12 and abs(cur.point("N", 0.1) - 1.0) < 1e-12
    t = analysis.l90_table(cur)
    assert (t["l90"] == 0.1).all() and t["censored_at_0.1"].all()
    d, lo, hi = analysis.paired_diff(cur, ("N", 0.2), cur, ("C", 0.2))
    assert d == 0 and lo == 0 and hi == 0
    back = analysis.Curves.unpack(cur.pack(), "oracle")
    assert back.keys == cur.keys
    for k in cur.keys[:10]:
        assert abs(back.pt[k]["macro_f1"] - cur.pt[k]["macro_f1"]) < 1e-12
        assert np.allclose(back.boot_f1[k], cur.boot_f1[k])
    # subset by length keeps only long proteins
    cur_long = analysis.compute_curves(ctx, proba, W, min_L=301, name="oracle")
    assert cur_long.pt[analysis.pkey("full", 1.0)]["n_proteins"] == int((P["L"] >= 301).sum())
    k90 = analysis.k90_table(cur_long)
    assert (k90["k90_residues"] == 10).all()


def test_hide_effects_toy():
    from fragmap import analysis
    P, V = _toy(100)
    n = 20
    H = {"pid": np.repeat(np.arange(n), 12).astype(np.int32),
         "group": np.zeros(n * 12, dtype=np.int8),
         "edit": np.tile(np.repeat(np.arange(3), 4), n).astype(np.int8),
         "kind": np.tile(np.arange(4), 3 * n).astype(np.int8),
         "n": np.full(n * 12, 100, dtype=np.int16), "w": np.full(n * 12, 10, dtype=np.int16)}
    ctx = analysis.Ctx(P, V, H)
    proba = np.zeros((ctx.nv, 10), dtype=np.float32)
    proba[np.arange(ctx.nv), ctx.y[V["pid"]]] = 1.0
    probaH = np.zeros((len(H["pid"]), 10), dtype=np.float32)
    yy = ctx.y[H["pid"]]
    ptrue = np.where(H["kind"] == 0, 0.2, 0.9)
    probaH[np.arange(len(yy)), yy] = ptrue
    probaH[np.arange(len(yy)), (yy + 1) % 10] = 1 - ptrue
    W = metrics.bootstrap_weights(ctx.part, 60, seed=2)
    t = analysis.hide_effects(ctx, proba, probaH, W)
    assert len(t) == 3 and (t["n_proteins"] == n).all()
    assert np.allclose(t["drop_signal"], 0.8, atol=1e-6) and np.allclose(t["drop_random"], 0.1, atol=1e-6)
    assert (t["diff_lo"] > 0.6).all()


def test_settle_table_matches_independent_computation():
    from fragmap import analysis
    P, V = _toy(200, seed=3)
    ctx = analysis.Ctx(P, V)
    n = ctx.y.shape[0]
    rng = np.random.default_rng(5)
    grid = list(cuts.FRACS) + [1.0]
    pattern = rng.random((n, len(grid))) < 0.6            # right/wrong at each fraction of the grid (last = full length)
    pattern[:, -1] = rng.random(n) < 0.8
    # class 0 settles at f = 0.2 for everybody (wrong at 0.1, right from 0.2 on), to pin f50 down exactly
    c0 = ctx.y == 0
    pattern[c0] = True
    pattern[c0, 0] = False
    proba = np.zeros((ctx.nv, 10), dtype=np.float32)
    proba[np.arange(ctx.nv), ctx.y[V["pid"]]] = 1.0         # oracle everywhere, then overwrite the cells we test
    def put(vid, ok):
        p = np.zeros((n, 10), dtype=np.float32)
        p[np.arange(n), np.where(ok, ctx.y, (ctx.y + 1) % 10)] = 1.0
        proba[vid] = p
    for cut in analysis.SETTLE_CUTS:
        for j, f in enumerate(cuts.FRACS):
            put(ctx.vid_of(cut, f), pattern[:, j])
    put(ctx.full_vid, pattern[:, -1])
    W = metrics.bootstrap_weights(ctx.part, 50, seed=4)
    curve, f50 = analysis.settle_table(ctx, proba, W, name="toy")
    # independent re-computation with plain loops
    settle_idx = np.array([next((j for j in range(len(grid)) if pattern[i, j:].all()), len(grid)) for i in range(n)])
    for cut in analysis.SETTLE_CUTS:
        t = curve[(curve["cut"] == cut) & (curve["class"] == "all")].sort_values("fraction")
        want_settled = np.array([(settle_idx <= j).mean() for j in range(len(grid))])
        assert np.allclose(t["settled"], want_settled) and np.allclose(t["accuracy"], pattern.mean(axis=0))
        assert (t["settled"] <= t["accuracy"] + 1e-12).all()                      # settled is never above plain accuracy
        assert ((0 <= t["settled_lo"]) & (t["settled_lo"] <= t["settled_hi"]) & (t["settled_hi"] <= 1)).all()
        r = f50[(f50["cut"] == cut) & (f50["class"] == "Cytoplasm")].iloc[0]       # class 0 is Cytoplasm
        assert r["f50"] == 0.2 and r["right_at_full_length"] == 1.0
        s_all = want_settled
        j50 = int(np.argmax(s_all >= 0.5 * s_all[-1]))
        assert f50[(f50["cut"] == cut) & (f50["class"] == "all")].iloc[0]["f50"] == grid[j50]


def run_all():
    names = [n for n in sorted(globals()) if n.startswith("test_")]
    for n in names:
        globals()[n]()
        print("ok  ", n)
    print("%d tests passed" % len(names))


if __name__ == "__main__":
    run_all()

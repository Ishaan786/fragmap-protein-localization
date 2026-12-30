# Tests for the extraction plumbing with the stand-in encoder (NOT a protein model).
# The Hugging Face path is not exercised here: ESM-2 cannot be run in the environment where this was written.
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fragmap import cuts, data, embed_esm  # noqa: E402


def _toy_proteins(n=30, seed=0, lmax=130):
    import pandas as pd
    rng = np.random.default_rng(seed)
    seqs = ["".join(rng.choice(list(data.AA20), size=int(rng.integers(41, lmax)))) for _ in range(n)]
    return pd.DataFrame({"pid": np.arange(n), "acc": ["T%03d" % i for i in range(n)], "seq": seqs,
                         "L": [len(s) for s in seqs], "partition": np.arange(n) % 5,
                         "label": rng.integers(0, 10, n)})


def test_standin_selftest_and_stage_shapes():
    P = _toy_proteins()
    V = cuts.build_variant_table(P)
    enc = embed_esm.StandInEncoder(dim=16)
    assert embed_esm.selftest(enc, P, V, n=6, hf=False)
    start = embed_esm.protein_starts(V, len(P))
    vid, emb, ntok = embed_esm.stage_full(enc, P, V, start, 0, 5)
    assert len(vid) == 5 * (1 + 8) and emb.shape == (45, 16) and emb.dtype == np.float16 and len(set(vid.tolist())) == 45
    vid2, emb2, _ = embed_esm.stage_frag(enc, P, V, start, 0, 5)
    skip = {cuts.CUT_ID["full"], cuts.CUT_ID["ctxN"], cuts.CUT_ID["ctxC"]}
    expect = [v for v in range(start[0], start[5]) if int(V["cut"][v]) not in skip]
    assert vid2.tolist() == expect


def test_dedup_embeds_identical_sequences_once():
    P = _toy_proteins(5)
    V = cuts.build_variant_table(P)
    start = embed_esm.protein_starts(V, len(P))
    enc = embed_esm.StandInEncoder(dim=8)
    vid, emb, _ = embed_esm.stage_frag(enc, P, V, start, 0, 5)
    assert enc.n_seqs < len(vid)                      # short proteins give identical 10-residue fragments
    # identical sequences got identical rows
    seqs = P["seq"].to_numpy(); accs = P["acc"].to_numpy()
    frag = {int(v): cuts.fragment(seqs[V["pid"][v]], accs[V["pid"][v]], cuts.CUTS[int(V["cut"][v])], V["param"][v]) for v in vid}
    by_seq = {}
    for i, v in enumerate(vid):
        by_seq.setdefault(frag[int(v)], []).append(i)
    dup = [ix for ix in by_seq.values() if len(ix) > 1]
    assert dup and all(np.array_equal(emb[ix[0]], emb[j]) for ix in dup for j in ix)


def test_run_assemble_resume_and_checks():
    P = _toy_proteins(30)
    V = cuts.build_variant_table(P)
    out = tempfile.mkdtemp()
    try:
        enc = embed_esm.StandInEncoder(dim=16)
        files = embed_esm.run_extraction(enc, "t", P, V, out, chunk=10, hide_seqs=lambda: iter(["ACDEFGHIKLMNPQRSTVWY", "AAAAAAAAAAAA"]), log=lambda *a: None)
        assert enc.calls == 3 + 3 + 1
        px, pxh = embed_esm.assemble(out, "t", V, 16, n_hide=2)
        X = np.load(px, mmap_mode="r")
        assert X.shape == (len(V["pid"]), 16) and np.load(pxh).shape == (2, 16)
        # sequence variants equal a direct embedding of the fragment
        enc2 = embed_esm.StandInEncoder(dim=16)
        rng = np.random.default_rng(0)
        skip = {cuts.CUT_ID[c] for c in ("full",) + cuts.CTX_CUTS}
        for v in rng.choice(np.flatnonzero(~np.isin(V["cut"], list(skip))), 40, replace=False):
            p = int(V["pid"][v])
            fr = cuts.fragment(P["seq"].iat[p], P["acc"].iat[p], cuts.CUTS[int(V["cut"][v])], V["param"][v])
            assert np.allclose(X[v].astype(np.float32), enc2.pooled([fr])[0][0], atol=2e-2, rtol=2e-2)
        # in-context variants equal the pooled range of the full-protein pass, and differ from the fragment alone
        n_diff = 0
        for v in rng.choice(np.flatnonzero(np.isin(V["cut"], embed_esm.CTX_IDS)), 40, replace=False):
            p = int(V["pid"][v]); s = P["seq"].iat[p]; cut = cuts.CUTS[int(V["cut"][v])]
            a, b = cuts.context_region(len(s), cut, V["param"][v])
            via_ctx = enc2._hidden(s)[a:b].mean(axis=0)
            assert np.allclose(X[v].astype(np.float32), via_ctx, atol=2e-2, rtol=2e-2)
            alone = enc2.pooled([s[a:b]])[0][0]
            n_diff += not np.allclose(X[v].astype(np.float32), alone, atol=2e-2, rtol=2e-2)
        assert n_diff > 30, "stand-in should make in-context and standalone fragments differ"
        # resume: remove one chunk, only that chunk is recomputed
        os.remove(os.path.join(out, "t_frag_001.npz"))
        enc3 = embed_esm.StandInEncoder(dim=16)
        embed_esm.run_extraction(enc3, "t", P, V, out, chunk=10, hide_seqs=lambda: iter(["ACDEFGHIKLMNPQRSTVWY", "AAAAAAAAAAAA"]), log=lambda *a: None)
        assert enc3.calls == 1
        # a truncated file counts as missing
        with open(os.path.join(out, "t_full_002.npz"), "wb") as f:
            f.write(b"not a zip")
        enc4 = embed_esm.StandInEncoder(dim=16)
        embed_esm.run_extraction(enc4, "t", P, V, out, chunk=10, log=lambda *a: None)
        assert enc4.calls == 1
        # assembly refuses an incomplete set
        os.remove(os.path.join(out, "t_frag_000.npz"))
        try:
            embed_esm.assemble(out, "t", V, 16)
            raise AssertionError("assemble should have failed")
        except ValueError:
            pass
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_stray_tmp_files_other_tags_and_separate_xdir():
    P = _toy_proteins(12)
    V = cuts.build_variant_table(P)
    out, work = tempfile.mkdtemp(), tempfile.mkdtemp()
    try:
        enc = embed_esm.StandInEncoder(dim=8)
        embed_esm.run_extraction(enc, "t", P, V, out, chunk=6, hide_seqs=lambda: iter(["ACDEFGHIKLMNPQRSTVWY"]), log=lambda *a: None)
        good = embed_esm.chunk_files(out, "t")
        assert len(good) == 4                                   # 2 chunks x (full, frag)
        # an interrupted write leaves a half-written temporary file: assemble must ignore it, clean_tmp must remove it
        with open(os.path.join(out, "t_frag_001.npz.tmp.npz"), "wb") as f:
            f.write(b"half")
        # files of another model (tag "tt") must not be picked up for tag "t"
        shutil.copy(good[0], os.path.join(out, "tt_full_000.npz"))
        assert embed_esm.chunk_files(out, "t") == good
        assert len(embed_esm.chunk_files(out, "tt")) == 1
        px, pxh = embed_esm.assemble(out, "t", V, 8, n_hide=1, xdir=work)
        assert os.path.dirname(px) == work and os.path.dirname(pxh) == work
        assert np.load(px, mmap_mode="r").shape == (len(V["pid"]), 8)
        assert embed_esm.clean_tmp(out) == 1
        assert not any(f.endswith(".tmp.npz") for f in os.listdir(out))
    finally:
        shutil.rmtree(out, ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)


def test_nonfinite_embeddings_are_rejected():
    P = _toy_proteins(10)
    V = cuts.build_variant_table(P)

    class Bad(embed_esm.StandInEncoder):
        def pooled(self, seqs, regions=None):
            m, r = super().pooled(seqs, regions)
            m[0, 0] = np.nan
            return m, r

    out = tempfile.mkdtemp()
    try:
        try:
            embed_esm.run_extraction(Bad(dim=8), "b", P, V, out, chunk=10, log=lambda *a: None)
            raise AssertionError("should have raised")
        except FloatingPointError:
            pass
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_run_model_end_to_end_predicts_in_context_pieces():
    """The whole path with the stand-in encoder on a toy set (heads, curves, add-ons, hide-the-clue, simple fix).

    Regression test: the in-context pieces (ctxN, ctxC) must be predicted in a protein-model run, or the context test
    (H9) cannot be evaluated. The composition baselines have no vectors for them and keep the original context."""
    import pandas as pd
    from fragmap import analysis, esm_run, pipeline
    P = _toy_proteins(100, seed=1, lmax=400)
    V = cuts.build_variant_table(P)
    rows = []
    for pid in range(len(P)):
        L = int(P["L"].iat[pid])
        if L >= 70 and len(rows) < 30:
            ann = np.zeros(L, dtype=np.int8)
            ann[1:21] = 1                                     # a signal peptide on residues 2-21
            rows.append((P["acc"].iat[pid], "SP", ann))
    S = pd.DataFrame(rows, columns=["acc", "types", "ann"])
    H, _ = cuts.build_hide_table(P, S)
    assert len(H["pid"]) == len(rows) * 12
    ctx, W = pipeline.make_ctx(P, V, H)
    is_ctx = np.isin(V["cut"], embed_esm.CTX_IDS)
    assert not ctx.has_feat[is_ctx].any() and ctx.has_feat[~is_ctx].all()      # composition baselines: no vectors there
    ctx_esm = ctx.with_context_features()
    assert ctx_esm.has_feat.all() and not ctx.has_feat[is_ctx].any()           # a copy: the original is unchanged
    out, work, res = tempfile.mkdtemp(), tempfile.mkdtemp(), tempfile.mkdtemp()
    try:
        esm_run.run_model("t", P, S, V, H, ctx, W, out, res, floor_f1=0.0, chunk=50, do_fix=True,
                          allow_canary_failure=True, enc=embed_esm.StandInEncoder(dim=16), log=lambda *a: None, workdir=work)
        cur = analysis.Curves.unpack(dict(np.load(os.path.join(res, "curves_t.npz"))), "t")
        for cut in cuts.CTX_CUTS:
            for f in cuts.CTX_FRACS:
                assert cur.has(cut, f), (cut, f)
                assert cur.pt[analysis.pkey(cut, f)]["n_proteins"] == len(P)
        d, lo, hi = analysis.paired_diff(cur, ("ctxN", 0.2), cur, ("N", 0.2))            # what H9 computes
        assert np.isfinite([d, lo, hi]).all()
        # predicting the extra pieces changes nothing else: same head, same rows, same numbers for every ordinary piece
        X = np.load(os.path.join(work, "X_t.npy"), mmap_mode="r")
        base = analysis.cv_full_trained(ctx, X, log=lambda *a: None)
        both = analysis.cv_full_trained(ctx_esm, X, log=lambda *a: None)
        ok = ctx.has_feat
        assert np.allclose(base["proba"][ok], both["proba"][ok], atol=1e-6)
        assert np.isnan(base["proba"][~ok]).all() and np.isfinite(both["proba"][~ok]).all()
        for name in ("hide_t.csv", "run_info_t.json", "settle_t.csv", "fix_gain_t_aug_all.csv", "curves_t_aug_NC.npz",
                     "conformal_by_length_t_alpha10.csv", "signal_prefix_t.csv", "k90_t.csv"):
            assert os.path.exists(os.path.join(res, name)), name
    finally:
        for d_ in (out, work, res):
            shutil.rmtree(d_, ignore_errors=True)


def run_all():
    names = [n for n in sorted(globals()) if n.startswith("test_")]
    for n in names:
        globals()[n]()
        print("ok  ", n)
    print("%d tests passed" % len(names))


if __name__ == "__main__":
    run_all()

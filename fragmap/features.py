# Composition-only baseline features. They see only the fragment itself.
import numpy as np

from .data import AA20

_LUT = np.full(256, -1, dtype=np.int8)
for _i, _a in enumerate(AA20):
    _LUT[ord(_a)] = _i

FEATURE_SETS = {
    "B1": 20,     # amino-acid frequencies
    "B2": 420,    # B1 + 400 dipeptide frequencies
    "B3": 60,     # frequencies of the first 30 residues, the last 30, and the whole fragment
}


def encode(seq):
    x = _LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
    if (x < 0).any():
        raise ValueError("non-standard residue in sequence")
    return x


def comp20(x):
    return np.bincount(x, minlength=20).astype(np.float32) / len(x)


def dipep400(x):
    if len(x) < 2:
        return np.zeros(400, dtype=np.float32)
    idx = x[:-1].astype(np.int64) * 20 + x[1:]
    return np.bincount(idx, minlength=400).astype(np.float32) / (len(x) - 1)


def termwin60(x, w=30):
    n = len(x)
    return np.concatenate([comp20(x[:min(w, n)]), comp20(x[max(0, n - w):]), comp20(x)])


def featurize_one(seq, kind):
    x = encode(seq)
    if kind == "B1":
        return comp20(x)
    if kind == "B2":
        return np.concatenate([comp20(x), dipep400(x)])
    if kind == "B3":
        return termwin60(x)
    raise ValueError(kind)


def featurize(seqs, kind):
    out = np.empty((len(seqs), FEATURE_SETS[kind]), dtype=np.float32)
    for i, s in enumerate(seqs):
        out[i] = featurize_one(s, kind)
    return out


def _fill(out, i, x):
    c20 = comp20(x)
    if "B1" in out:
        out["B1"][i] = c20
    if "B2" in out:
        out["B2"][i, :20] = c20
        out["B2"][i, 20:] = dipep400(x)
    if "B3" in out:
        out["B3"][i] = termwin60(x)


def featurize_seq_iter(seq_iter, n, kinds=("B1", "B2", "B3")):
    """Composition features for n sequences given by an iterator (used for the edited sequences)."""
    out = {k: np.zeros((n, FEATURE_SETS[k]), dtype=np.float32) for k in kinds}
    cnt = 0
    for i, s in enumerate(seq_iter):
        _fill(out, i, encode(s))
        cnt += 1
    if cnt != n:
        raise ValueError("expected %d sequences, got %d" % (n, cnt))
    return out


def featurize_variants(P, V, kinds=("B1", "B2", "B3")):
    """Composition features for every sequence variant in the table (in-context variants stay zero)."""
    from . import cuts
    nv = len(V["pid"])
    out = {k: np.zeros((nv, FEATURE_SETS[k]), dtype=np.float32) for k in kinds}
    seqs, accs = P["seq"].to_numpy(), P["acc"].to_numpy()
    skip = {cuts.CUT_ID[c] for c in cuts.CTX_CUTS}
    cut_a, par_a, n_a, pid_a = V["cut"], V["param"], V["n"], V["pid"]
    for i in range(nv):
        c = int(cut_a[i])
        if c in skip:
            continue
        p = pid_a[i]
        frag = cuts.fragment(seqs[p], accs[p], cuts.CUTS[c], par_a[i])
        if len(frag) != n_a[i]:
            raise ValueError("fragment length mismatch at variant %d" % i)
        _fill(out, i, encode(frag))
    return out

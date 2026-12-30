# Deterministic fragment generation. Nothing here depends on numpy's random generators,
# so the same protein gives the same fragment on every machine and numpy version.
import hashlib

import numpy as np

MIN_FRAG = 10
FRACS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
ABS_K = (10, 20, 30, 50, 75, 100, 150, 200, 300)
CTRL_FRACS = (0.1, 0.2, 0.3, 0.5)     # N0 / Cm controls
CTX_FRACS = (0.1, 0.2, 0.3, 0.5)      # in-context pooling regions

# full   whole protein
# N, C   first / last f x L residues
# M      centered window of f x L residues
# S      f x L residues chosen at random positions, kept in their original order
# Nk, Ck first / last k residues (absolute length)
# N0     like N but starting at residue 2 (the initiator residue is dropped)
# Cm     like C but with an M put in front
# shuf   whole protein with residues shuffled (composition kept, order destroyed)
# ctxN, ctxC  not a sequence: the full protein is run through the model, and only the
#        first / last f x L residue positions are pooled (the "context test")
CUTS = ["full", "N", "C", "M", "S", "Nk", "Ck", "N0", "Cm", "shuf", "ctxN", "ctxC"]
CUT_ID = {c: i for i, c in enumerate(CUTS)}
CTX_CUTS = ("ctxN", "ctxC")
FRAC_CUTS = ("N", "C", "M", "S")


def needs_sequence(cut_id):
    return CUTS[int(cut_id)] not in CTX_CUTS


# ---------------------------------------------------------------- deterministic hashing
_G = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)


def _key(acc, tag):
    h = hashlib.md5(("%s|%s" % (acc, tag)).encode("ascii")).digest()
    return int.from_bytes(h[:8], "little")


def _u64(key, n):
    # splitmix64 over the counters 1..n
    z = np.uint64(key) + np.arange(1, n + 1, dtype=np.uint64) * _G
    z = (z ^ (z >> np.uint64(30))) * _M1
    z = (z ^ (z >> np.uint64(27))) * _M2
    return z ^ (z >> np.uint64(31))


def _order(acc, tag, n):
    return np.argsort(_u64(_key(acc, tag), n), kind="stable")


# ---------------------------------------------------------------- lengths and specs
def frac_len(L, f):
    return min(L, max(MIN_FRAG, int(np.floor(f * L + 0.5))))


def fragment_length(L, cut, param):
    if cut in ("full", "shuf"):
        return L
    if cut in FRAC_CUTS or cut in CTX_CUTS:
        return frac_len(L, param)
    if cut in ("Nk", "Ck"):
        return int(param)
    if cut == "N0":
        return min(frac_len(L, param), L - 1)
    if cut == "Cm":
        return frac_len(L, param) + 1
    raise ValueError(cut)


def variant_specs(L):
    specs = [("full", 1.0)]
    for c in FRAC_CUTS:
        for f in FRACS:
            specs.append((c, f))
    for k in ABS_K:
        if k < L:
            specs.append(("Nk", float(k)))
            specs.append(("Ck", float(k)))
    for f in CTRL_FRACS:
        specs.append(("N0", f))
        specs.append(("Cm", f))
    specs.append(("shuf", 1.0))
    for f in CTX_FRACS:
        specs.append(("ctxN", f))
        specs.append(("ctxC", f))
    return specs


# ---------------------------------------------------------------- fragments
def fragment(seq, acc, cut, param):
    L = len(seq)
    if cut == "full":
        return seq
    if cut in FRAC_CUTS:
        n = frac_len(L, param)
        if cut == "N":
            return seq[:n]
        if cut == "C":
            return seq[L - n:]
        if cut == "M":
            a = (L - n) // 2
            return seq[a:a + n]
        keep = np.sort(_order(acc, "S|%.2f" % param, L)[:n])
        return np.frombuffer(seq.encode("ascii"), dtype=np.uint8)[keep].tobytes().decode("ascii")
    if cut in ("Nk", "Ck"):
        k = int(param)
        if k >= L:
            raise ValueError("k >= length")
        return seq[:k] if cut == "Nk" else seq[L - k:]
    if cut == "N0":
        n = min(frac_len(L, param), L - 1)
        return seq[1:1 + n]
    if cut == "Cm":
        n = frac_len(L, param)
        return "M" + seq[L - n:]
    if cut == "shuf":
        perm = _order(acc, "shuf", L)
        return np.frombuffer(seq.encode("ascii"), dtype=np.uint8)[perm].tobytes().decode("ascii")
    raise ValueError("no sequence for cut %r" % cut)


def context_region(L, cut, f):
    """Residue index range [a, b) pooled for the in-context variants."""
    n = frac_len(L, f)
    if cut == "ctxN":
        return 0, n
    if cut == "ctxC":
        return L - n, L
    raise ValueError(cut)


def build_variant_table(proteins):
    pid_l, cut_l, par_l, n_l = [], [], [], []
    for pid, L in zip(proteins["pid"].to_numpy(), proteins["L"].to_numpy()):
        L = int(L)
        for cut, par in variant_specs(L):
            pid_l.append(pid)
            cut_l.append(CUT_ID[cut])
            par_l.append(par)
            n_l.append(fragment_length(L, cut, par))
    return {
        "pid": np.asarray(pid_l, dtype=np.int32),
        "cut": np.asarray(cut_l, dtype=np.int8),
        "param": np.asarray(par_l, dtype=np.float64),
        "n": np.asarray(n_l, dtype=np.int16),
    }


def table_hash(table, accs):
    h = hashlib.sha256()
    for k in sorted(table):
        h.update(k.encode())
        h.update(np.ascontiguousarray(table[k]).tobytes())
    h.update("|".join(accs).encode())
    return h.hexdigest()


def variant_mask(V, cut, param=None):
    m = V["cut"] == CUT_ID[cut]
    if param is not None:
        m &= np.isclose(V["param"], param)
    return m


# ---------------------------------------------------------------- hide-the-clue edits
EDITS = ("del", "shuf", "gs")
HKINDS = ("sig", "r0", "r1", "r2")
MIN_REMAINING = 30


def random_block(acc, kind, L, signal_idx):
    """Start of a contiguous block of len(signal_idx) residues that avoids residue 0 and the signal."""
    w = len(signal_idx)
    starts = np.arange(1, L - w + 1)
    if len(starts) == 0:
        return None
    lo = np.searchsorted(signal_idx, starts, side="left")
    hi = np.searchsorted(signal_idx, starts + w, side="left")
    valid = starts[hi == lo]
    if len(valid) == 0:
        return None
    return int(valid[_key(acc, "hide|%s" % kind) % len(valid)])


def hide_region(acc, kind, L, signal_idx):
    if kind == "sig":
        return np.asarray(signal_idx, dtype=np.int64)
    a = random_block(acc, kind, L, signal_idx)
    if a is None:
        return None
    return np.arange(a, a + len(signal_idx), dtype=np.int64)


def apply_edit(seq, acc, region, edit, kind):
    arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8).copy()
    if edit == "del":
        mask = np.ones(len(arr), dtype=bool)
        mask[region] = False
        return arr[mask].tobytes().decode("ascii")
    if edit == "gs":
        arr[region] = np.where(np.arange(len(region)) % 2 == 0, ord("G"), ord("S")).astype(np.uint8)
        return arr.tobytes().decode("ascii")
    if edit == "shuf":
        vals = arr[region]
        for t in range(10):
            new = vals[_order(acc, "hshuf|%s|%d" % (kind, t), len(region))]
            if not np.array_equal(new, vals) or len(set(vals.tolist())) < 2:
                break
        arr[region] = new
        return arr.tobytes().decode("ascii")
    raise ValueError(edit)


def build_hide_table(proteins, signals):
    """One row per (protein, edit, kind). Proteins are dropped whole if any random block is impossible."""
    from .data import hide_group, signal_indices
    by_acc = proteins.set_index("acc")
    rows = []          # (pid, group_idx, edit_idx, kind_idx, n_variant, w)
    kept, dropped = [], []
    for acc, types, ann in zip(signals["acc"], signals["types"], signals["ann"]):
        g = hide_group(types)
        if g is None:
            continue
        idx = signal_indices(ann, g)
        L = int(by_acc.at[acc, "L"])
        if len(idx) < 3 or L - len(idx) < MIN_REMAINING:
            dropped.append((acc, g, "region_too_short_or_too_long"))
            continue
        regions = {k: hide_region(acc, k, L, idx) for k in HKINDS}
        if any(r is None for r in regions.values()):
            dropped.append((acc, g, "no_valid_random_block"))
            continue
        pid = int(by_acc.at[acc, "pid"])
        from .data import HIDE_GROUP_NAMES
        gi = HIDE_GROUP_NAMES.index(g)
        for ei, e in enumerate(EDITS):
            for ki, k in enumerate(HKINDS):
                n = L - len(idx) if e == "del" else L
                rows.append((pid, gi, ei, ki, n, len(idx)))
        kept.append((acc, g))
    arr = np.asarray(rows, dtype=np.int32).reshape(-1, 6)
    H = {"pid": arr[:, 0], "group": arr[:, 1].astype(np.int8), "edit": arr[:, 2].astype(np.int8),
         "kind": arr[:, 3].astype(np.int8), "n": arr[:, 4].astype(np.int16), "w": arr[:, 5].astype(np.int16)}
    return H, {"kept": kept, "dropped": dropped}


def hide_sequences(proteins, signals, H):
    """Generator yielding the edited sequence for every row of H, in order."""
    from .data import HIDE_GROUP_NAMES, signal_indices
    by_acc = proteins.set_index("acc")
    ann_of = dict(zip(signals["acc"], signals["ann"]))
    acc_of = proteins["acc"].to_numpy()
    seq_of = proteins["seq"].to_numpy()
    cache_pid = None
    for i in range(len(H["pid"])):
        pid = int(H["pid"][i])
        if pid != cache_pid:
            acc = acc_of[pid]
            seq = seq_of[pid]
            L = len(seq)
            g = HIDE_GROUP_NAMES[int(H["group"][i])]
            idx = signal_indices(ann_of[acc], g)
            regions = {k: hide_region(acc, k, L, idx) for k in HKINDS}
            cache_pid = pid
        e = EDITS[int(H["edit"][i])]
        k = HKINDS[int(H["kind"][i])]
        yield apply_edit(seq, acc, regions[k], e, k)

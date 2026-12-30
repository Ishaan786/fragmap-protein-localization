# Loading and filtering of the DeepLoc 2.0 SwissProt localization set and of its
# sorting-signal annotations. Pure pandas/numpy, no network access in this file.
import hashlib
import re

import numpy as np
import pandas as pd

CLASSES = [
    "Cytoplasm", "Nucleus", "Extracellular", "Cell membrane", "Mitochondrion",
    "Plastid", "Endoplasmic reticulum", "Lysosome/Vacuole", "Golgi apparatus",
    "Peroxisome",
]
K = len(CLASSES)
AA20 = "ACDEFGHIKLMNPQRSTVWY"
STD = frozenset(AA20)

MIN_LEN = 41      # keep proteins with at least 41 residues
MAX_LEN = 1000    # ESM-2 context limit is 1022 tokens; keep a safe margin

# Per-residue codes used in the signal table (checked against the 'Types' column).
SIGNAL_CODES = {1: "SP", 2: "TM", 3: "MT", 4: "CH", 5: "TH", 6: "NLS", 7: "NES", 8: "PTS"}

# Groups used by the hide-the-clue analysis: name -> (exact 'Types' strings, residue codes)
HIDE_GROUPS = {
    "SP": ({"SP"}, (1,)),
    "MT": ({"MT"}, (3,)),
    "PTS": ({"PTS"}, (8,)),
    "CHTH": ({"CH", "TH"}, (4, 5)),
    "NLS": ({"NLS"}, (6,)),
}
HIDE_GROUP_NAMES = list(HIDE_GROUPS)
PRIMARY_HIDE_GROUPS = ["SP", "MT", "PTS"]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_localization(csv_path):
    """Return (proteins, report). proteins has one row per kept protein."""
    raw = pd.read_csv(csv_path, index_col=0)
    need = ["ACC", "Kingdom", "Partition", "Sequence"] + CLASSES
    missing = [c for c in need if c not in raw.columns]
    if missing:
        raise ValueError("missing columns: %s" % missing)
    if raw["ACC"].duplicated().any():
        raise ValueError("duplicate accessions in the localization table")
    lab = raw[CLASSES].to_numpy(dtype=float)
    if not np.isin(lab, [0.0, 1.0]).all():
        raise ValueError("label columns are not 0/1")
    if not set(raw["Partition"].unique()) <= {0, 1, 2, 3, 4}:
        raise ValueError("unexpected partition values")

    seq = raw["Sequence"].astype(str)
    L = seq.str.len().to_numpy()
    nlab = lab.sum(axis=1)
    std = seq.map(lambda s: set(s) <= STD).to_numpy()
    m_single = nlab == 1
    m_len = (L >= MIN_LEN) & (L <= MAX_LEN)

    rep = {
        "rows_raw": int(len(raw)),
        "multi_label_removed": int((~m_single).sum()),
        "after_single_label": int(m_single.sum()),
        "length_removed_among_single": int((m_single & ~m_len).sum()),
        "after_length": int((m_single & m_len).sum()),
        "nonstandard_removed_among_rest": int((m_single & m_len & ~std).sum()),
    }
    keep = m_single & m_len & std
    rep["rows_kept"] = int(keep.sum())

    df = pd.DataFrame({
        "acc": raw["ACC"].to_numpy()[keep],
        "kingdom": raw["Kingdom"].to_numpy()[keep],
        "partition": raw["Partition"].to_numpy()[keep].astype(int),
        "seq": seq.to_numpy()[keep],
        "label": lab[keep].argmax(axis=1).astype(int),
    })
    df["L"] = df["seq"].str.len().astype(int)
    df = df.sort_values("acc", kind="stable").reset_index(drop=True)
    df.insert(0, "pid", np.arange(len(df), dtype=np.int64))
    rep["per_partition"] = {int(k): int(v) for k, v in df["partition"].value_counts().sort_index().items()}
    rep["per_class"] = {CLASSES[i]: int(c) for i, c in enumerate(np.bincount(df["label"], minlength=K))}
    return df, rep


def parse_annotation(s):
    """Parse a numpy-printed integer array such as '[3. 3. 0.\\n 0.]'."""
    toks = re.findall(r"-?\d+\.?\d*", s)
    return np.array([int(float(t)) for t in toks], dtype=np.int8)


def load_signals(csv_path, proteins):
    """Signal annotations for the proteins kept in `proteins`.

    Returns (signals, report). signals has columns acc, types, ann (int8 array per residue).
    Rows whose annotation length does not match the sequence are an error here: the
    length filter in load_localization (<= 1000 residues) should remove every row on
    which numpy abbreviated the printed array.
    """
    raw = pd.read_csv(csv_path)
    need = ["ACC", "Sequence", "Types", "ANNOT"]
    missing = [c for c in need if c not in raw.columns]
    if missing:
        raise ValueError("missing columns: %s" % missing)
    by_acc = proteins.set_index("acc")
    rows = []
    n_not_kept = 0
    for acc, seq, types, ann_s in zip(raw["ACC"], raw["Sequence"], raw["Types"], raw["ANNOT"]):
        if acc not in by_acc.index:
            n_not_kept += 1
            continue
        if by_acc.at[acc, "seq"] != seq:
            raise ValueError("sequence in the signal table differs from the localization table: %s" % acc)
        ann = parse_annotation(ann_s)
        if len(ann) != len(seq):
            raise ValueError("annotation length %d != sequence length %d for %s" % (len(ann), len(seq), acc))
        if ann.min() < 0 or ann.max() > 9:
            raise ValueError("unexpected annotation code for %s" % acc)
        rows.append((acc, types, ann))
    sig = pd.DataFrame(rows, columns=["acc", "types", "ann"])
    rep = {
        "rows_raw": int(len(raw)),
        "rows_not_in_kept_set": int(n_not_kept),
        "rows_used": int(len(sig)),
        "types": {str(k): int(v) for k, v in sig["types"].value_counts().items()},
    }
    return sig, rep


def hide_group(types):
    for g, (tset, _codes) in HIDE_GROUPS.items():
        if types in tset:
            return g
    return None


def signal_indices(ann, group):
    """0-based residue indices of the annotated signal for `group`, never including residue 0."""
    codes = HIDE_GROUPS[group][1]
    idx = np.flatnonzero(np.isin(ann, codes))
    return idx[idx > 0]

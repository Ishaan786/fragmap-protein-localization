# Embedding extraction: chunked, resumable, with self-tests.
#
# STATUS OF THIS FILE: the Hugging Face path (HFEncoder) has NOT been run where it was written, because ESM-2
# cannot be run in that environment. The logic around it (chunking, de-duplication, in-context pooling,
# resume, assembly, checks) was tested with StandInEncoder, which has the same interface but is not a protein model.
# Run `selftest(...)` on the GPU machine first: it fails loudly if the real model misbehaves.
import os
import re
import time

import numpy as np

from . import cuts

MODELS = {
    "8M": ("facebook/esm2_t6_8M_UR50D", 320),
    "35M": ("facebook/esm2_t12_35M_UR50D", 480),
    "150M": ("facebook/esm2_t30_150M_UR50D", 640),
    "650M": ("facebook/esm2_t33_650M_UR50D", 1280),
}
FULL = cuts.CUT_ID["full"]
CTX_IDS = [cuts.CUT_ID[c] for c in cuts.CTX_CUTS]
MAX_RESIDUES = 1000          # ESM-2 accepts 1022 residues; the data are filtered to 1000


# ------------------------------------------------------------------ encoders
class HFEncoder:
    """ESM-2 through Hugging Face transformers. Mean pooling over residue positions of the last layer
    (special tokens and padding excluded). Not run in the chat where it was written."""

    def __init__(self, hf_name, device=None, fp16=True, max_tokens=16384):
        import torch
        from transformers import AutoTokenizer, EsmModel
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(hf_name)
        self.tok.padding_side = "right"      # the pooling below assumes <cls> at position 0 and residues at 1..L
        self.model = EsmModel.from_pretrained(hf_name).to(self.device).eval()
        self.fp16 = bool(fp16) and self.device == "cuda"
        self.dim = int(self.model.config.hidden_size)
        self.max_tokens = int(max_tokens)
        self.hf_name = hf_name

    def _forward(self, batch):
        torch = self.torch
        enc = self.tok(batch, return_tensors="pt", padding=True)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            if self.fp16:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    h = self.model(**enc).last_hidden_state
            else:
                h = self.model(**enc).last_hidden_state
        return h.float()

    def pooled(self, seqs, regions=None):
        """Returns (mean [n, d] float32, reg) where reg[i] is None or an array [R, d] with the mean over each
        residue range (a, b) of regions[i] (0-based, b exclusive), taken from the same forward pass."""
        torch = self.torch
        n = len(seqs)
        lens = np.array([len(s) for s in seqs])
        if n and lens.max() > MAX_RESIDUES:
            raise ValueError("sequence longer than %d residues" % MAX_RESIDUES)
        order = np.argsort(-lens, kind="stable")
        mean = np.zeros((n, self.dim), dtype=np.float32)
        reg = [None] * n
        i = 0
        while i < n:
            bs = max(1, self.max_tokens // (int(lens[order[i]]) + 2))
            idx = order[i:i + bs]
            h = self._forward([seqs[j] for j in idx])                 # B x T x d, T = longest + 2
            T = h.shape[1]
            pos = torch.arange(T, device=h.device)[None, :]
            Ls = torch.as_tensor(lens[idx], device=h.device)[:, None]
            m = ((pos >= 1) & (pos <= Ls)).unsqueeze(-1).float()      # positions 1..L are residues
            mean[idx] = ((h * m).sum(1) / Ls).cpu().numpy()
            if regions is not None:
                for b, j in enumerate(idx):
                    if regions[j]:
                        reg[j] = np.stack([h[b, a + 1:e + 1].mean(0).cpu().numpy() for a, e in regions[j]])
            i += bs
        return mean, reg

    def check_tokenization(self, seqs):
        """Each sequence must become <cls> + one token per residue + <eos>."""
        for s in seqs:
            ids = self.tok(s)["input_ids"]
            if len(ids) != len(s) + 2 or ids[0] != self.tok.cls_token_id or ids[-1] != self.tok.eos_token_id:
                raise AssertionError("unexpected tokenization for a %d-residue sequence" % len(s))


class StandInEncoder:
    """NOT a protein model. A deterministic stand-in with the same interface, used only to test the plumbing:
    each residue gets a fixed random vector plus terms that depend on the residues before and after it (so that a
    fragment embedded alone differs from the same stretch embedded inside the protein, like a real model)."""

    def __init__(self, dim=32, seed=0):
        from .features import AA20
        rng = np.random.default_rng(seed)
        self.dim = dim
        self.table = rng.normal(size=(20, dim)).astype(np.float32)
        self.lut = np.full(256, -1, dtype=np.int64)
        for i, a in enumerate(AA20):
            self.lut[ord(a)] = i
        self.calls = 0
        self.n_seqs = 0

    def _hidden(self, s):
        x = self.lut[np.frombuffer(s.encode("ascii"), dtype=np.uint8)]
        e = self.table[x]
        cnt = np.arange(1, len(x) + 1)[:, None]
        fwd = np.cumsum(e, axis=0) / cnt                          # mean of the residues up to here
        bwd = (np.cumsum(e[::-1], axis=0) / cnt)[::-1]            # mean of the residues from here on
        pos = np.sin(np.arange(len(x))[:, None] * 0.05 + np.arange(self.dim)[None, :])
        return (e + 0.5 * fwd + 0.5 * bwd + 0.1 * pos).astype(np.float32)

    def pooled(self, seqs, regions=None):
        self.calls += 1
        self.n_seqs += len(seqs)
        mean = np.zeros((len(seqs), self.dim), dtype=np.float32)
        reg = [None] * len(seqs)
        for i, s in enumerate(seqs):
            h = self._hidden(s)
            mean[i] = h.mean(axis=0)
            if regions is not None and regions[i]:
                reg[i] = np.stack([h[a:e].mean(axis=0) for a, e in regions[i]])
        return mean, reg


# ------------------------------------------------------------------ what each stage embeds
def protein_starts(V, n_proteins):
    return np.searchsorted(V["pid"], np.arange(n_proteins + 1))


def chunk_bounds(n_proteins, chunk=500):
    return [(a, min(a + chunk, n_proteins)) for a in range(0, n_proteins, chunk)]


CHUNK_RE = re.compile(r"^(?P<tag>[^_]+)_(?P<stage>full|frag)_(?P<n>\d{3})\.npz$")


def chunk_files(outdir, tag, stage=None):
    """Chunk files of one model, sorted. Only exact names `{tag}_{full|frag}_NNN.npz` count, so a half-written
    `*.tmp.npz` left behind by a disconnect is never picked up."""
    out = []
    for f in sorted(os.listdir(outdir)):
        m = CHUNK_RE.match(f)
        if m and m.group("tag") == tag and (stage is None or m.group("stage") == stage):
            out.append(os.path.join(outdir, f))
    return out


def clean_tmp(outdir):
    """Remove half-written temporary files left by an interrupted run. Returns how many were removed."""
    n = 0
    if os.path.isdir(outdir):
        for f in os.listdir(outdir):
            if f.endswith(".tmp.npz"):
                os.remove(os.path.join(outdir, f))
                n += 1
    return n


def _atomic_save(path, **arrays):
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _loadable(path):
    try:
        with np.load(path) as z:
            return "vid" in z and "emb" in z and len(z["vid"]) == len(z["emb"])
    except Exception:
        return False


def stage_full(enc, P, V, start, a, b):
    """Full-length proteins a..b-1 plus their eight in-context variants (pooled from the same forward pass)."""
    seqs, regions, vids_full, vids_ctx = [], [], [], []
    for pid in range(a, b):
        rows = np.arange(start[pid], start[pid + 1])
        vf = rows[V["cut"][rows] == FULL]
        vc = rows[np.isin(V["cut"][rows], CTX_IDS)]
        if len(vf) != 1:
            raise ValueError("protein %d has %d full-length variants" % (pid, len(vf)))
        s = P["seq"].iat[pid]
        seqs.append(s)
        regions.append([cuts.context_region(len(s), cuts.CUTS[int(V["cut"][v])], V["param"][v]) for v in vc])
        vids_full.append(int(vf[0]))
        vids_ctx.append(vc)
    mean, reg = enc.pooled(seqs, regions)
    vid, emb = [], []
    for i in range(len(seqs)):
        vid.append(vids_full[i]); emb.append(mean[i])
        for v, r in zip(vids_ctx[i], reg[i]):
            vid.append(int(v)); emb.append(r)
    return np.array(vid, dtype=np.int64), np.stack(emb).astype(np.float16), int(sum(len(s) + 2 for s in seqs))


def stage_frag(enc, P, V, start, a, b):
    """Every other sequence variant of proteins a..b-1. Identical sequences are embedded once."""
    uniq, where, vids = {}, [], []
    seqs = P["seq"].to_numpy()
    accs = P["acc"].to_numpy()
    skip = set(CTX_IDS) | {FULL}
    for pid in range(a, b):
        for v in range(start[pid], start[pid + 1]):
            c = int(V["cut"][v])
            if c in skip:
                continue
            frag = cuts.fragment(seqs[pid], accs[pid], cuts.CUTS[c], V["param"][v])
            if len(frag) != V["n"][v]:
                raise ValueError("fragment length mismatch at variant %d" % v)
            vids.append(v)
            where.append(uniq.setdefault(frag, len(uniq)))
    seq_list = list(uniq)
    mean, _ = enc.pooled(seq_list)
    emb = mean[np.array(where, dtype=np.int64)]
    return np.array(vids, dtype=np.int64), emb.astype(np.float16), int(sum(len(s) + 2 for s in seq_list))


def run_extraction(enc, tag, P, V, outdir, chunk=500, hide_seqs=None, log=print):
    """Resumable: a chunk whose file exists and loads is skipped. Files: {tag}_full_NNN.npz, {tag}_frag_NNN.npz,
    {tag}_hide.npz. Returns the list of files."""
    os.makedirs(outdir, exist_ok=True)
    n = len(P)
    start = protein_starts(V, n)
    bounds = chunk_bounds(n, chunk)
    files = []
    t_all = time.time()
    for stage, fn in (("full", stage_full), ("frag", stage_frag)):
        for ci, (a, b) in enumerate(bounds):
            path = os.path.join(outdir, "%s_%s_%03d.npz" % (tag, stage, ci))
            files.append(path)
            if os.path.exists(path) and _loadable(path):
                continue
            t0 = time.time()
            vid, emb, ntok = fn(enc, P, V, start, a, b)
            if not np.isfinite(emb.astype(np.float32)).all():
                raise FloatingPointError("non-finite embedding in %s chunk %d" % (stage, ci))
            _atomic_save(path, vid=vid, emb=emb)
            dt = time.time() - t0
            log("%s %s chunk %d/%d: %d variants, %.1fM tokens, %.0f s (%.0f tokens/s); elapsed %.0f min"
                % (tag, stage, ci + 1, len(bounds), len(vid), ntok / 1e6, dt, ntok / max(dt, 1e-9), (time.time() - t_all) / 60))
    if hide_seqs is not None:
        path = os.path.join(outdir, "%s_hide.npz" % tag)
        files.append(path)
        if not (os.path.exists(path) and _loadable(path)):
            seqs = list(hide_seqs())
            mean, _ = enc.pooled(seqs)
            _atomic_save(path, vid=np.arange(len(seqs), dtype=np.int64), emb=mean.astype(np.float16))
            log("%s hide-the-clue sequences: %d embedded" % (tag, len(seqs)))
    return files


def assemble(outdir, tag, V, dim, n_hide=None, xdir=None):
    """Collect the chunk files in `outdir` into X (nv x dim, float16 memmap on disk in `xdir`, default `outdir`),
    checking that every variant is covered exactly once and that nothing is NaN or infinite.
    Returns (path_X, path_XH or None). On Colab give `xdir` a folder on the local disk: memory-mapping a file
    on Google Drive is slow and unreliable."""
    xdir = xdir or outdir
    os.makedirs(xdir, exist_ok=True)
    nv = len(V["pid"])
    px = os.path.join(xdir, "X_%s.npy" % tag)
    X = np.lib.format.open_memmap(px, mode="w+", dtype=np.float16, shape=(nv, dim))
    seen = np.zeros(nv, dtype=np.int8)
    for path in chunk_files(outdir, tag):
        f = os.path.basename(path)
        with np.load(path) as z:
            vid, emb = z["vid"], z["emb"]
        if emb.shape[1] != dim:
            raise ValueError("%s has dimension %d, expected %d" % (f, emb.shape[1], dim))
        seen[vid] += 1
        X[vid] = emb
    if not (seen == 1).all():
        raise ValueError("variants covered %s times (expected exactly once): %d missing, %d duplicated"
                         % ("0 or 2+", int((seen == 0).sum()), int((seen > 1).sum())))
    for a in range(0, nv, 200000):
        blk = np.asarray(X[a:a + 200000], dtype=np.float32)
        if not np.isfinite(blk).all():
            raise FloatingPointError("non-finite value in the assembled matrix")
    X.flush()
    pxh = None
    ph = os.path.join(outdir, "%s_hide.npz" % tag)
    if n_hide is not None and os.path.exists(ph):
        with np.load(ph) as z:
            if len(z["emb"]) != n_hide:
                raise ValueError("hide-the-clue embeddings: %d rows, expected %d" % (len(z["emb"]), n_hide))
            pxh = os.path.join(xdir, "XH_%s.npy" % tag)
            np.save(pxh, z["emb"])
    return px, pxh


# ------------------------------------------------------------------ self-tests for the GPU machine
def selftest(enc, P, V, n=8, log=print, hf=True):
    """Cheap checks that must pass before an expensive extraction. Raises AssertionError on failure."""
    def cos(a, b):
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        return float((a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)))
    seqs = [P["seq"].iat[i] for i in np.linspace(0, len(P) - 1, n).astype(int)]
    if hf and hasattr(enc, "check_tokenization"):
        enc.check_tokenization(seqs)
        log("ok  tokenization is <cls> + residues + <eos>")
    m1, _ = enc.pooled(seqs)
    m2, _ = enc.pooled(seqs)
    assert max(cos(a, b) for a, b in zip(m1, m2)) > 0.9999 and min(cos(a, b) for a, b in zip(m1, m2)) > 0.9999, "not deterministic"
    log("ok  same input, same output")
    solo = np.stack([enc.pooled([s])[0][0] for s in seqs])
    worst = min(cos(a, b) for a, b in zip(solo, m1))
    assert worst > 0.999, "batching changes the embedding (worst cosine %.5f)" % worst
    log("ok  batch size does not change the embedding (worst cosine %.5f)" % worst)
    s = max(seqs, key=len)
    L = len(s)
    h = L // 2
    mean, reg = enc.pooled([s], [[(0, L), (0, h), (h, L)]])
    c_full = cos(reg[0][0], mean[0])
    assert c_full > 0.99999, "pooling over the whole range differs from the mean pooling (%.6f)" % c_full
    recon = (h * reg[0][1] + (L - h) * reg[0][2]) / L
    assert cos(recon, mean[0]) > 0.99999, "two halves do not add up to the whole"
    log("ok  in-context pooling over ranges is consistent with the whole-protein mean")
    if getattr(enc, "fp16", False):
        enc.fp16 = False
        m32, _ = enc.pooled(seqs)
        enc.fp16 = True
        worst = min(cos(a, b) for a, b in zip(m32, m1))
        assert worst > 0.999, "half precision differs from full precision (worst cosine %.5f)" % worst
        log("ok  half precision matches full precision (worst cosine %.5f)" % worst)
    return True

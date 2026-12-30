# One call per ESM-2 size: self-test, extraction (resumable), canary, heads, curves, add-ons, small result files.
# NOT RUN where it was written (no GPU, no tested way to run ESM-2 there); the parts that do not touch the model
# are covered by the tests with the stand-in encoder. Run it on a GPU machine such as a Colab T4.
import os
import platform
import time

import numpy as np

from . import analysis, cuts, embed_esm, pipeline
from .data import K


def full_matrix(outdir, tag, ctx, dim):
    """Full-length embeddings (n_proteins x dim, float32) from the stage-1 chunk files."""
    Xf = np.full((len(ctx.y), dim), np.nan, dtype=np.float32)
    for f in embed_esm.chunk_files(outdir, tag, "full"):
        with np.load(f) as z:
            vid, emb = z["vid"], z["emb"]
        m = ctx.V["cut"][vid] == embed_esm.FULL
        Xf[ctx.V["pid"][vid[m]]] = emb[m].astype(np.float32)
    if np.isnan(Xf).any():
        raise ValueError("full-length embeddings are missing for some proteins")
    return Xf


def canary(ctx, outdir, tag, dim, floor_f1, log=print):
    """ESM-2 embeddings of whole proteins must beat the best counting baseline, or something is wrong
    (tokenization, pooling, wrong model). Returns (f1, acc, passed)."""
    Xf = full_matrix(outdir, tag, ctx, dim)
    f1, acc = analysis.cv_full_only(ctx, Xf)
    ok = f1 > floor_f1
    log("canary %s: full-length macro-F1 %.3f (accuracy %.3f) vs best counting baseline %.3f -> %s"
        % (tag, f1, acc, floor_f1, "PASS" if ok else "FAIL"))
    return f1, acc, ok


def run_model(tag, P, S, V, H, ctx, W, outdir, resdir, floor_f1, chunk=500, do_fix=False,
              allow_canary_failure=False, enc=None, log=print, workdir=None, fp16=True):
    """Everything for one model size. Returns the path of the result folder.
    `outdir` holds the resumable chunk files (Google Drive on Colab); `workdir` (default `outdir`) holds the assembled
    matrix, which is memory-mapped and so belongs on a local disk. `fp16`: half-precision autocast on a GPU.
    `enc` is only given by the rehearsal with the stand-in encoder; real runs build the Hugging Face encoder."""
    ctx = ctx.with_context_features()     # the in-context pieces have ESM-2 vectors too (needed for the context test, H9)
    os.makedirs(resdir, exist_ok=True)
    os.makedirs(outdir, exist_ok=True)
    workdir = workdir or outdir
    removed = embed_esm.clean_tmp(outdir)
    t_start = time.time()
    env = {"tag": tag, "python": platform.python_version()}
    if removed:
        log("removed %d half-written temporary file(s) from an interrupted run" % removed)
    if enc is None:
        hf_name, dim = embed_esm.MODELS[tag]
        enc = embed_esm.HFEncoder(hf_name, fp16=fp16)
        if enc.dim != dim:
            raise ValueError("model reports dimension %d, expected %d" % (enc.dim, dim))
        env.update({"hf_name": hf_name, "device": getattr(enc, "device", None), "fp16_autocast": getattr(enc, "fp16", None)})
        try:
            import torch
            import transformers
            env.update({"torch": torch.__version__, "transformers": transformers.__version__,
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
        except ImportError:
            pass
        hf = hasattr(enc, "check_tokenization")
    else:
        dim, hf = enc.dim, False
        env["encoder"] = type(enc).__name__
    log("environment: %s" % env)
    embed_esm.selftest(enc, P, V, log=log, hf=hf)

    hide_fn = lambda: cuts.hide_sequences(P, S, H)       # noqa: E731
    # stage 1: whole proteins (+ in-context variants), then the canary, before the long stage
    start = embed_esm.protein_starts(V, len(P))
    for ci, (a, b) in enumerate(embed_esm.chunk_bounds(len(P), chunk)):
        path = os.path.join(outdir, "%s_full_%03d.npz" % (tag, ci))
        if os.path.exists(path) and embed_esm._loadable(path):
            continue
        vid, emb, ntok = embed_esm.stage_full(enc, P, V, start, a, b)
        embed_esm._atomic_save(path, vid=vid, emb=emb)
        log("%s full chunk %d: %d rows, %.1fM tokens" % (tag, ci + 1, len(vid), ntok / 1e6))
    f1c, accc, passed = canary(ctx, outdir, tag, dim, floor_f1, log=log)
    env.update({"canary_f1": f1c, "canary_acc": accc, "canary_floor": floor_f1, "canary_passed": bool(passed)})
    if not passed and not allow_canary_failure:
        raise RuntimeError("canary failed: embeddings of whole proteins do not beat the counting baseline. "
                           "Stop and look at the tokenization and pooling before spending hours; set "
                           "allow_canary_failure=True to continue anyway and report it.")

    # stage 2: every other fragment, then the edited sequences
    embed_esm.run_extraction(enc, tag, P, V, outdir, chunk=chunk, hide_seqs=hide_fn, log=log)
    px, pxh = embed_esm.assemble(outdir, tag, V, dim, n_hide=len(H["pid"]), xdir=workdir)
    del enc
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    X = np.load(px, mmap_mode="r")
    XH = np.load(pxh)
    t_ext = time.time() - t_start
    log("extraction finished in %.0f min" % (t_ext / 60))

    # heads, curves, add-ons
    res = analysis.cv_full_trained(ctx, X, XH, log=log)
    ev = pipeline.evaluate(ctx, W, res["proba"], res["probaH"], name=tag)
    pipeline.save_eval(resdir, ev)
    add = pipeline.run_addons(ctx, W, X, res, ev, tag, resdir, S, do_fix=do_fix, log=log)
    env.update({"seconds_extraction": t_ext, "seconds_total": time.time() - t_start})
    pipeline.dump_json(os.path.join(resdir, "run_info_%s.json" % tag),
                       {"env": env, "heads": pipeline.head_info(res), "addons": add,
                        "table_hash": cuts.table_hash(V, P["acc"].tolist())})
    return resdir

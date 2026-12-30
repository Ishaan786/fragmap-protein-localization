# Full-scale rehearsal of the ESM-2 pipeline with the STAND-IN encoder (NOT a protein model).
#
# Purpose: find plumbing bugs (chunking, resume, assembly, canary, classifiers, add-ons, file writing, memory) on
# all 1.35 million fragments BEFORE spending GPU hours. Its numbers have no scientific meaning and must never be
# reported as results. Run: python rehearse.py <loc_csv> <sig_csv> <work_dir>
import json
import os
import resource
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from fragmap import cuts, embed_esm, esm_run, pipeline  # noqa: E402

# tag -> (stand-in dimension, run the simple-fix comparison?)
PLAN = {"8M": (16, False), "35M": (24, True), "150M": (32, False)}
FLOOR = 0.362


def maxrss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def main(loc_csv, sig_csv, base, plan=PLAN, chunk=500):
    os.makedirs(base, exist_ok=True)
    logf = open(os.path.join(base, "rehearsal_log.txt"), "a")

    def log(*a):
        msg = " ".join(str(x) for x in a)
        logf.write(time.strftime("%H:%M:%S ") + msg + "\n")
        logf.flush()
        print(msg, flush=True)

    t0 = time.time()
    P, S, V, H, info = pipeline.build_data(loc_csv, sig_csv, check=True)
    ctx, W = pipeline.make_ctx(P, V, H)
    log("data built and fingerprints checked in %.0f s | proteins %d | variants %d | edited sequences %d"
        % (time.time() - t0, len(P), len(V["pid"]), len(H["pid"])))
    out, res, work = (os.path.join(base, d) for d in ("chunks", "results", "work"))
    summary = {}
    for tag, (dim, do_fix) in plan.items():
        resdir = os.path.join(res, tag)
        if os.path.exists(os.path.join(resdir, "run_info_%s.json" % tag)):
            log("rehearsal model %s already finished, skipping" % tag)
            continue
        log("=== rehearsal model %s (stand-in, dim %d, simple-fix %s) ===" % (tag, dim, do_fix))
        t1 = time.time()
        enc = embed_esm.StandInEncoder(dim=dim, seed=len(tag))
        # first call: the canary is expected to FAIL for a stand-in (it is not a protein model); that tests the stop
        try:
            esm_run.run_model(tag, P, S, V, H, ctx, W, out, resdir, FLOOR, chunk=chunk, do_fix=do_fix,
                              allow_canary_failure=False, enc=enc, log=log, workdir=work)
            log("canary unexpectedly passed; run finished in one call")
        except RuntimeError as e:
            if "canary failed" not in str(e):
                raise
            log("EXPECTED stop: %s" % str(e)[:90])
            # second call: whole-protein chunk files already exist (tests resume across calls)
            enc = embed_esm.StandInEncoder(dim=dim, seed=len(tag))
            esm_run.run_model(tag, P, S, V, H, ctx, W, out, resdir, FLOOR, chunk=chunk, do_fix=do_fix,
                              allow_canary_failure=True, enc=enc, log=log, workdir=work)
        summary[tag] = {"minutes": round((time.time() - t1) / 60, 1), "maxrss_gb": round(maxrss_gb(), 2)}
        log("model %s finished: %s" % (tag, summary[tag]))
    # at-scale spot check of the assembled matrices against direct embeddings of the very same sequences
    rng = np.random.default_rng(1)
    for tag, (dim, _) in plan.items():
        X = np.load(os.path.join(work, "X_%s.npy" % tag), mmap_mode="r")
        enc = embed_esm.StandInEncoder(dim=dim, seed=len(tag))
        skip_ids = {cuts.CUT_ID["full"]} | set(embed_esm.CTX_IDS)
        cand = np.flatnonzero(~np.isin(V["cut"], list(skip_ids)))
        bad, n = 0, 0
        for v in rng.choice(cand, 400, replace=False):
            p = int(V["pid"][v])
            fr = cuts.fragment(P["seq"].iat[p], P["acc"].iat[p], cuts.CUTS[int(V["cut"][v])], V["param"][v])
            e = enc.pooled([fr])[0][0]
            n += 1
            bad += not np.allclose(X[v].astype(np.float32), e, atol=2e-2, rtol=2e-2)
        ctx_rows = rng.choice(np.flatnonzero(np.isin(V["cut"], embed_esm.CTX_IDS)), 200, replace=False)
        for v in ctx_rows:
            p = int(V["pid"][v])
            s = P["seq"].iat[p]
            a, b = cuts.context_region(len(s), cuts.CUTS[int(V["cut"][v])], V["param"][v])
            e = enc._hidden(s)[a:b].mean(axis=0)
            n += 1
            bad += not np.allclose(X[v].astype(np.float32), e, atol=2e-2, rtol=2e-2)
        full_rows = rng.choice(np.flatnonzero(V["cut"] == cuts.CUT_ID["full"]), 100, replace=False)
        for v in full_rows:
            e = enc.pooled([P["seq"].iat[int(V["pid"][v])]])[0][0]
            n += 1
            bad += not np.allclose(X[v].astype(np.float32), e, atol=2e-2, rtol=2e-2)
        log("spot check %s: %d sampled rows, %d mismatches" % (tag, n, bad))
        summary[tag]["spot_rows"], summary[tag]["spot_mismatch"] = n, bad
    # resume at scale: remove two fragment chunk files, only those may be recomputed
    tag = list(plan)[0]
    dim = plan[tag][0]
    for ci in (3, 20):
        os.remove(os.path.join(out, "%s_frag_%03d.npz" % (tag, ci)))
    enc = embed_esm.StandInEncoder(dim=dim, seed=len(tag))
    embed_esm.run_extraction(enc, tag, P, V, out, chunk=chunk, hide_seqs=lambda: cuts.hide_sequences(P, S, H), log=lambda *a: None)
    log("resume check: %d of 2 removed chunks recomputed (pooled calls: %d)" % (enc.calls, enc.calls))
    summary["resume_calls_after_removing_2_chunks"] = enc.calls
    summary["total_minutes"] = round((time.time() - t0) / 60, 1)
    summary["maxrss_gb"] = round(maxrss_gb(), 2)
    with open(os.path.join(base, "rehearsal_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    log("REHEARSAL DONE: %s" % json.dumps(summary))
    return summary


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])

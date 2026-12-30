# Runs ONE ESM-2 size (default 150M) on a GPU machine without Colab or Google Drive.
# It does the same steps as the Colab notebook: data check, unit tests, self-tests, whole proteins, canary,
# all fragments, classifiers and add-ons. Finished chunk files are kept in --out, so if the job stops you can
# start the same command again and it resumes.
#
# Used once, for ESM-2 150M, on a college server (Tesla V100-SXM3-32GB); see SERVER_RUN.md for the steps that worked.
# The model code inside the `fragmap` package is the same code the 8M and 35M runs used on Colab (compared file by
# file with the notebook); only this launcher differs.
#
# Example (one free GPU, inside tmux):
#   CUDA_VISIBLE_DEVICES=2 python run_server.py --tag 150M
import argparse
import hashlib
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))

BEST_BASELINE_FULL_F1 = 0.362      # best counting baseline (B3) at full length; ESM-2 must beat it (canary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="150M", choices=["8M", "35M", "150M", "650M"])
    ap.add_argument("--out", default=os.path.expanduser("~/fragmap_out"), help="chunk files and results (needs a few GB)")
    ap.add_argument("--work", default=None, help="local scratch for the assembled matrix (default: <out>/work)")
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--no-fp16", action="store_true", help="full precision (slower); use if the self-test complains")
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args()

    out = os.path.abspath(a.out)
    work = os.path.abspath(a.work or os.path.join(out, "work"))
    res = os.path.join(out, "results")
    for d in (out, work, res):
        os.makedirs(d, exist_ok=True)
    log_path = os.path.join(res, "run_log.txt")

    def log(*x):
        msg = " ".join(str(v) for v in x)
        print(msg, flush=True)
        with open(log_path, "a") as f:
            f.write(time.strftime("%H:%M:%S ") + msg + "\n")

    import torch
    log("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda available:", torch.cuda.is_available(),
        "| visible GPUs:", torch.cuda.device_count(), "| CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))
    if not torch.cuda.is_available():
        raise SystemExit("No GPU visible to PyTorch. Check the torch install and CUDA_VISIBLE_DEVICES.")
    log("using GPU:", torch.cuda.get_device_name(0), "| compute capability", torch.cuda.get_device_capability(0))
    try:   # a PyTorch build for the wrong CUDA generation passes is_available() but fails on the first real kernel
        x = torch.randn(256, 256, device="cuda", dtype=torch.float16)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            y = (x @ x).float().sum().item()
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        log("GPU kernel test passed | free memory %.1f GB of %.1f GB" % (free / 1e9, total / 1e9))
        if free < 8e9:
            raise SystemExit("Less than 8 GB free on this GPU. Pick another one with CUDA_VISIBLE_DEVICES.")
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit("GPU kernel test FAILED: %s\nA Tesla V100 (compute capability 7.0) needs a PyTorch build "
                         "made with CUDA 12.x, not the default CUDA 13 build. Reinstall with:\n"
                         "  pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126" % e)

    hyp = hashlib.sha256(open(os.path.join(HERE, "HYPOTHESES.md"), "rb").read()).hexdigest()
    log("HYPOTHESES.md sha256", hyp)
    if not hyp.startswith("6500a50a"):
        raise SystemExit("HYPOTHESES.md is not the committed version (sha256 should start with 6500a50a).")

    from fragmap import esm_run, pipeline
    data = os.path.join(HERE, "data")
    P, S, V, H, info = pipeline.build_data(os.path.join(data, "deeploc_multisub_5_partitions_unique.csv"),
                                           os.path.join(data, "deeploc_sorting_signals.csv"), check=True)
    ctx, W = pipeline.make_ctx(P, V, H)
    log("proteins:", len(P), "| fragment variants:", len(V["pid"]), "| edited sequences:", len(H["pid"]),
        "| fingerprints match the design")

    if not a.skip_tests:
        import test_core
        import test_embed
        test_embed.run_all()
        test_core.run_all()

    tag = a.tag
    if os.path.exists(os.path.join(res, tag, "run_info_%s.json" % tag)):
        log("model %s already finished, nothing to do" % tag)
    else:
        log("=== ESM-2 %s ===" % tag)
        esm_run.run_model(tag, P, S, V, H, ctx, W, out, os.path.join(res, tag), BEST_BASELINE_FULL_F1,
                          chunk=a.chunk, do_fix=(tag == "35M"), log=log, workdir=work, fp16=not a.no_fp16)
    zip_path = shutil.make_archive(os.path.join(out, "fragmap_results_" + tag), "zip", res, tag)
    shutil.copy(log_path, os.path.join(out, "run_log.txt"))
    log("DONE. Send these two files back: %s (%.1f MB) and %s" % (zip_path, os.path.getsize(zip_path) / 1e6,
                                                                os.path.join(out, "run_log.txt")))


if __name__ == "__main__":
    main()

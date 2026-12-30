# Builds the single-file Colab notebook from the tested source files. Run: python make_notebook.py <out.ipynb> <best_baseline_f1>
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODULES = ["__init__", "data", "cuts", "features", "metrics", "heads", "conformal", "analysis", "addons",
           "pipeline", "embed_esm", "esm_run", "final_analysis"]
TESTS = ["test_core", "test_embed"]


def lines(text):
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": lines(text.strip("\n"))}


def code(text, title=None):
    meta = {}
    if title:
        meta["cellView"] = "form"
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [], "source": lines(text.strip("\n"))}


def writefile(path, body):
    return code("%%writefile " + path + "\n" + body.rstrip("\n") + "\n")


def build(best_f1, hyp_sha):
    cells = []
    cells.append(md("""
# Fragment information map: ESM-2 extraction and analysis (Colab)

This notebook runs the part of the project that needs a GPU: it embeds every protein fragment with ESM-2 (8M, 35M and 150M parameters), then trains the small classifiers and runs all the add-on analyses. Everything else (data preparation, fragment generation, the counting baselines, the statistics) is ordinary code that was already run and tested.

**Status of this notebook:** the Hugging Face / GPU lines (class `HFEncoder`) were written without being able to run ESM-2, so they have not been run by the author. Everything around them was tested with a stand-in encoder. The notebook therefore starts with cheap self-tests and a canary check that stop the run early if something is wrong.

**What you do**
1. `Runtime > Change runtime type > T4 GPU`.
2. Run the cells from top to bottom (`Runtime > Run all` is fine). The long cell is in Step 5. Step 1 asks permission to use your Google Drive; it only writes into a folder called `fragmap_out`. Keep the browser tab open while it runs.
3. If Colab disconnects, reconnect and run everything again from the top. Finished chunks are kept (on Google Drive if `USE_DRIVE = True`) and are skipped.
4. At the end, download the zip files from Step 6 and upload them to the chat.

**Rough time on a T4 (estimates, not measurements):** each model embeds roughly 210 million tokens (counted from the real sequences). I expect about 10-25 min for 8M, 30-60 min for 35M and 1.5-3.5 h for 150M, plus 10-30 min per model for the classifiers: about 3-6 hours in all, mostly unattended. A free Colab account can stop sooner because of its usage limits; run the notebook again later and it resumes where it stopped.

**Space (arithmetic from the number of fragments, not measured):** the chunk files are half-precision numbers, 1,349,000 fragments x vector length x 2 bytes: about 0.9 GB for 8M, 1.3 GB for 35M and 1.8 GB for 150M, about 4 GB on Google Drive in all (a free Google account has 15 GB). While a model is processed, one assembled copy of its matrix of the same size also sits on Colab's temporary local disk.

**Pre-registration:** `HYPOTHESES.md` (written before any model result; sha256 starts with `%s`) is saved next to the code. Commit it to git before you run this if you want the timestamp to count as evidence.
""" % hyp_sha[:8]))
    cells.append(md("## Step 0: settings"))
    cells.append(code("""
MODELS = ["8M", "35M", "150M"]    # add "650M" only if you have many spare hours (about 4x slower than 150M)
USE_DRIVE = True                  # keep chunk files on Google Drive so a disconnect does not lose hours
CHUNK = 500                       # proteins per chunk file
FIX_MODELS = ["35M"]              # the pre-registered simple-fix test uses the 35M model
FP16 = True                       # half-precision on the GPU (about 4x faster on a T4). If the self-test says
                                  # "half precision differs from full precision", set False and run again (slower).
BEST_BASELINE_FULL_F1 = %.3f      # best counting baseline (B3) at full length; ESM-2 must beat it (canary)
""" % best_f1))
    cells.append(md("## Step 1: GPU, packages, storage"))
    cells.append(code("""
import subprocess, sys, os
out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
print(out.stdout.strip() or "NO GPU FOUND: use Runtime > Change runtime type > T4 GPU")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers", "scikit-learn", "pandas"], check=True)
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = "/content/drive/MyDrive/fragmap_out"
else:
    OUT = "/content/fragmap_out"
RES = os.path.join(OUT, "results")
WORK = "/content/work"             # local disk: the assembled matrices are memory-mapped, which is bad on Drive
os.makedirs(RES, exist_ok=True)
os.makedirs(WORK, exist_ok=True)
print("chunk files and results go to", OUT, "| big temporary matrices go to", WORK)
"""))
    cells.append(md("## Step 2: the code (do not edit)\nThe next cells only write the project's Python files to disk."))
    cells.append(code("""
import os
os.makedirs("/content/fragmap_pkg/fragmap", exist_ok=True)
os.makedirs("/content/fragmap_pkg/tests", exist_ok=True)
"""))
    for m in MODULES:
        with open(os.path.join(ROOT, "fragmap", m + ".py")) as f:
            cells.append(writefile("/content/fragmap_pkg/fragmap/%s.py" % m, f.read()))
    for t in TESTS:
        with open(os.path.join(ROOT, "tests", t + ".py")) as f:
            cells.append(writefile("/content/fragmap_pkg/tests/%s.py" % t, f.read()))
    with open(os.path.join(ROOT, "HYPOTHESES.md")) as f:
        cells.append(writefile("/content/fragmap_pkg/HYPOTHESES.md", f.read()))
    cells.append(md("## Step 3: data (downloaded and fingerprint-checked)\nThe two DeepLoc 2.0 files come from the DeepLoc 2.0 GitHub repository. The code refuses to continue if their checksums or the resulting fragment table differ from the ones used when the analysis was designed."))
    cells.append(code("""
import subprocess, sys, os
os.makedirs("/content/data", exist_ok=True)
BASE = "https://raw.githubusercontent.com/TviNet/DeepLoc-2.0/main/data_files/"
for name in ["multisub_5_partitions_unique.csv", "sorting_signals.csv"]:
    dst = "/content/data/deeploc_" + name          # the repository file is `name`; we save it with a deeploc_ prefix
    if not os.path.exists(dst) or os.path.getsize(dst) == 0:
        r = subprocess.run(["wget", "-q", "-O", dst, BASE + name])
        if r.returncode != 0 or os.path.getsize(dst) == 0:
            raise RuntimeError("download failed for " + BASE + name + " (check the internet connection of the Colab runtime)")
sys.path.insert(0, "/content/fragmap_pkg")
from fragmap import pipeline, cuts
P, S, V, H, info = pipeline.build_data("/content/data/deeploc_multisub_5_partitions_unique.csv",
                                       "/content/data/deeploc_sorting_signals.csv", check=True)
ctx, W = pipeline.make_ctx(P, V, H)
print("proteins:", len(P), "| fragment variants:", len(V["pid"]), "| edited sequences:", len(H["pid"]))
print("fingerprints match the ones used in the design")
"""))
    n_tests = {t: sum(1 for ln in open(os.path.join(ROOT, "tests", t + ".py")) if ln.startswith("def test_")) for t in TESTS}
    cells.append(md("## Step 4: unit tests\nShould print `%d tests passed` and then `%d tests passed` (these use a fake stand-in encoder; they do not touch ESM-2). A `RuntimeWarning: invalid value encountered in divide` from `analysis.py` may also appear: it comes from the tiny toy data sets in the tests (a class with no examples in one resample) and is harmless."
                    % (n_tests["test_embed"], n_tests["test_core"])))
    cells.append(code("""
sys.path.insert(0, "/content/fragmap_pkg/tests")
import test_core, test_embed
test_embed.run_all()
test_core.run_all()
"""))
    cells.append(md("## Step 5: embeddings and analyses (the long step)\nFor each model: self-tests, whole proteins first, a **canary** (ESM-2 embeddings of whole proteins must beat the counting baseline, otherwise it stops), then all fragments, then classifiers and add-ons. Safe to run again after a disconnect.\n\nExpected and harmless: when a model loads, Hugging Face may print a warning that some `pooler` weights are newly initialized (the pooler is not used here). Not expected: a line that begins with `AssertionError` or `RuntimeError: canary failed`. If you see one, stop and send the message to the chat; do not rerun it hoping that it goes away."))
    cells.append(code("""
import time
from fragmap import esm_run
LOG = os.path.join(RES, "run_log.txt")
def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(LOG, "a") as f:
        f.write(time.strftime("%H:%M:%S ") + msg + "\\n")
for tag in MODELS:
    if os.path.exists(os.path.join(RES, tag, "run_info_%s.json" % tag)):
        log("model %s already finished, skipping" % tag)
        continue
    log("=== ESM-2 %s ===" % tag)
    esm_run.run_model(tag, P, S, V, H, ctx, W, OUT, os.path.join(RES, tag), BEST_BASELINE_FULL_F1,
                      chunk=CHUNK, do_fix=(tag in FIX_MODELS), log=log, workdir=WORK, fp16=FP16)
log("all models finished")
"""))
    cells.append(md("## Step 6: package the results\nSmall files only (a few MB per model). Upload the zip files and `run_log.txt` to the chat."))
    cells.append(code("""
import shutil
paths = []
for tag in MODELS:
    if os.path.isdir(os.path.join(RES, tag)):
        paths.append(shutil.make_archive("/content/fragmap_results_" + tag, "zip", RES, tag))
paths.append(shutil.copy(LOG, "/content/run_log.txt"))
for p in paths:
    print("%-45s %6.1f MB" % (p, os.path.getsize(p) / 1e6))
try:
    from google.colab import files
    for p in paths:
        files.download(p)
except ImportError:
    pass
"""))
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    import hashlib
    out, best = sys.argv[1], float(sys.argv[2])
    hyp = hashlib.sha256(open(os.path.join(ROOT, "HYPOTHESES.md"), "rb").read()).hexdigest()
    nb = build(best, hyp)
    for i, c in enumerate(nb["cells"]):
        c["id"] = "c%03d" % i
    with open(out, "w") as f:
        json.dump(nb, f, indent=1)
    print("wrote", out, "with", len(nb["cells"]), "cells")

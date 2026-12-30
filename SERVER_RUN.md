# Running one ESM-2 size on a GPU server

This is how ESM-2 150M (`results/esm/150M/`) was produced: a Tesla V100 server, Python 3.10.12, torch 2.14.1+cu126, transformers 5.20.2, fp16.
Extraction took 6,171 s. 8M and 35M ran earlier in Google Colab with the same `fragmap` code.

1. Put the two DeepLoc 2.0 files in `data/` (names and SHA-256 in `data/README.md`) and copy this folder to the server.
2. Set up Python:
   ```
   cd fragmap_final_project
   python3 -m venv ~/fm_env && source ~/fm_env/bin/activate
   pip install torch --index-url https://download.pytorch.org/whl/cu126
   pip install "transformers==5.20.2" numpy pandas scikit-learn
   pip install --upgrade pillow
   ```
   V100 cards need the cu126 (or cu124/cu128) PyTorch build, not the default one. `run_server.py` tests the GPU first and says so if it fails.
3. Start inside tmux so closing the window does not stop the run:
   ```
   tmux new -s esm
   python run_server.py --tag 150M 2>&1 | tee run150M_console.txt
   ```
   If it stops, run the same command again. Finished chunks are skipped.
4. When it prints DONE, copy `~/fragmap_out/fragmap_results_150M.zip` back and unpack it into `results/esm/`.

`run_server.py` refuses to start unless `HYPOTHESES.md` matches the original version (SHA-256 starting `6500a50a`) and stops early if the canary fails
(ESM-2 on whole proteins must beat the best counting baseline, macro-F1 0.362).

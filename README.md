# FragMap: where in a protein is the information?

How much of a protein does a classifier need, and which part, to name the cell compartment the protein lives in?
FragMap cuts 19,129 proteins into pieces (first part, last part, middle, scattered residues, fixed-length ends),
asks classifiers to name the compartment from each piece, and maps how the answer falls apart as the piece shrinks.
Three letter-counting baselines (B1, B2, B3) are compared with frozen ESM-2 embeddings (8M, 35M and 150M parameters) with a logistic-regression head.

Live page with interactive charts: https://ishaan786.github.io/fragmap-protein-localization/

## Results in brief

Macro-F1 gives each of the 10 compartments equal weight (1.0 is perfect; always guessing the commonest class gives 0.039).
Brackets are 95% bootstrap intervals over proteins.

| Whole proteins (19,129) | Macro-F1 [95% interval] | Accuracy |
|---|---|---|
| B1 letter counts | 0.285 [0.278, 0.291] | 0.353 |
| B2 + letter pairs | 0.308 [0.302, 0.315] | 0.384 |
| B3 + both ends | 0.362 [0.356, 0.369] | 0.434 |
| ESM-2 8M | 0.530 [0.522, 0.538] | 0.621 |
| ESM-2 35M | 0.580 [0.572, 0.588] | 0.665 |
| ESM-2 150M | 0.621 [0.613, 0.629] | 0.706 |

- **The start of the protein carries the most.** With 30% kept, the first part scores 0.370 / 0.404 / 0.455 (8M / 35M / 150M) against 0.286 / 0.306 / 0.354 for the last part.
- **ESM-2 does not win everywhere.** On scattered residues with 20% to 50% kept, ESM-2 150M scores below B3.
- **Deleting a sorting signal costs more than deleting a random block of equal length** (150M, signal peptide +0.136 [+0.118, +0.155], n = 692).
- **A length-aware "I am not sure" cutoff** keeps coverage at 0.894 to 0.902 (150M, target 0.90). One cutoff for all lengths ranges from 0.594 to 0.967.

## Pre-registered hypotheses: 6 held, 4 failed, 1 partly held

The hypotheses and the rules for judging them are in `HYPOTHESES.md`, written before any model result existed
(original version: commit 262e5b5, SHA-256 starts with `6500a50a`). The rules were applied mechanically (`tools/make_verdicts.py`).

| # | Verdict | In short |
|---|---|---|
| H1 | Held | The first part beats the last part and the middle at 20% and 30% kept, at every size |
| H2 | Held | Scattering hurts ESM-2 more than letter counting |
| H3 | Partly held | Two of three parts held. The third (peroxisome signal at the end) could not be tested: recall is 0 of 216 from either end |
| H4 | Held | Larger models do not need more of the protein (first-part L90 0.631 / 0.612 / 0.567) |
| H5 | **Failed** | 150M beats the best letter counting by 0.05 in 28 of 33 cells; the five misses are scattered pieces |
| H6 | **Failed** | Deleting the signal costs more than a random block, except one cell: peroxisome signal at 8M, +0.002 [-0.007, +0.013] |
| H7 | **Failed** | Training on pieces gains +0.041 to +0.056, but the whole-protein score drops by 0.024 (35M; 0.02 allowed) |
| H8 | **Failed** | Per-length cutoffs are needed, but one of three statements misses at 8M (lowest coverage 0.858 against 0.85) |
| H9 | Held | A piece inside the whole-protein pass beats the same piece alone by +0.083 to +0.121 |
| H10 | Held | The first-part advantage is not just the starting methionine |
| H11 | Held | Order carries information beyond composition (real minus shuffled +0.332 / +0.397 / +0.453) |

The full numbers are in `final/FragMap_final_results.md` and `final/results_tables_final.md`. The eight figures are in `final/figures/`.

## Data and method

- **Data:** DeepLoc 2.0 SwissProt localization set (Thumuluri et al. 2022). Kept: one compartment label, length 41 to 1,000, only the 20 standard amino acids. 19,129 proteins remain. The raw files are not included; see `data/README.md`.
- **Partitions:** five groups with at most 30% sequence similarity between groups. Train on four, test on the fifth, repeated five times.
- **Heads:** the same simple model on every input (standardise, then logistic regression with balanced class weights), trained on whole proteins and tested on pieces.
- **Uncertainty:** 1,000 bootstrap resamples of proteins; differences use the same resamples.
- **Add-ons:** hide the sorting signal, a biology check, a simple fix (35M only), model size, and a length-aware "I am not sure" answer.

## Limits

- 150M ran on a different machine and library version than 8M and 35M. Whether that shifts the embeddings was not tested.
- H6, H7 and H8 fail on thin margins and could change with small changes in the random draws or the split.
- The pieces are cut from complete database proteins. Real fragments can behave differently.
- The intervals ignore dependence inside a partition, so they are somewhat optimistic. There is no correction for multiple comparisons.
- One run per size, frozen embeddings and a linear head. No fine-tuning and no repeated seeds.

## Reproduce

Everything in `final/` can be regenerated from the saved results in `results/` (no GPU or raw data needed):

```
pip install numpy pandas scikit-learn scipy matplotlib
python tests/test_core.py && python tests/test_embed.py
python tools/make_verdicts.py --base results/baselines --esm results/esm --out verdicts_final.csv
```

To rerun the computations, put the raw data in `data/`. Baselines: `tools/run_baselines.py`. ESM-2: `FragMap Colab ESM2.ipynb` (Colab) or `run_server.py` (see `SERVER_RUN.md`).

## Files

`final/` write-up, tables, verdicts and figures. `results/` saved results. `fragmap/` code. `tests/` unit tests. `tools/` generators. `HYPOTHESES.md` the pre-registration. `data/README.md` where the raw data come from.

## How this was made

The design, code and text were developed by Ishaan Gupta with some assistance of AI. Every number comes from the saved result files and can be regenerated with the commands above.

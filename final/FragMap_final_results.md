# FragMap: final results (ESM-2 8M, 35M and 150M)

All three runs are finished and checked. Every number comes from the saved result files. Verdicts follow the rules in `HYPOTHESES.md`,
written before any ESM-2 result existed (original version: commit 262e5b5, SHA-256 starts with 6500a50a).

How to read the numbers: macro-F1 gives each of the 10 compartments equal weight (1.0 is perfect; always guessing the commonest class gives 0.039).
"Kept" is the share of a protein the model sees. Brackets are 95% bootstrap intervals over proteins; differences are paired.
The head is trained on whole proteins and then shown pieces, except in the simple-fix experiment (H7).

## 1. The short version

- **ESM-2 beats letter counting on whole proteins at every size.** Macro-F1 0.530 / 0.580 / 0.621 (8M / 35M / 150M) against 0.285, 0.308 and 0.362 for B1, B2 and B3. Accuracy 0.621 / 0.665 / 0.706 against 0.434 for B3.
- **The first part of a protein gives away the most.** With 30% kept: first part 0.370 / 0.404 / 0.455, last part 0.286 / 0.306 / 0.354, middle 0.267 / 0.290 / 0.321, scattered 0.214 / 0.190 / 0.179.
- **Scorecard:** 6 of 11 hypotheses held (H1, H2, H4, H9, H10, H11), 4 failed (H5, H6, H7, H8) and 1 held partly (H3).
- **ESM-2 does not beat letter counting everywhere.** On scattered pieces with 20% to 50% kept, 150M is below B3.
- **Bigger models do better on contiguous pieces and worse on scattered ones** (exploratory). At 30% kept, 150M minus 8M is +0.085 [+0.077, +0.094] for the first part and -0.034 [-0.041, -0.028] for scattered pieces.
- **Deleting a sorting signal hurts more than deleting a random block of equal length** (150M: signal peptide +0.136 [+0.118, +0.155], mitochondrial transit peptide +0.543 [+0.501, +0.584], peroxisome signal +0.059 [+0.044, +0.074]).

## 2. Scorecard

"Failed" is final, because one failing cell is enough. "Partly held" means some parts of the rule held, none failed and one could not be tested.

| ID | Prediction | Verdict | Key numbers |
|---|---|---|---|
| H1 | First part beats last part and middle (20% and 30% kept, every size) | Held | First minus last +0.069 to +0.101; first minus middle +0.086 to +0.134; lowest bound +0.061; same sign in 5 of 5 partitions |
| H2 | Scattering hurts ESM-2 more than letter counting | Held | At 50% scattered ESM-2 loses 0.461 / 0.544 / 0.574 of its whole-protein score; B1 loses 0.131 |
| H3 | Direction per compartment matches signal biology (150M) | Partly held | First minus last 30 residues, recall: mitochondrion +0.339, plastid +0.189, extracellular +0.398. Nucleus/cytoplasm gaps smaller in all 6 comparisons. Peroxisome part untestable: recall 0 of 216 from the first 10 and from the last 10 residues |
| H4 | Larger models do not need more of the protein | Held | First-part L90 0.631 / 0.612 / 0.567 |
| H5 | 150M beats the best counting baseline by 0.05 in every cell | Failed | 28 of 33 cells; the five misses are scattered pieces (-0.049 to -0.019 at 20% to 50% kept, +0.024 at 60%) |
| H6 | Deleting the signal costs more than a random block (SP, MT, PTS; every size) | Failed | One cell: peroxisome signal at 8M, +0.002 [-0.007, +0.013]. SP and MT pass at every size |
| H7 | Simple fix helps; costs at most 0.02 on whole proteins (35M) | Failed | Gains +0.041 to +0.056, but whole protein -0.024 [-0.029, -0.019] |
| H8 | "I am not sure" needs the piece length | Failed | Statements 1 and 2 hold at all sizes. Statement 3 holds at 35M and 150M but not 8M (lowest coverage 0.858 against the limit 0.85) |
| H9 | A piece inside the whole protein beats the piece alone | Held | +0.083 to +0.121 (need 0.05) |
| H10 | The first-part advantage is not just the starting methionine (150M) | Held | Without the first residue, still above the last part by +0.065 [+0.055, +0.075] at 20% and +0.079 [+0.069, +0.089] at 30% |
| H11 | Order carries information beyond composition | Held | Real minus shuffled +0.332 / +0.397 / +0.453 |

## 3. The ones that did not fully hold

- **H3 (partly held).** From the first 30 residues, 150M finds mitochondrial, plastid and extracellular proteins far more often than from the last 30, and the gap is smaller for nucleus and cytoplasm. The third part, peroxisomal proteins from the last 10 residues, could not be tested: recall is 0 of 216 from either end.
- **H5 (failed).** ESM-2 loses to letter counting on scattered residues with 20% to 50% kept, by 0.019 to 0.049. A possible reason, not tested: the heads only ever saw whole proteins in training.
- **H6 (failed on one cell).** The peroxisome signal is the weak group: +0.002 at 8M (interval includes 0), +0.010 at 35M, +0.059 at 150M. The signal peptide and mitochondrial transit peptide pass at every size.
- **H7 (failed narrowly, 35M only).** Training on pieces helps on pieces, but the whole-protein score falls by 0.024 where 0.02 was allowed.
- **H8 (failed under the strict reading).** One global cutoff undercovers short pieces more as the model grows (lowest coverage 0.809 / 0.767 / 0.594). Per-length cutoffs keep coverage at 0.889 to 0.902.

## 4. Limits

- 150M ran on a different machine and library version than 8M and 35M. Whether that shifts the embeddings was not tested.
- H6, H7 and H8 fail on thin margins (one cell, 0.004 and 0.008) and could change with small changes in the draws, the split or the library.
- Pieces are cut from complete database proteins. Real fragments may differ.
- Bootstrap intervals ignore dependence inside a partition. There is no correction for multiple comparisons. Everything outside `HYPOTHESES.md` is exploratory.
- One run per size, frozen embeddings and a linear head. The signal annotations cover 69 to 692 proteins per group.

## 5. What you can say, and what you cannot

**Supported:**
- Frozen ESM-2 embeddings with a logistic-regression head reach macro-F1 0.530 / 0.580 / 0.621 on 19,129 proteins with homology-separated test partitions, against 0.362 for the best letter-counting baseline.
- With 30% kept, the start of the protein is the most informative piece at every size, and this is not explained by the start methionine alone (H10).
- A pre-registered plan with 6 of 11 hypotheses holding, 4 failing and 1 partly held, and the failures reported.
- A per-length "I am not sure" cutoff keeps coverage near 90% (0.894 to 0.902 at 150M).

**Do not say:**
- That ESM-2 beats letter counting on every kind of piece, or that bigger models are better on all pieces.
- That the results apply to real fragments, proteins over 1,000 residues or multi-location proteins.
- Anything about peroxisomal, lysosomal, Golgi or cell-membrane proteins from short ends (recall stays at or below 0.107 from 30 residues).
- That the model "learned" sorting signals. What was measured is that deleting the annotated stretch costs more than deleting a random stretch of equal length.

## 6. Files

`results_tables_final.md` (all tables), `verdicts_final.csv`, four exploratory CSV files, and `figures/` (eight figures).

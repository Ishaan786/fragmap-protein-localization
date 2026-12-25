# Pre-registered hypotheses and analysis choices

Written 2026-12-25, before any model result existed.
What I had looked at when this was written: the DeepLoc 2.0 tables (row counts, class counts, partition sizes, length distribution, signal-annotation counts and position summaries). No classifier had been trained, no baseline had been run, and no protein-language-model embedding existed.

To make this file count as evidence, commit it to git before running anything, so the commit timestamp fixes it.

## Fixed analysis choices (not hypotheses)

- **Data:** DeepLoc 2.0 SwissProt localization set (28,303 proteins, 5 homology-separated partitions, at most 30% similarity between partitions). Keep proteins with exactly one of the 10 compartment labels, length 41 to 1000 residues, and only the 20 standard amino acids.
- **Folds:** leave-one-partition-out. Test = partition k, train = the other four. The regularization strength C (grid 0.01, 0.1, 1) is picked on partition (k+1) mod 5 with training on the remaining three, then the head is refit on all four training partitions.
- **Head:** standardize features (scaler fit on full-length training proteins only), multinomial logistic regression, balanced class weights.
- **Primary metric:** macro-F1 over the 10 classes, computed on the predictions pooled over the five test folds. Secondary: accuracy.
- **Cuts:** N-terminal prefix, C-terminal suffix, centered middle window and scattered residues (kept in order) at fractions 0.1 to 0.9 in steps of 0.1; fragment length is max(10, round(f x L)). Absolute cuts: first k or last k residues for k in 10, 20, 30, 50, 75, 100, 150, 200, 300.
- **L90:** the smallest fraction f at which macro-F1 reaches 0.9 times the same model's full-length macro-F1, linearly interpolated between grid points. A curve that is already above the line at f = 0.1 is reported as "at most 0.1".
- **Uncertainty:** 1000 bootstrap resamples of proteins (stratified by partition); 95% percentile intervals; paired resamples for differences. These ignore any dependence between proteins inside a partition, so they are somewhat optimistic. I also report the spread across the five folds.
- **Models:** ESM-2 with 8M, 35M and 150M parameters; mean pooling over residue positions; last layer.
- **No correction for multiple comparisons.** Everything below is labelled confirmatory; anything else is labelled exploratory in the README.

## Hypotheses

**H1. The N-terminus carries more than the C-terminus or the middle.**
For each ESM-2 size, at f = 0.2 and f = 0.3, macro-F1 of N-terminal prefixes is higher than of C-terminal suffixes and of middle windows. Each paired difference has a 95% interval that excludes 0.
Falsified if either difference is zero or negative for any size at either fraction.

**H2. Scattered deletion hurts the protein model more than the counting baseline.**
At f = 0.3 the amino-acid-composition baseline (B1) scores at least as high on scattered subsets as on middle windows and on C-terminal suffixes, because a random subset keeps the overall composition. For ESM-2, the relative loss at f = 0.5 under scattering (1 minus F1 at f=0.5 divided by full-length F1) is larger than B1's relative loss under scattering.
Falsified if B1 does worse on scattered subsets than on contiguous ones, or if ESM-2 loses relatively less than B1.

**H3. Class-specific direction matches known signal biology.** (ESM-2 150M, per-class recall pooled over folds)
(a) Peroxisome recall from the last 10 residues is higher than from the first 10.
(b) Mitochondrion, Plastid and Extracellular recall from the first 30 residues is higher than from the last 30.
(c) The N-minus-C recall gap for Nucleus and Cytoplasm is smaller than for each of Mitochondrion, Plastid and Extracellular.
Falsified if (a) or (b) fails with an interval that excludes 0 in the wrong direction, or (c) fails.

**H4. Larger models do not need more of the protein.**
Full-length macro-F1 rises from 8M to 35M to 150M. The N-terminal L90 of the 150M model is no larger than that of the 8M model (point estimates; intervals reported).
Falsified if either ordering fails.

**H5. ESM-2 beats counting letters everywhere that counts.**
ESM-2 150M exceeds the best of the three composition baselines (B1 amino-acid frequencies, B2 frequencies plus dipeptides, B3 N-30, C-30 and whole-fragment frequencies) by at least 0.05 macro-F1 at full length and at every fraction f >= 0.2 for all four fraction-based cut types.
Falsified if any of those cells is below +0.05.

**H6. Hide the clue: the annotated signal matters more than a random block.** (primary groups: signal peptide SP, mitochondrial transit peptide MT, peroxisomal signal PTS)
Edits: delete the annotated signal residues (the initiator methionine is protected), shuffle them in place, or replace them with a glycine-serine linker. Each is compared with the same edit on a same-length block at a random location that does not overlap the signal, averaged over three random draws.
For every ESM-2 size and every group, deleting the annotated signal lowers the probability of the true class by more than the matched random deletion does (paired 95% interval excludes 0). For the nuclear localization signal (NLS, secondary group) I expect a smaller effect than for SP and MT.
Falsified if any primary group at any size has an interval that includes 0 or is negative.

**H7. A simple fix works, but mostly for the kinds of cuts it was trained on.** (ESM-2 35M)
A head trained on full proteins plus random fragments gains at least 0.03 absolute macro-F1 on fragments with f <= 0.3 for cut types seen in training, and loses at most 0.02 at full length. When trained only on N- and C-terminal fragments and tested on middle and scattered fragments, the gain is smaller than for the seen cut types.
Falsified if the matched gain is below 0.03, the full-length loss is above 0.02, or the unseen-type gain is not smaller.

**H8. "I am not sure" needs to know the fragment length.** (split conformal prediction, target 90% coverage, length bins by observed fragment length)
Calibrating separately inside each length bin gives empirical coverage between 0.88 and 0.92 in every bin. A single global threshold gives coverage more than 0.05 away from 0.90 in at least one bin. Calibrating on N- and C-terminal fragments only and testing on middle and scattered fragments gives coverage below 0.85 in at least one bin.
Falsified if any of the three statements fails.

**H9. A fragment inside the full protein remembers the rest.** (context test)
Pooling the full-protein pass over only the first 20% or 30% of residues gives a higher macro-F1 than embedding the first 20% or 30% on its own, by at least 0.05, for each ESM-2 size.
Falsified if the gain is below 0.05 for any size at either fraction.

**H10. The N-terminal advantage is not just the starting methionine.**
Removing the first residue of the N-terminal prefix (N0) still leaves macro-F1 above C-terminal suffixes at f = 0.2 and 0.3, and prepending M to C-terminal suffixes (Cm) closes less than half of the N-minus-C gap.
Falsified if either condition fails (ESM-2 150M).

**H11. Order carries information beyond composition.**
Shuffling each full protein (composition kept, order destroyed) lowers ESM-2 macro-F1 by at least 0.10 compared with the real sequences, while the shuffled score stays above twice the majority-class macro-F1.
Falsified otherwise.

## Things I explicitly do not predict
- Absolute accuracy levels, the exact L90 values, or which cut type is best at f >= 0.5.
- Anything about the 650M model, the enzyme-function task or multi-label proteins (not run).

## Known threats to validity (written in advance)
- Fragments cut from proteins that the database lists as complete are an artificial stand-in for real fragments (genome or metagenome pieces, truncated gene models). The data contain no real fragments by construction.
- The partitions limit similarity to 30%, but remote homology can still help the heads. All cut types share this advantage, so comparisons between cut types are fairer than absolute scores.
- Sequences longer than 1000 residues (11% of the set) and multi-compartment proteins (24%) are excluded, so the results describe shorter, single-location proteins.
- The sorting-signal annotations come from literature curation and cover 1,768 proteins, not every protein with a signal.

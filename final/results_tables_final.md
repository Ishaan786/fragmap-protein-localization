## Whole protein

| Head | Macro-F1, whole protein [95% interval] | Accuracy [95% interval] | Proteins |
|---|---|---|---|
| always the commonest class | 0.039 [0.038, 0.040] | 0.244 [0.237, 0.250] | 19,129 |
| B1 letter counts | 0.285 [0.278, 0.291] | 0.353 [0.346, 0.360] | 19,129 |
| B2 + letter pairs | 0.308 [0.302, 0.315] | 0.384 [0.377, 0.391] | 19,129 |
| B3 + both ends | 0.362 [0.356, 0.369] | 0.434 [0.427, 0.441] | 19,129 |
| ESM-2 8M | 0.530 [0.522, 0.538] | 0.621 [0.615, 0.628] | 19,129 |
| ESM-2 35M | 0.580 [0.572, 0.588] | 0.665 [0.659, 0.672] | 19,129 |
| ESM-2 150M | 0.621 [0.613, 0.629] | 0.706 [0.699, 0.712] | 19,129 |

## Macro-F1 when only part of the protein is kept (point values; intervals are in curves_*.csv)

| Head | Fraction kept | first part | last part | middle | scattered |
|---|---|---|---|---|---|
| B1 letter counts | 0.1 | 0.164 | 0.157 | 0.155 | 0.162 |
| B1 letter counts | 0.3 | 0.208 | 0.203 | 0.191 | 0.215 |
| B1 letter counts | 0.5 | 0.241 | 0.221 | 0.219 | 0.247 |
| B1 letter counts | 0.9 | 0.275 | 0.266 | 0.270 | 0.278 |
| B1 letter counts | 1.0 (whole) | 0.285 | 0.285 | 0.285 | 0.285 |
| B2 + letter pairs | 0.1 | 0.196 | 0.133 | 0.129 | 0.127 |
| B2 + letter pairs | 0.3 | 0.241 | 0.185 | 0.173 | 0.189 |
| B2 + letter pairs | 0.5 | 0.267 | 0.211 | 0.204 | 0.235 |
| B2 + letter pairs | 0.9 | 0.298 | 0.257 | 0.262 | 0.295 |
| B2 + letter pairs | 1.0 (whole) | 0.308 | 0.308 | 0.308 | 0.308 |
| B3 + both ends | 0.1 | 0.196 | 0.148 | 0.139 | 0.155 |
| B3 + both ends | 0.3 | 0.263 | 0.183 | 0.162 | 0.227 |
| B3 + both ends | 0.5 | 0.303 | 0.194 | 0.182 | 0.283 |
| B3 + both ends | 0.9 | 0.341 | 0.262 | 0.288 | 0.349 |
| B3 + both ends | 1.0 (whole) | 0.362 | 0.362 | 0.362 | 0.362 |
| ESM-2 8M | 0.1 | 0.229 | 0.172 | 0.159 | 0.136 |
| ESM-2 8M | 0.3 | 0.370 | 0.286 | 0.267 | 0.214 |
| ESM-2 8M | 0.5 | 0.446 | 0.331 | 0.335 | 0.286 |
| ESM-2 8M | 0.9 | 0.514 | 0.430 | 0.462 | 0.497 |
| ESM-2 8M | 1.0 (whole) | 0.530 | 0.530 | 0.530 | 0.530 |
| ESM-2 35M | 0.1 | 0.250 | 0.165 | 0.154 | 0.118 |
| ESM-2 35M | 0.3 | 0.404 | 0.306 | 0.290 | 0.190 |
| ESM-2 35M | 0.5 | 0.496 | 0.369 | 0.359 | 0.265 |
| ESM-2 35M | 0.9 | 0.566 | 0.473 | 0.505 | 0.557 |
| ESM-2 35M | 1.0 (whole) | 0.580 | 0.580 | 0.580 | 0.580 |
| ESM-2 150M | 0.1 | 0.234 | 0.177 | 0.166 | 0.104 |
| ESM-2 150M | 0.3 | 0.455 | 0.354 | 0.321 | 0.179 |
| ESM-2 150M | 0.5 | 0.543 | 0.417 | 0.397 | 0.265 |
| ESM-2 150M | 0.9 | 0.605 | 0.525 | 0.554 | 0.585 |
| ESM-2 150M | 1.0 (whole) | 0.621 | 0.621 | 0.621 | 0.621 |

## Differences between kinds of piece at 30% kept (paired, 95% bootstrap interval)

| Head | first - last | first - middle | first - scattered | scattered - middle |
|---|---|---|---|---|
| B1 letter counts | +0.005 [-0.003, +0.012] | +0.017 [+0.010, +0.024] | -0.007 [-0.013, -0.000] | +0.024 [+0.017, +0.030] |
| B2 + letter pairs | +0.056 [+0.048, +0.063] | +0.068 [+0.060, +0.075] | +0.052 [+0.045, +0.059] | +0.016 [+0.009, +0.023] |
| B3 + both ends | +0.080 [+0.072, +0.087] | +0.102 [+0.094, +0.109] | +0.036 [+0.028, +0.043] | +0.066 [+0.058, +0.072] |
| ESM-2 8M | +0.083 [+0.074, +0.092] | +0.103 [+0.093, +0.112] | +0.156 [+0.148, +0.164] | -0.053 [-0.062, -0.045] |
| ESM-2 35M | +0.098 [+0.088, +0.108] | +0.114 [+0.105, +0.124] | +0.214 [+0.205, +0.222] | -0.100 [-0.109, -0.092] |
| ESM-2 150M | +0.101 [+0.091, +0.112] | +0.134 [+0.124, +0.143] | +0.275 [+0.266, +0.284] | -0.142 [-0.150, -0.133] |

## L90: smallest fraction of the protein that keeps 90% of the whole-protein macro-F1

| Head | first part | last part | middle | scattered |
|---|---|---|---|---|
| B1 letter counts | 0.714 [0.651, 0.750] | 0.838 [0.812, 0.862] | 0.807 [0.776, 0.834] | 0.593 [0.550, 0.642] |
| B2 + letter pairs | 0.618 [0.555, 0.666] | 0.939 [0.934, 0.944] | 0.933 [0.926, 0.938] | 0.783 [0.755, 0.816] |
| B3 + both ends | 0.773 [0.716, 0.820] | 0.964 [0.961, 0.966] | 0.951 [0.947, 0.954] | 0.705 [0.676, 0.743] |
| ESM-2 8M | 0.631 [0.600, 0.657] | 0.947 [0.943, 0.950] | 0.922 [0.916, 0.927] | 0.860 [0.848, 0.870] |
| ESM-2 35M | 0.612 [0.583, 0.640] | 0.946 [0.943, 0.949] | 0.923 [0.917, 0.928] | 0.853 [0.845, 0.861] |
| ESM-2 150M | 0.567 [0.541, 0.595] | 0.935 [0.931, 0.939] | 0.907 [0.899, 0.913] | 0.870 [0.864, 0.877] |

## K90: fewest residues that keep 90% of the whole-protein macro-F1 (proteins longer than 300 residues)

| Head | first k residues | last k residues |
|---|---|---|
| B1 letter counts | 300 [300, 300] | not reached by 300 |
| B2 + letter pairs | not reached by 300 | not reached by 300 |
| B3 + both ends | 300 [300, 300] | not reached by 300 |
| ESM-2 8M | not reached by 300 | not reached by 300 |
| ESM-2 35M | 300 [300, 300] | not reached by 300 |
| ESM-2 150M | 300 [300, 300] | not reached by 300 |

## Hide the clue, B1 letter counts: loss of the right compartment's probability, signal edit minus random-block edit

| Signal group | Delete it | Shuffle its letters | Overwrite with Gly-Ser |
|---|---|---|---|
| Signal peptide (SP), n = 692 | -0.072 [-0.088, -0.058] | +0.000 [+0.000, +0.000] | -0.048 [-0.060, -0.037] |
| Mitochondrial transit peptide (MT), n = 215 | +0.041 [+0.030, +0.052] | +0.000 [+0.000, +0.000] | +0.015 [+0.010, +0.019] |
| Peroxisome targeting signal (PTS), n = 101 | +0.002 [+0.000, +0.003] | +0.000 [+0.000, +0.000] | +0.002 [+0.000, +0.003] |
| Chloroplast / thylakoid transit (CHTH), n = 124, not pre-registered | +0.132 [+0.103, +0.163] | +0.000 [+0.000, +0.000] | +0.099 [+0.077, +0.122] |
| Nuclear localisation signal (NLS), n = 69, secondary | +0.033 [+0.024, +0.042] | +0.000 [+0.000, +0.000] | +0.036 [+0.026, +0.048] |

## Hide the clue, B2 + letter pairs: loss of the right compartment's probability, signal edit minus random-block edit

| Signal group | Delete it | Shuffle its letters | Overwrite with Gly-Ser |
|---|---|---|---|
| Signal peptide (SP), n = 692 | +0.003 [-0.013, +0.021] | +0.035 [+0.020, +0.049] | +0.035 [+0.022, +0.049] |
| Mitochondrial transit peptide (MT), n = 215 | +0.083 [+0.061, +0.106] | +0.004 [-0.015, +0.022] | +0.078 [+0.063, +0.094] |
| Peroxisome targeting signal (PTS), n = 101 | +0.019 [+0.008, +0.031] | +0.026 [+0.013, +0.042] | +0.024 [+0.013, +0.037] |
| Chloroplast / thylakoid transit (CHTH), n = 124, not pre-registered | +0.312 [+0.260, +0.365] | +0.152 [+0.115, +0.193] | +0.016 [+0.009, +0.024] |
| Nuclear localisation signal (NLS), n = 69, secondary | +0.079 [+0.057, +0.107] | -0.000 [-0.023, +0.021] | +0.072 [+0.054, +0.093] |

## Hide the clue, B3 + both ends: loss of the right compartment's probability, signal edit minus random-block edit

| Signal group | Delete it | Shuffle its letters | Overwrite with Gly-Ser |
|---|---|---|---|
| Signal peptide (SP), n = 692 | +0.177 [+0.158, +0.197] | +0.001 [-0.001, +0.003] | +0.385 [+0.364, +0.405] |
| Mitochondrial transit peptide (MT), n = 215 | +0.295 [+0.269, +0.321] | +0.027 [+0.011, +0.042] | +0.242 [+0.221, +0.262] |
| Peroxisome targeting signal (PTS), n = 101 | +0.032 [+0.024, +0.040] | +0.001 [-0.001, +0.004] | +0.034 [+0.028, +0.041] |
| Chloroplast / thylakoid transit (CHTH), n = 124, not pre-registered | +0.561 [+0.505, +0.609] | +0.159 [+0.118, +0.197] | +0.133 [+0.092, +0.171] |
| Nuclear localisation signal (NLS), n = 69, secondary | +0.043 [+0.031, +0.057] | +0.000 [-0.003, +0.003] | +0.045 [+0.031, +0.060] |

## Hide the clue, ESM-2 8M: loss of the right compartment's probability, signal edit minus random-block edit

| Signal group | Delete it | Shuffle its letters | Overwrite with Gly-Ser |
|---|---|---|---|
| Signal peptide (SP), n = 692 | +0.324 [+0.301, +0.346] | +0.123 [+0.108, +0.138] | +0.388 [+0.364, +0.409] |
| Mitochondrial transit peptide (MT), n = 215 | +0.308 [+0.272, +0.340] | +0.085 [+0.065, +0.108] | +0.303 [+0.271, +0.333] |
| Peroxisome targeting signal (PTS), n = 101 | +0.002 [-0.007, +0.013] | +0.000 [-0.003, +0.003] | +0.005 [-0.002, +0.014] |
| Chloroplast / thylakoid transit (CHTH), n = 124, not pre-registered | +0.667 [+0.611, +0.717] | +0.149 [+0.111, +0.193] | +0.564 [+0.515, +0.614] |
| Nuclear localisation signal (NLS), n = 69, secondary | +0.085 [+0.060, +0.108] | +0.029 [+0.017, +0.043] | +0.082 [+0.059, +0.105] |

## Hide the clue, ESM-2 35M: loss of the right compartment's probability, signal edit minus random-block edit

| Signal group | Delete it | Shuffle its letters | Overwrite with Gly-Ser |
|---|---|---|---|
| Signal peptide (SP), n = 692 | +0.276 [+0.251, +0.302] | +0.083 [+0.069, +0.097] | +0.310 [+0.287, +0.333] |
| Mitochondrial transit peptide (MT), n = 215 | +0.474 [+0.432, +0.510] | +0.178 [+0.149, +0.207] | +0.475 [+0.437, +0.509] |
| Peroxisome targeting signal (PTS), n = 101 | +0.010 [+0.003, +0.016] | +0.003 [+0.000, +0.005] | +0.007 [+0.002, +0.013] |
| Chloroplast / thylakoid transit (CHTH), n = 124, not pre-registered | +0.774 [+0.717, +0.821] | +0.315 [+0.255, +0.371] | +0.654 [+0.596, +0.708] |
| Nuclear localisation signal (NLS), n = 69, secondary | +0.074 [+0.053, +0.096] | +0.022 [+0.010, +0.038] | +0.069 [+0.046, +0.092] |

## Hide the clue, ESM-2 150M: loss of the right compartment's probability, signal edit minus random-block edit

| Signal group | Delete it | Shuffle its letters | Overwrite with Gly-Ser |
|---|---|---|---|
| Signal peptide (SP), n = 692 | +0.136 [+0.118, +0.155] | +0.063 [+0.050, +0.074] | +0.149 [+0.132, +0.166] |
| Mitochondrial transit peptide (MT), n = 215 | +0.543 [+0.501, +0.584] | +0.181 [+0.145, +0.217] | +0.604 [+0.565, +0.640] |
| Peroxisome targeting signal (PTS), n = 101 | +0.059 [+0.044, +0.074] | +0.046 [+0.033, +0.058] | +0.058 [+0.044, +0.073] |
| Chloroplast / thylakoid transit (CHTH), n = 124, not pre-registered | +0.767 [+0.709, +0.819] | +0.313 [+0.253, +0.372] | +0.795 [+0.737, +0.843] |
| Nuclear localisation signal (NLS), n = 69, secondary | +0.046 [+0.015, +0.078] | +0.009 [-0.007, +0.023] | +0.041 [+0.015, +0.064] |

## Biology check, B3 + both ends: recall by compartment from the first and the last residues

| Compartment | Whole protein | First 10 residues | Last 10 residues | First 30 residues | Last 30 residues |
|---|---|---|---|---|---|
| Cytoplasm (n = 3,776) | 0.246 [0.233, 0.259] | 0.037 [0.031, 0.043] | 0.080 [0.071, 0.089] | 0.083 [0.074, 0.092] | 0.130 [0.119, 0.140] |
| Nucleus (n = 4,659) | 0.526 [0.512, 0.540] | 0.275 [0.262, 0.288] | 0.280 [0.267, 0.293] | 0.389 [0.375, 0.402] | 0.365 [0.351, 0.379] |
| Extracellular (n = 2,808) | 0.589 [0.569, 0.607] | 0.048 [0.040, 0.056] | 0.168 [0.155, 0.182] | 0.066 [0.056, 0.075] | 0.186 [0.172, 0.201] |
| Cell membrane (n = 2,311) | 0.317 [0.299, 0.336] | 0.094 [0.082, 0.106] | 0.080 [0.069, 0.092] | 0.137 [0.124, 0.151] | 0.076 [0.066, 0.086] |
| Mitochondrion (n = 2,010) | 0.556 [0.534, 0.578] | 0.447 [0.426, 0.467] | 0.209 [0.191, 0.227] | 0.481 [0.458, 0.503] | 0.167 [0.150, 0.183] |
| Plastid (n = 908) | 0.772 [0.744, 0.800] | 0.204 [0.178, 0.232] | 0.081 [0.064, 0.099] | 0.312 [0.283, 0.344] | 0.031 [0.021, 0.043] |
| Endoplasmic reticulum (n = 1,246) | 0.341 [0.316, 0.365] | 0.194 [0.172, 0.218] | 0.173 [0.151, 0.195] | 0.291 [0.264, 0.314] | 0.256 [0.233, 0.280] |
| Lysosome/Vacuole (n = 682) | 0.172 [0.145, 0.202] | 0.070 [0.051, 0.089] | 0.172 [0.144, 0.201] | 0.113 [0.089, 0.136] | 0.180 [0.154, 0.210] |
| Golgi apparatus (n = 513) | 0.146 [0.116, 0.176] | 0.131 [0.102, 0.162] | 0.045 [0.028, 0.063] | 0.099 [0.075, 0.127] | 0.060 [0.041, 0.081] |
| Peroxisome (n = 216) | 0.421 [0.353, 0.493] | 0.046 [0.020, 0.076] | 0.079 [0.045, 0.117] | 0.069 [0.038, 0.105] | 0.111 [0.070, 0.158] |

## Biology check, ESM-2 150M: recall by compartment from the first and the last residues

| Compartment | Whole protein | First 10 residues | Last 10 residues | First 30 residues | Last 30 residues |
|---|---|---|---|---|---|
| Cytoplasm (n = 3,776) | 0.603 [0.589, 0.619] | 0.640 [0.626, 0.655] | 0.467 [0.451, 0.484] | 0.523 [0.507, 0.540] | 0.497 [0.481, 0.513] |
| Nucleus (n = 4,659) | 0.769 [0.758, 0.781] | 0.234 [0.221, 0.246] | 0.205 [0.194, 0.217] | 0.235 [0.222, 0.246] | 0.328 [0.314, 0.342] |
| Extracellular (n = 2,808) | 0.881 [0.869, 0.893] | 0.009 [0.006, 0.013] | 0.004 [0.002, 0.006] | 0.677 [0.658, 0.693] | 0.279 [0.263, 0.294] |
| Cell membrane (n = 2,311) | 0.660 [0.640, 0.678] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.006 [0.003, 0.009] | 0.033 [0.026, 0.041] |
| Mitochondrion (n = 2,010) | 0.763 [0.744, 0.781] | 0.389 [0.368, 0.410] | 0.342 [0.321, 0.362] | 0.655 [0.634, 0.674] | 0.316 [0.296, 0.337] |
| Plastid (n = 908) | 0.892 [0.872, 0.912] | 0.002 [0.000, 0.006] | 0.000 [0.000, 0.000] | 0.196 [0.172, 0.223] | 0.007 [0.002, 0.013] |
| Endoplasmic reticulum (n = 1,246) | 0.555 [0.528, 0.581] | 0.124 [0.106, 0.142] | 0.100 [0.084, 0.115] | 0.244 [0.220, 0.268] | 0.203 [0.181, 0.224] |
| Lysosome/Vacuole (n = 682) | 0.296 [0.264, 0.332] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.006 [0.001, 0.012] | 0.034 [0.021, 0.048] |
| Golgi apparatus (n = 513) | 0.528 [0.486, 0.568] | 0.010 [0.002, 0.019] | 0.004 [0.000, 0.010] | 0.008 [0.002, 0.016] | 0.021 [0.010, 0.034] |
| Peroxisome (n = 216) | 0.593 [0.527, 0.662] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.042 [0.018, 0.069] | 0.032 [0.010, 0.057] |

## "I am not sure", B3 + both ends, 90% target

| Piece length (residues) | Coverage: one cutoff from whole proteins | Coverage: one cutoff, all lengths | Coverage: one cutoff per length bin | Compartments named: one cutoff | Compartments named: per bin |
|---|---|---|---|---|---|
| <20 | 0.422 | 0.557 | 0.875 | 4.46 | 8.12 |
| 20-39 | 0.555 | 0.728 | 0.888 | 5.75 | 7.99 |
| 40-79 | 0.680 | 0.843 | 0.896 | 6.54 | 7.47 |
| 80-149 | 0.766 | 0.911 | 0.900 | 7.19 | 6.95 |
| 150-299 | 0.821 | 0.941 | 0.900 | 7.59 | 6.59 |
| ≥300 | 0.854 | 0.958 | 0.900 | 7.80 | 6.19 |

## "I am not sure", ESM-2 150M, 90% target

| Piece length (residues) | Coverage: one cutoff from whole proteins | Coverage: one cutoff, all lengths | Coverage: one cutoff per length bin | Compartments named: one cutoff | Compartments named: per bin |
|---|---|---|---|---|---|
| <20 | 0.341 | 0.594 | 0.894 | 3.52 | 6.18 |
| 20-39 | 0.552 | 0.763 | 0.899 | 4.33 | 6.69 |
| 40-79 | 0.668 | 0.848 | 0.901 | 4.57 | 5.74 |
| 80-149 | 0.736 | 0.899 | 0.901 | 4.84 | 4.91 |
| 150-299 | 0.797 | 0.937 | 0.902 | 4.94 | 4.01 |
| ≥300 | 0.853 | 0.967 | 0.902 | 5.24 | 3.23 |

## Simple fix, B1 letter counts: change in macro-F1 from training on pieces

| Trained on | first part, 20% | first part, 50% | last part, 20% | last part, 50% | middle, 20% | middle, 50% | scattered, 20% | scattered, 50% | whole protein |
|---|---|---|---|---|---|---|---|---|---|
| pieces of all four kinds | +0.004 [+0.000, +0.007] | +0.004 [+0.001, +0.007] | +0.008 [+0.005, +0.011] | +0.007 [+0.004, +0.010] | +0.006 [+0.003, +0.009] | +0.004 [+0.001, +0.007] | +0.009 [+0.005, +0.012] | +0.004 [+0.001, +0.007] | +0.002 [-0.001, +0.005] |
| first and last pieces only | +0.020 [+0.017, +0.023] | +0.011 [+0.007, +0.014] | -0.000 [-0.004, +0.002] | +0.000 [-0.003, +0.003] | -0.003 [-0.006, +0.000] | -0.003 [-0.006, +0.000] | +0.005 [+0.001, +0.008] | +0.003 [-0.000, +0.007] | +0.002 [-0.002, +0.005] |

## Simple fix, B2 + letter pairs: change in macro-F1 from training on pieces

| Trained on | first part, 20% | first part, 50% | last part, 20% | last part, 50% | middle, 20% | middle, 50% | scattered, 20% | scattered, 50% | whole protein |
|---|---|---|---|---|---|---|---|---|---|
| pieces of all four kinds | +0.011 [+0.006, +0.015] | +0.011 [+0.006, +0.015] | +0.029 [+0.024, +0.033] | +0.026 [+0.021, +0.031] | +0.022 [+0.017, +0.026] | +0.021 [+0.017, +0.026] | +0.024 [+0.019, +0.028] | +0.024 [+0.019, +0.029] | +0.011 [+0.006, +0.016] |
| first and last pieces only | +0.019 [+0.014, +0.023] | +0.009 [+0.004, +0.013] | +0.024 [+0.019, +0.028] | +0.022 [+0.017, +0.026] | +0.014 [+0.010, +0.017] | +0.012 [+0.008, +0.017] | +0.014 [+0.010, +0.018] | +0.012 [+0.008, +0.017] | +0.009 [+0.004, +0.014] |

## Simple fix, B3 + both ends: change in macro-F1 from training on pieces

| Trained on | first part, 20% | first part, 50% | last part, 20% | last part, 50% | middle, 20% | middle, 50% | scattered, 20% | scattered, 50% | whole protein |
|---|---|---|---|---|---|---|---|---|---|
| pieces of all four kinds | -0.023 [-0.027, -0.019] | -0.022 [-0.026, -0.017] | +0.014 [+0.010, +0.019] | +0.015 [+0.011, +0.019] | +0.019 [+0.015, +0.023] | +0.021 [+0.017, +0.026] | +0.015 [+0.010, +0.019] | -0.006 [-0.011, -0.001] | -0.033 [-0.038, -0.028] |
| first and last pieces only | -0.002 [-0.005, +0.003] | -0.016 [-0.020, -0.011] | +0.011 [+0.007, +0.015] | +0.013 [+0.009, +0.017] | +0.011 [+0.008, +0.015] | +0.011 [+0.006, +0.015] | +0.013 [+0.008, +0.017] | -0.008 [-0.012, -0.003] | -0.032 [-0.036, -0.028] |

## Simple fix, ESM-2 35M: change in macro-F1 from training on pieces

| Trained on | first part, 20% | first part, 50% | last part, 20% | last part, 50% | middle, 20% | middle, 50% | scattered, 20% | scattered, 50% | whole protein |
|---|---|---|---|---|---|---|---|---|---|
| pieces of all four kinds | +0.048 [+0.041, +0.056] | +0.004 [-0.003, +0.011] | +0.047 [+0.041, +0.053] | +0.029 [+0.022, +0.035] | +0.060 [+0.054, +0.067] | +0.032 [+0.026, +0.039] | +0.061 [+0.055, +0.067] | +0.062 [+0.056, +0.068] | -0.024 [-0.029, -0.019] |
| first and last pieces only | +0.065 [+0.057, +0.071] | +0.010 [+0.004, +0.017] | +0.049 [+0.043, +0.055] | +0.035 [+0.029, +0.042] | +0.039 [+0.033, +0.045] | +0.026 [+0.020, +0.032] | +0.027 [+0.022, +0.033] | +0.019 [+0.013, +0.025] | -0.024 [-0.029, -0.019] |

## Settling (exploratory): fraction at which half of the proteins that end up right have settled

| Head | first part | last part | middle | scattered | Share right with the whole protein |
|---|---|---|---|---|---|
| B1 letter counts | 0.5 [0.5, 0.5] | 0.5 [0.5, 0.5] | 0.5 [0.5, 0.5] | 0.6 [0.6, 0.6] | 0.353 |
| B2 + letter pairs | 0.5 [0.5, 0.6] | 0.7 [0.7, 0.7] | 0.7 [0.7, 0.7] | 0.8 [0.8, 0.8] | 0.384 |
| B3 + both ends | 0.6 [0.5, 0.6] | 0.9 [0.9, 0.9] | 0.9 [0.9, 0.9] | 0.7 [0.6, 0.7] | 0.434 |
| ESM-2 8M | 0.3 [0.3, 0.3] | 0.6 [0.5, 0.6] | 0.6 [0.5, 0.6] | 0.7 [0.7, 0.7] | 0.621 |
| ESM-2 35M | 0.3 [0.3, 0.3] | 0.5 [0.5, 0.5] | 0.5 [0.5, 0.5] | 0.7 [0.7, 0.7] | 0.665 |
| ESM-2 150M | 0.3 [0.3, 0.3] | 0.4 [0.4, 0.4] | 0.5 [0.5, 0.5] | 0.7 [0.7, 0.7] | 0.706 |

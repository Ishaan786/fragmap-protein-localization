# Data (not included in this package)

The raw data are the DeepLoc 2.0 SwissProt localization set and its sorting-signal annotations (Thumuluri et al. 2022,
doi:10.1093/nar/gkac278). They are not redistributed here because the redistribution terms were not checked. Put the two files in this
folder under these names; the code refuses to continue if the content differs from what the design expects (fingerprint check in
`pipeline.build_data`).

| File to place here | SHA-256 of the file used for the results |
|---|---|
| `deeploc_multisub_5_partitions_unique.csv` (DeepLoc 2.0 `multisub_5_partitions_unique.csv`) | `29a07b293fed2994a966b70bdcd6bacc59915b8b01fa200cb2b07d8db18384a2` |
| `deeploc_sorting_signals.csv` (DeepLoc 2.0 `sorting_signals.csv`) | `a2d856807aae050f18ce5b6cc65e1034305b6f1c588a79bf0ee8695e50afc707` |

Check them with `sha256sum data/*.csv` (Linux/macOS) or `Get-FileHash data\*.csv` (PowerShell).

Everything in `results/` and `final/` can be regenerated from the saved result files without these data; the data are needed only to rerun
`tools/run_baselines.py` or an ESM-2 run (`FragMap Colab ESM2.ipynb`, `run_server.py`).

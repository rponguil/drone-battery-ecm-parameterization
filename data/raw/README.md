# Raw data
This directory holds the inputs the notebook reads. Both are third-party datasets.

## Third-party datasets (NOT redistributed here)
These are published by other groups under their own licences, and one of them exceeds GitHub's 100 MB per-file limit. Run `python scripts/download_data.py` to check what is present and `--fetch` for guided retrieval. `CHECKSUMS.sha256` records the SHA-256 of the exact files used to produce the published results, so a mismatch is detected rather than silently tolerated.

### CMU eVTOL battery cell dataset (cell VAH27)
- Expected path: `data/raw/battery_evtol/VAH27.csv`
- DOI: 10.1184/R1/14226830
- Landing page: https://kilthub.cmu.edu/articles/dataset/eVTOL_Battery_Dataset/14226830
- Cite as: Bills, A., Sripad, S., Fredericks, L., et al. A battery dataset for electric vertical takeoff and landing aircraft. Scientific Data 10, 344 (2023). https://doi.org/10.1038/s41597-023-02180-5. Dataset: CMU KiltHub, https://doi.org/10.1184/R1/14226830

Only cell VAH27 is used. The dataset README distributed with the original data is reproduced under data/raw/battery_evtol/ when downloaded.

### DJI M300 RTK flight telemetry
- Expected path: `data/raw/dji_m300_flight/dji_m300_flight.csv`
- DOI: 10.5281/zenodo.13682870
- Landing page: https://zenodo.org/records/13682870
- Cite as: Grigoriou, Y., Souli, N., Kardaras, P., Kolios, P. Drone onboard multi-modal sensor dataset for complex outdoor scenarios. Zenodo. https://doi.org/10.5281/zenodo.13682870

The file used here is a single semicolon-separated CSV (276,057 rows, 34 columns, UTF-8 with BOM) consolidating the deposit's 20 per-flight logs, with a leading `flight` column numbering them 1-20 in ascending order; the source files' own `flight` column survives as the duplicate `flight.1`.

`scripts/consolidate_m300_telemetry.py` lets a reader rebuild that file from the deposit, or confirm that an existing one matches the bytes the results were computed from:

    python3 scripts/consolidate_m300_telemetry.py verify           # check an existing file
    python3 scripts/consolidate_m300_telemetry.py build <src_dir>  # concatenate the deposit

`verify` compares against the SHA-256 recorded in CHECKSUMS.sha256 and, when it differs, reports the row count, the per-flight row counts and the column list, so that a mismatch says what is wrong instead of only that something is. The per-flight row counts of the file used in the article are hard-coded in the script for exactly that purpose.

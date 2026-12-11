# Parameterizing Equivalent Circuit Battery Models for Emergency Drone Route Planning: Cell Identification, Pack Scaling, and Flight-Level Validation

Code and processed data for the article submitted to *Applied Energy* (Elsevier).

Identification and validation of an equivalent-circuit battery model for the DJI Matrice 300 RTK (two TB60 packs, 12 cells in series), from the CMU eVTOL cell dataset and public M300 flight telemetry, and its effect on route-level energy estimates. The manuscript itself is not part of this repository.

## Layout

```
notebooks/        04_battery_model.ipynb: identification, validation and figures
scripts/          standalone runner, routing sensitivity, data retrieval and checksums
data/raw/         third-party inputs (not redistributed; see data/raw/README.md)
data/processed/   identified parameters and validation results
results/          figures reported in the article
```

## Reproducing the results

Tested with Python 3.12 on Ubuntu 24.04, with the versions pinned in `requirements.txt`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py                  # check the two third-party datasets
python scripts/run_nb04.py                       # notebook 04 as a script: parameters, validation, Figures 1-4
python scripts/routing_sensitivity.py            # Tables 6 and 7 and Figure 5 (routing sensitivity, three-segment mission)
python scripts/refresh_checksums.py . --check    # every tracked file against CHECKSUMS.sha256
```

`scripts/run_nb04.py` is generated from the notebook by `scripts/build_nb04_script.py` (cells are copied from the notebook JSON, not re-typed). The notebook can also be run interactively; it then needs `jupyter`, which is not pinned. The full pipeline takes about one and a half minutes.

On the platform above, a run from a clean copy of the repository reproduces every file in `data/processed/battery/` and `results/` byte for byte. The committed `esc_params.json` is the one whose digest is recorded in `SHARED_ARTIFACTS.md`.

| Output | Produced by | Used in the article |
|---|---|---|
| `data/processed/battery/esc_params.json` | notebook 04 | cell and pack parameters (Table 3) |
| `data/processed/battery/rpt_relaxation.csv` | notebook 04 | relaxation-step fits of the 13 reference tests (Table 1, Section 4) |
| `data/processed/battery/rpt_capacity.csv` | notebook 04 | C/5 capacity of the 13 reference tests (Section 4, ageing) |
| `data/processed/battery/r1_multisegment.csv` | notebook 04 | R1 fitted on each of the 573 mission cruise blocks, used for ageing (Section 4) |
| `data/processed/battery/esc_val_cell.csv` | notebook 04 | cell-level validation (Table 4) |
| `data/processed/battery/m300_record_audit.csv`, `esc_xval_m300_fixedQ.csv` | notebook 04 | audit of the 20 flight records and pack-level validation (Section 5) |
| `data/processed/battery/esc_xval_m300_byphase.csv`, `esc_xval_m300_byphase_grouped.csv` | notebook 04 | phase-resolved validation (Table 5) |
| `results/fig4_power_model_validation.pdf` | notebook 04 | Figure 1 |
| `results/fig2_esc_cell_params.pdf` | notebook 04 | Figure 2 |
| `results/fig1_esc_cell_validation.pdf` | notebook 04 | Figure 3 |
| `results/fig3_esc_m300_crossval.pdf` | notebook 04 | Figure 4 |
| `data/processed/battery/routing_sensitivity.json`, `results/fig5_error_vs_soc.pdf` | `scripts/routing_sensitivity.py` | Tables 6 and 7, Figure 5 (Section 6) |

### Third-party datasets

| Dataset | DOI | In this repository? |
|---|---|---|
| CMU eVTOL battery cell dataset (cell VAH27) | `10.1184/R1/14226830` | not redistributed; see `data/raw/README.md` |
| DJI M300 RTK flight telemetry | `10.5281/zenodo.13682870` | not redistributed; see `data/raw/README.md` |

`python scripts/download_data.py --fetch` gives guided retrieval. Both files are verified against the SHA-256 recorded at the end of `CHECKSUMS.sha256`, which are the exact bytes used to produce the published results. `scripts/consolidate_m300_telemetry.py` rebuilds the consolidated M300 file from the Zenodo deposit.

## Shared artefact

`data/processed/battery/esc_params.json` is also used by other studies of the same author. `SHARED_ARTIFACTS.md` records its SHA-256 so that any divergence between copies is detectable.

## Licences

Code: MIT (`LICENSE`). Processed data and figures produced by the code: CC BY 4.0. Third-party datasets keep the licence of their original deposit; see `data/raw/README.md` for the citation of each.

## Citation

See `CITATION.cff`. Please cite the article, not only the repository.

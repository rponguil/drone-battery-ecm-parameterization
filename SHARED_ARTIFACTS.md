# Shared artefacts

A file used by more than one study exists in more than one repository and can drift. This file records the digest of each shared artefact so that drift is detectable.

| Artefact | Role here | SHA-256 |
|---|---|---|
| `data/processed/battery/esc_params.json` | produced by this repository (notebook 04) | `8942841dad4ff86047be86ed6213f2bf1d2de3d4384fdc2acd712928266e97f6` |

To check a copy:

```bash
sha256sum data/processed/battery/esc_params.json
```

A copy with a different digest holds different battery parameters from the ones reported in the article.

## What the parameters contain

Cell parameters identified from CMU eVTOL cell VAH27 (capacity, `R0`, `R1`, `tau1`, OCV anchors and their PCHIP interpolation) and the pack scaling for the DJI TB60 configuration: 12 cells in series and two packs in parallel, represented by `N_P = 4` capacity-equivalent branches of the modelled cell (pack capacity over cell capacity, 3.80, rounded). Resistances scale by `N_S / N_P = 12 / 4`. The OCV curve is IR-corrected with the steady-state resistance measured in the relaxation steps of the first reference test (`R_ocv_correction_Ohm`); the routing resistance is the flight-condition `R0 + R1` (`R_lumped_Ohm`). Resulting pack values: `R0 + R1` = 109.0 mOhm, `V_nom` = 44.86 V, energy 532.5 Wh.

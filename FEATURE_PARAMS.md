# Feature extraction parameters (`extract_features.py` → `features_v2.csv`)

Source script: repository-root `extract_features.py` (uploaded with this bundle).

| Choice | Setting |
|---|---|
| Input light curves | PDCSAP CSVs (`time, flux, flux_err, quality`); Release `v1-data/all_light_curves.zip` |
| Quarters | one observing quarter per star (median baseline ≈ 93.7 days) |
| Quality filter | keep `quality == 0` only |
| Short-cadence handling | bin to Kepler long cadence `29.4244` minutes |
| Outlier clipping before BLS | **upward only**; downward dips kept |
| Detrending | Savitzky–Golay window `FLATTEN_WINDOW = 301`, then a second pass that ignores in-transit cadences |
| BLS period range | `MIN_PERIOD = 0.5` day; `MAX_PERIOD_CAP = 40.0` days |
| Duration grid | `[0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.28, 0.35, 0.42]` days |
| `frequency_factor` | `6.0` |
| `oversample` | `5` |
| Labels | filename prefix: `confirmed`→1, `fp`→0, `easy`→2 |
| FP primary | priority `ss > co > ec > nt` |
| Output | `features_v2.csv`, 883 rows × 29 columns |

Notes left incomplete / not reconstructed in this upload:

- Exact `download_lightcurves.py --quarters` flag used on the machine that pulled MAST (`1` or `2`).
- The 300→284/299 exclusion log (which KICs were dropped and why) is not in this folder; the final accepted set is the 883 KICs in `MANIFEST.csv` / `features_v2.csv`.

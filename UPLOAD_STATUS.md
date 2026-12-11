# Upload status — staging folder

**Date:** 2026-12-11  
**Uploader:** LIU Yifan (local staging from `DM_Project_fixed_2026-11-24`)  
**Folder:** `Desktop/DM_Project_upload_ready`  
**Purpose:** only files that pass `UPLOAD_CHECKLIST.md` and are ready to push to the repo / keep local for handoff.

Raw light curves (`all_light_curves.zip`, 522 MB) are **already** on Release `v1-data` — not duplicated here.

## Ready to upload (this folder)

| Path | Size / rows | Supports | Notes |
|---|---|---|---|
| `features_v2.csv` | 883×29; labels {2:300,0:299,1:284} | whole report | §2.1 check passed |
| `MANIFEST.csv` | 883 rows | raw-file map | from GitHub main |
| `extract_features.py` | — | feature rebuild | + `FEATURE_PARAMS.md` |
| `course_redo/run_course_analysis.py` | — | tree / NB / outliers | |
| `course_redo/run_random_forest.py` | — | hard-task RF 0.713±0.026 | |
| `course_redo/results/rf_*.csv` | — | Tables/Figs RF | |
| `course_redo/results/*.csv` | — | lecture tables | |
| `report/make_figs.py` | — | all report PDFs | **repo-relative** (no `D:\...`) |
| `report/figures/fig_*.pdf` | 12 PDFs | Overleaf | includes RF figs |
| `report/main.tex` | — | current report | |
| `exominer_adapted/run_rf_scalar_baseline.py` + `rf_scalar_baseline/` (no `.joblib`) | test acc 0.991 | RQ4 RF | |
| `exominer_adapted/` scripts + `prepared_inputs/` + `training_run/` metrics | — | RQ4 | **weights `.pt` excluded** |
| `requirements.txt`, `requirements_core_locked.txt`, `SEEDS.md` | — | hygiene | |
| `SHA256SUMS.txt` | — | integrity | |

## Explicitly NOT uploaded as current

| Item | Why |
|---|---|
| `data/split_manifest.csv` (706/177) | **old 80/20**; parked under `archive/old_80_20/` |
| `all_light_curves.zip` | already on Release `v1-data`; >25 MB |
| `*.pt` / `*.joblib` model weights | checklist: do not upload unless asked |
| `features_v3_protocol.csv` | older 734-row table; not present / not current |
| Old CNN / `data.zip` processed CSVs | not current 70/30 protocol |

## Still incomplete (say so; do not invent)

| Gap | Status |
|---|---|
| Exact `download_lightcurves.py --quarters` flag | not recovered; noted in `FEATURE_PARAMS.md` |
| 300→284/299 exclusion log | not in folder; final set is the 883 KICs in MANIFEST |
| Current 70/30 `data/split_manifest.csv` | **not** uploaded as current; code regenerates with seed 42 |
| Official ExoMiner weights / ExoMiner++ | out of scope |

## How to push

1. Copy paths from this folder into the GitHub repo **keeping the same relative paths**.
2. Do **not** rename files.
3. Do **not** commit anything >25 MB; keep the light-curve zip on the Release only.
4. After push, append SHA256 lines from `SHA256SUMS.txt` into the PR / release notes.

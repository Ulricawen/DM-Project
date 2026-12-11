# DM-Project — Kepler Transit Vetting

STAT 4073 group project. This repository is the single source of truth for the
Kepler raw light curves, extracted features, model code, and report results.

The project compares a pruned decision tree, naive Bayes, outlier rules, a
random forest, and an adapted ExoMiner network on two separate cohorts:

- **Hard task:** 583 stars (284 confirmed planets + 299 false-positive KOIs),
  one-quarter Kepler photometry, 13 light-curve features, 70/30 holdout and
  stratified 5-fold CV.
- **ExoMiner cohort:** 512 events from 390 stars (403 train / 109 test), 22
  full-mission catalogue diagnostics plus folded light-curve views.

The two cohorts use different samples and inputs; their scores must never be
placed on one leaderboard.

## Current status

| Item                                     | Status      | Location                                                            |
| ---------------------------------------- | ----------- | ------------------------------------------------------------------- |
| Raw light curves (883 per-star CSVs)     | **present** | Release `v1-data` → `all_light_curves.zip` (522 MB)                 |
| File/label manifest for the release      | **present** | [`MANIFEST.csv`](MANIFEST.csv)                                      |
| `features_v2.csv` (883 rows, 29 columns) | **needed**  | `features_v2.csv` (repo root)                                       |
| Current 70/30 split manifest             | **needed**  | `data/split_manifest.csv` (optional; current code derives it)       |
| Lecture models (tree / NB / outliers)    | **partial** | `course_redo/run_course_analysis.py`                                |
| Random forest, hard task                 | **needed**  | `course_redo/run_random_forest.py` + `course_redo/results/rf_*.csv` |
| ExoMiner adaptation                      | **partial** | `exominer_adapted/`                                                 |
| Random forest on 22 scalars              | **needed**  | `exominer_adapted/run_rf_scalar_baseline.py` + results              |
| Report figure script                     | **needed**  | `report/make_figs.py`                                               |
| Environment lock / seeds                 | **needed**  | `requirements.txt`, `SEEDS.md`                                      |

## Release v1-data

- URL: <https://github.com/Ulricawen/DM-Project/releases/tag/v1-data>
- Asset: `all_light_curves.zip` (522 MB compressed, 1.89 GB uncompressed,
  883 CSV files).
- Verified from the zip central directory:
  - `confirmed_<kic>.csv` → planet (label = 1), **284** files
  - `fp_<kic>.csv` → false-positive KOI (label = 0), **299** files
  - `easy_<kic>.csv` → random-star control (label = 2), **300** files
- Each CSV contains at least:
  `time, flux, flux_err, quality`; in the checked file, `flux` and
  `flux_err` are the PDCSAP values, and `quality == 0` marks good cadences.
  No FITS-to-CSV conversion is needed.
- `MANIFEST.csv` in this repository maps every file to its KIC, label and
  tier. It was cross-checked against `features_v2.csv`: **883/883 KICs,
  0 missing, 0 extra, 0 label or filename mismatches**.
- Do **not** commit this zip to normal git. Keep it in the Release.

## What is still missing

See [`UPLOAD_CHECKLIST.md`](UPLOAD_CHECKLIST.md) for the exact P0/P1 list,
accepted filenames, row counts, upload rules, and acceptance checks.

If you are an AI assistant working for a teammate: read that checklist first,
follow the exact paths, do not rename files, and do not substitute the old
80/20 artifacts for the current 70/30 protocol.

## Data sources

- Light curves: MAST Kepler LLC PDCSAP FITS.
- Labels and catalogue diagnostics: NASA Exoplanet Archive
  (`cumulative` KOI table and `q1_q17_dr25_tce`).
- ExoMiner reference implementation: <https://github.com/nasa/ExoMiner>.

## Repository layout (target)

```
features_v2.csv                  # repo root: run_course_analysis.py reads this path
course_redo/
  run_course_analysis.py
  run_exominer_baseline.py
  run_random_forest.py          # missing
  results/
    rf_*.csv                    # missing
exominer_adapted/
  prepare_event_manifest.py
  fetch_extra_diagnostics.py
  build_multibranch_inputs.py
  run_exominer_adapted.py
  run_rf_scalar_baseline.py     # missing from current bundle
  prepared_inputs/
  training_run/
report/
  main.tex
  make_figs.py                  # updated version needed
  figures/
data/
  split_manifest.csv            # optional; current 70/30 is derived by code
release asset:
  all_light_curves.zip
```

Note: the current `course_redo/run_course_analysis.py` reads `features_v2.csv`
from the repository root, not from `data/`. Do not move it into `data/` unless
you also update the code.

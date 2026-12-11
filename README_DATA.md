# Data notes (current protocol)

## Raw light curves
Already published as GitHub Release **`v1-data`**: `all_light_curves.zip` (522 MB).
Do **not** re-commit this zip to normal git.

- 883 CSVs: `confirmed_<kic>.csv` (284), `fp_<kic>.csv` (299), `easy_<kic>.csv` (300)
- Columns: `time, flux, flux_err, quality` (PDCSAP). Use `quality == 0`.
- File ↔ label map: `MANIFEST.csv` (also in this folder).

## Feature table
`features_v2.csv` — 883 stars, 29 columns. This is the current report table.
Do **not** substitute `features_v3_protocol.csv` (734 rows, older).

## Splits
Current protocol is **stratified 70/30**, seed 42, derived inside
`course_redo/run_course_analysis.py` / `run_random_forest.py`.

The file under `archive/old_80_20/split_manifest.csv` is the **old 706/177
80/20** handoff. Kept only for archive; do not use as current.

## ExoMiner cohort
512 events / 390 stars; star-grouped 403 train / 109 test. Inputs live under
`exominer_adapted/prepared_inputs/`. This is an ExoMiner-**inspired** adaptation,
not the official ExoMiner weights.

# ExoMiner adaptation — sources (short)

This is an **ExoMiner-inspired adaptation**, not the official ExoMiner model or
released weights (Valizadegan et al. 2022).

- Catalog TAP: NASA Exoplanet Archive (`cumulative` KOI; DR25 TCE table used in
  the prep scripts). Exact query date: see `diagnostics_source.json` in this
  folder if present.
- 22 scalar names / order: `prepared_inputs/scalar_schema.json`
  (`ordered_features`).
- Forbidden / excluded columns: disposition, FP flags, autovetter scores.
- Difference from the paper: one-quarter curves; plane-approximated centroid
  (no WCS); catalogue period/epoch; no secondary-eclipse reassignment; single
  seed; no attention / transfer / snapshot ensembles.
- Same-input baselines: pruned tree, naive Bayes, and random forest on the 22
  scalars only (`run_rf_scalar_baseline.py`).

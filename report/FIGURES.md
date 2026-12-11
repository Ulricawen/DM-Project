# Report figures

Script: `report/make_figs.py` (repo-relative paths only).

| Figure | Source CSV / data |
|---|---|
| `fig_corr.pdf` | `features_v2.csv` (training side of 70/30) |
| `fig_attr.pdf` | `course_redo/results/attribute_selection.csv` |
| `fig_overfit.pdf` | holdout metrics hard-coded from `holdout_metrics.csv` |
| `fig_cm.pdf` | holdout confusion counts from `holdout_metrics.csv` |
| `fig_models.pdf` | `cv_metrics.csv` + `rf_hard_cv_metrics.csv` |
| `fig_rf_imp.pdf` | `rf_hard_feature_importance.csv` |
| `fig_rf_errors.pdf` | `errors_by_fp_primary.csv` + `rf_hard_errors_by_fp_primary.csv` |
| `fig_outlier.pdf` / `fig_rules.pdf` | `outlier_versus_tree.csv` |
| `fig_exo.pdf` | `exominer_lecture_test.csv` + `exominer_adapted/rf_scalar_baseline/test_metrics.csv` |
| `fig_tree.pdf` | pruned-tree structure from the course analysis |

Regenerate:

```text
python report/make_figs.py
```

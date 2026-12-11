"""
Random Forest add-on for the course-aligned Kepler vetting analysis.

Same data, same holdout seed, same redundant-attribute drop, same stratified
5-fold protocol as run_course_analysis.py. Does not modify the report or the
main lecture pipeline — only writes results under results/rf_*.

Positive class = confirmed planet.
Hard task = planet vs false-positive KOI.
Easy control = planet vs random field star.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

# Reuse the lecture pipeline's prep so the comparison is fair.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_course_analysis import (  # noqa: E402
    CANDIDATES,
    RES,
    ROOT,
    SEED,
    TEST_SIZE,
    dataframe_for,
    metric_row,
    prep_fold,
)

RF_VARIANTS = {
    "random_forest_default": dict(
        n_estimators=300,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight=None,
        random_state=SEED,
        n_jobs=-1,
    ),
    "random_forest_balanced": dict(
        n_estimators=300,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=-1,
    ),
    "random_forest_deeper": dict(
        n_estimators=500,
        min_samples_leaf=1,
        max_features="sqrt",
        class_weight=None,
        random_state=SEED,
        n_jobs=-1,
    ),
}

DISPLAY = {
    "random_forest_default": "Random forest (300 trees, min leaf 2)",
    "random_forest_balanced": "Random forest (balanced subsample)",
    "random_forest_deeper": "Random forest (500 trees, min leaf 1)",
}


def evaluate_holdout(Xtr, ytr, Xte, yte, feature_names: list[str]) -> tuple[pd.DataFrame, dict]:
    rows = []
    extras = {}
    for name, params in RF_VARIANTS.items():
        clf = RandomForestClassifier(**params).fit(Xtr, ytr)
        pred_te = clf.predict(Xte)
        pred_tr = clf.predict(Xtr)
        proba = clf.predict_proba(Xte)[:, 1]
        row = metric_row(name, yte, pred_te)
        row["train_accuracy"] = float((pred_tr == ytr).mean())
        row["average_precision"] = float(average_precision_score(yte, proba))
        row["roc_auc"] = float(roc_auc_score(yte, proba)) if len(np.unique(yte)) > 1 else np.nan
        row["display"] = DISPLAY[name]
        rows.append(row)
        if name == "random_forest_default":
            extras["importance"] = pd.DataFrame(
                {
                    "feature": feature_names,
                    "impurity_importance": clf.feature_importances_,
                }
            ).sort_values("impurity_importance", ascending=False)
            extras["test_predictions"] = pd.DataFrame(
                {
                    "y_true": yte,
                    "y_pred": pred_te,
                    "probability_planet": proba,
                }
            )
    return pd.DataFrame(rows), extras


def cross_validate(frame: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    Xdf = frame[CANDIDATES].replace([np.inf, -np.inf], np.nan)
    bucket = {name: [] for name in RF_VARIANTS}
    for tr_idx, te_idx in outer.split(Xdf, y):
        Xtr_df, Xte_df, _ = prep_fold(Xdf.iloc[tr_idx], y[tr_idx], Xdf.iloc[te_idx])
        for name, params in RF_VARIANTS.items():
            clf = RandomForestClassifier(**params).fit(Xtr_df.to_numpy(), y[tr_idx])
            pred = clf.predict(Xte_df.to_numpy())
            proba = clf.predict_proba(Xte_df.to_numpy())[:, 1]
            row = metric_row(name, y[te_idx], pred)
            row["average_precision"] = float(average_precision_score(y[te_idx], proba))
            row["roc_auc"] = float(roc_auc_score(y[te_idx], proba))
            bucket[name].append(row)
    rows = []
    for name, items in bucket.items():
        rec = {"model": name, "display": DISPLAY[name], "folds": len(items)}
        for key in (
            "accuracy",
            "precision_planet",
            "recall_planet",
            "f1_planet",
            "accuracy_planet",
            "accuracy_fpkoi",
            "average_precision",
            "roc_auc",
        ):
            vals = [it[key] for it in items]
            rec[f"{key}_mean"] = float(np.mean(vals))
            rec[f"{key}_std"] = float(np.std(vals, ddof=1))
        rows.append(rec)
    return pd.DataFrame(rows)


def holdout_task(df: pd.DataFrame, mode: str):
    frame = dataframe_for(df, mode)
    y = frame["y"].to_numpy()
    Xdf = frame[CANDIDATES].replace([np.inf, -np.inf], np.nan)
    Xtr_raw, Xte_raw, ytr, yte = train_test_split(
        Xdf, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    Xtr, Xte, dropped = prep_fold(Xtr_raw, ytr, Xte_raw)
    return {
        "Xtr": Xtr.to_numpy(),
        "Xte": Xte.to_numpy(),
        "ytr": np.asarray(ytr),
        "yte": np.asarray(yte),
        "features": list(Xtr.columns),
        "dropped": dropped,
        "raw_frame": frame,
        "kic_test": frame.loc[Xte.index, "kic"].to_numpy(),
        "fp_primary_test": (
            frame.loc[Xte.index, "fp_primary"].to_numpy() if mode == "hard" else None
        ),
    }


def error_by_flag(fp_primary, yte, pred) -> pd.DataFrame:
    rows = []
    mask = yte == 0
    for kind in pd.unique(fp_primary[mask]):
        m = mask & (fp_primary == kind)
        called_planet = int(np.sum(pred[m] == 1))
        n = int(m.sum())
        rows.append(
            {
                "fp_primary": kind,
                "n_test": n,
                "called_planet": called_planet,
                "called_fpkoi": n - called_planet,
                "fraction_called_planet": called_planet / n if n else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("n_test", ascending=False)


def main():
    RES.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "features_v2.csv").replace([np.inf, -np.inf], np.nan)

    # --- Hard task: planet vs FP KOI (same as lecture report) ---
    print("Hard task holdout (planet vs false-positive KOI)...")
    hard = holdout_task(df, "hard")
    hard_holdout, hard_extras = evaluate_holdout(
        hard["Xtr"], hard["ytr"], hard["Xte"], hard["yte"], hard["features"]
    )
    hard_holdout.to_csv(RES / "rf_hard_holdout_metrics.csv", index=False)
    hard_extras["importance"].to_csv(RES / "rf_hard_feature_importance.csv", index=False)
    hard_extras["test_predictions"].assign(kic=hard["kic_test"]).to_csv(
        RES / "rf_hard_holdout_predictions.csv", index=False
    )

    default_pred = hard_extras["test_predictions"]["y_pred"].to_numpy()
    if hard["fp_primary_test"] is not None:
        error_by_flag(hard["fp_primary_test"], hard["yte"], default_pred).to_csv(
            RES / "rf_hard_errors_by_fp_primary.csv", index=False
        )

    print("Hard task stratified 5-fold CV...")
    hard_cv = cross_validate(hard["raw_frame"], hard["raw_frame"]["y"].to_numpy())
    hard_cv.to_csv(RES / "rf_hard_cv_metrics.csv", index=False)

    # --- Easy control: planet vs random star ---
    print("Easy control holdout (planet vs random star)...")
    easy = holdout_task(df, "easy")
    easy_holdout, easy_extras = evaluate_holdout(
        easy["Xtr"], easy["ytr"], easy["Xte"], easy["yte"], easy["features"]
    )
    # Rename fpkoi column meaning for the control: negatives are random stars
    easy_holdout = easy_holdout.rename(columns={"accuracy_fpkoi": "accuracy_random_star"})
    easy_holdout.to_csv(RES / "rf_easy_holdout_metrics.csv", index=False)
    easy_extras["importance"].to_csv(RES / "rf_easy_feature_importance.csv", index=False)

    print("Easy control stratified 5-fold CV...")
    easy_cv = cross_validate(easy["raw_frame"], easy["raw_frame"]["y"].to_numpy())
    easy_cv = easy_cv.rename(
        columns={
            "accuracy_fpkoi_mean": "accuracy_random_star_mean",
            "accuracy_fpkoi_std": "accuracy_random_star_std",
        }
    )
    easy_cv.to_csv(RES / "rf_easy_cv_metrics.csv", index=False)

    # Pull existing lecture baselines for a one-page comparison table
    lecture_cv = pd.read_csv(RES / "cv_metrics.csv")
    lecture_hold = pd.read_csv(RES / "holdout_metrics.csv")
    compare_cv = pd.concat(
        [
            lecture_cv[
                [
                    "model",
                    "display",
                    "accuracy_mean",
                    "accuracy_std",
                    "f1_planet_mean",
                    "f1_planet_std",
                ]
            ],
            hard_cv[
                [
                    "model",
                    "display",
                    "accuracy_mean",
                    "accuracy_std",
                    "f1_planet_mean",
                    "f1_planet_std",
                ]
            ],
        ],
        ignore_index=True,
    )
    compare_cv.to_csv(RES / "rf_vs_lecture_cv_comparison.csv", index=False)

    compare_hold = pd.concat(
        [
            lecture_hold[
                [
                    "model",
                    "display",
                    "accuracy",
                    "f1_planet",
                    "accuracy_planet",
                    "accuracy_fpkoi",
                    "train_accuracy",
                ]
            ],
            hard_holdout[
                [
                    "model",
                    "display",
                    "accuracy",
                    "f1_planet",
                    "accuracy_planet",
                    "accuracy_fpkoi",
                    "train_accuracy",
                ]
            ],
        ],
        ignore_index=True,
    )
    compare_hold.to_csv(RES / "rf_vs_lecture_holdout_comparison.csv", index=False)

    summary = {
        "seed": SEED,
        "protocol": "Same as run_course_analysis.py: stratified 70/30 holdout + stratified 5-fold; median impute and redundant drop fit on training side only.",
        "hard_task": "planet vs false-positive KOI",
        "easy_control": "planet vs random field star",
        "rf_variants": RF_VARIANTS,
        "primary_variant": "random_forest_default",
        "note": "Hyperparameters fixed before looking at test metrics. Report not modified.",
    }
    (RES / "rf_run_config.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print("\n=== Hard task: 5-fold CV accuracy ===")
    show = compare_cv.sort_values("accuracy_mean", ascending=False)[
        ["display", "accuracy_mean", "accuracy_std", "f1_planet_mean"]
    ]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== Hard task: holdout (default RF) ===")
    d = hard_holdout.loc[hard_holdout["model"] == "random_forest_default"].iloc[0]
    print(
        f"acc={d['accuracy']:.3f}  planet_row={d['accuracy_planet']:.3f}  "
        f"FP_row={d['accuracy_fpkoi']:.3f}  F1={d['f1_planet']:.3f}  "
        f"AP={d['average_precision']:.3f}  train={d['train_accuracy']:.3f}"
    )

    print("\n=== Easy control: holdout (default RF) ===")
    e = easy_holdout.loc[easy_holdout["model"] == "random_forest_default"].iloc[0]
    print(
        f"acc={e['accuracy']:.3f}  planet_row={e['accuracy_planet']:.3f}  "
        f"random_row={e['accuracy_random_star']:.3f}  F1={e['f1_planet']:.3f}  "
        f"AP={e['average_precision']:.3f}"
    )

    print("\nWrote:")
    for p in sorted(RES.glob("rf_*")):
        print(" ", p.name)


if __name__ == "__main__":
    main()

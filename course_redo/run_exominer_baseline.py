"""Lecture baselines on the same ExoMiner events, folds, and 22 preprocessed scalars.

ExoMiner itself is not retrained. Its saved test and fold metrics are copied
into the comparison table. The tree and naive Bayes see only the scalars.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

from run_course_analysis import BinnedNB, SEED

ROOT = Path(__file__).resolve().parents[1]
EXO = ROOT / "exominer_adapted"
FOLDS = EXO / "prepared_inputs" / "folds"
OUT = Path(__file__).resolve().parent
RES = OUT / "results"
FIG = OUT / "figures"


def pack(name: str, y, pred, proba) -> dict:
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    cm = confusion_matrix(y, pred, labels=[1, 0])
    tp, fn = int(cm[0, 0]), int(cm[0, 1])
    fp, tn = int(cm[1, 0]), int(cm[1, 1])
    return {
        "model": name,
        "accuracy": float(accuracy_score(y, pred)),
        "precision_planet": float(precision_score(y, pred, pos_label=1, zero_division=0)),
        "recall_planet": float(recall_score(y, pred, pos_label=1, zero_division=0)),
        "f1_planet": float(f1_score(y, pred, pos_label=1, zero_division=0)),
        "average_precision": float(average_precision_score(y, proba)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
    }


def choose_alpha(X, y) -> float:
    y = np.asarray(y)
    path = DecisionTreeClassifier(criterion="entropy", random_state=SEED).cost_complexity_pruning_path(X, y)
    alphas = path.ccp_alphas[:-1] if len(path.ccp_alphas) > 1 else path.ccp_alphas
    alphas = np.unique(np.concatenate([[0.0], alphas]))
    if len(alphas) > 24:
        alphas = alphas[np.linspace(0, len(alphas) - 1, 24).astype(int)]
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    best_alpha, best_score = 0.0, -1.0
    for alpha in alphas:
        scores = []
        for itr, iva in inner.split(X, y):
            clf = DecisionTreeClassifier(criterion="entropy", ccp_alpha=float(alpha), random_state=SEED)
            clf.fit(X[itr], y[itr])
            scores.append(accuracy_score(y[iva], clf.predict(X[iva])))
        score = float(np.mean(scores))
        if score > best_score + 1e-4 or (score >= best_score - 0.005 and float(alpha) > best_alpha):
            best_score = score
            best_alpha = float(alpha)
    return best_alpha


def fit_predict(Xtr, ytr, Xte):
    alpha = choose_alpha(Xtr, ytr)
    tree = DecisionTreeClassifier(criterion="entropy", ccp_alpha=alpha, random_state=SEED).fit(Xtr, ytr)
    gauss = GaussianNB().fit(Xtr, ytr)
    binned = BinnedNB(n_bins=4, alpha=1.0).fit(Xtr, ytr)
    majority = 1 if np.mean(ytr) >= 0.5 else 0
    out = {
        "majority": (
            np.full(len(Xte), majority, dtype=int),
            np.full(len(Xte), float(np.mean(ytr))),
        ),
        "tree_entropy_pruned": (tree.predict(Xte), tree.predict_proba(Xte)[:, list(tree.classes_).index(1)]),
        "gaussian_nb": (gauss.predict(Xte), gauss.predict_proba(Xte)[:, list(gauss.classes_).index(1)]),
        "binned_nb": (binned.predict(Xte), binned.predict_proba(Xte)[:, list(binned.classes_).index(1)]),
    }
    return out, tree, alpha


def main():
    RES.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    schema = json.loads((EXO / "prepared_inputs" / "scalar_schema.json").read_text(encoding="utf-8"))
    features = schema["ordered_features"]
    cv_rows = []
    for fold in range(5):
        d = np.load(FOLDS / f"fold_{fold}.npz", allow_pickle=False)
        assert set(d["train_kic"]).isdisjoint(set(d["eval_kic"]))
        fitted, _, alpha = fit_predict(d["train_scalars"], d["train_y"], d["eval_scalars"])
        for name, (pred, proba) in fitted.items():
            row = pack(name, d["eval_y"], pred, proba)
            row["fold"] = fold
            row["alpha"] = alpha
            cv_rows.append(row)
        print("fold", fold, "alpha", round(alpha, 5), flush=True)
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(RES / "exominer_lecture_cv_folds.csv", index=False)
    summary = (
        cv.groupby("model")[["accuracy", "precision_planet", "recall_planet", "f1_planet", "average_precision", "roc_auc"]]
        .agg(["mean", "std"])
    )
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = summary.reset_index()

    d = np.load(FOLDS / "final_train_test.npz", allow_pickle=False)
    assert set(d["train_kic"]).isdisjoint(set(d["eval_kic"]))
    fitted, tree, alpha = fit_predict(d["train_scalars"], d["train_y"], d["eval_scalars"])
    test_rows = []
    for name, (pred, proba) in fitted.items():
        row = pack(name, d["eval_y"], pred, proba)
        row["alpha"] = alpha
        test_rows.append(row)
    exo = pd.read_csv(EXO / "training_run" / "test_metrics.csv").iloc[0]
    test_rows.append(
        {
            "model": "exominer_adapted",
            "accuracy": float(exo.accuracy),
            "precision_planet": float(exo.precision),
            "recall_planet": float(exo.recall),
            "f1_planet": float(exo.f1),
            "average_precision": float(exo.average_precision),
            "roc_auc": float(exo.roc_auc),
            "tp": int(exo.tp),
            "fn": int(exo.fn),
            "fp": int(exo.fp),
            "tn": int(exo.tn),
            "alpha": None,
        }
    )
    exo_cv = pd.read_csv(EXO / "training_run" / "cv_metrics.csv")
    summary = pd.concat(
        [
            summary,
            pd.DataFrame(
                [
                    {
                        "model": "exominer_adapted",
                        "accuracy_mean": float(exo_cv.accuracy.mean()),
                        "accuracy_std": float(exo_cv.accuracy.std(ddof=1)),
                        "precision_planet_mean": float(exo_cv.precision.mean()),
                        "precision_planet_std": float(exo_cv.precision.std(ddof=1)),
                        "recall_planet_mean": float(exo_cv.recall.mean()),
                        "recall_planet_std": float(exo_cv.recall.std(ddof=1)),
                        "f1_planet_mean": float(exo_cv.f1.mean()),
                        "f1_planet_std": float(exo_cv.f1.std(ddof=1)),
                        "average_precision_mean": float(exo_cv.average_precision.mean()),
                        "average_precision_std": float(exo_cv.average_precision.std(ddof=1)),
                        "roc_auc_mean": float(exo_cv.roc_auc.mean()),
                        "roc_auc_std": float(exo_cv.roc_auc.std(ddof=1)),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    test = pd.DataFrame(test_rows)
    test.to_csv(RES / "exominer_lecture_test.csv", index=False)
    summary.to_csv(RES / "exominer_lecture_cv.csv", index=False)
    root = {
        "feature": features[int(tree.tree_.feature[0])],
        "threshold_standardized": float(tree.tree_.threshold[0]),
        "n_leaves": int(tree.get_n_leaves()),
        "depth": int(tree.get_depth()),
        "alpha": alpha,
        "n_train": int(len(d["train_y"])),
        "n_test": int(len(d["eval_y"])),
        "train_planets": int(np.sum(d["train_y"] == 1)),
        "train_fp": int(np.sum(d["train_y"] == 0)),
        "test_planets": int(np.sum(d["eval_y"] == 1)),
        "test_fp": int(np.sum(d["eval_y"] == 0)),
        "train_stars": int(len(np.unique(d["train_kic"]))),
        "test_stars": int(len(np.unique(d["eval_kic"]))),
    }
    (RES / "exominer_lecture_tree.json").write_text(json.dumps(root, indent=2), encoding="utf-8")

    labels = {
        "majority": "Majority class",
        "tree_entropy_pruned": "Pruned entropy tree",
        "gaussian_nb": "Gaussian naive Bayes",
        "binned_nb": "Binned naive Bayes",
        "exominer_adapted": "ExoMiner adapted",
    }
    order = list(labels)
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    x = np.arange(len(order))
    acc = [float(test.set_index("model").loc[m, "accuracy"]) for m in order]
    f1 = [float(test.set_index("model").loc[m, "f1_planet"]) for m in order]
    w = 0.36
    ax.bar(x - w / 2, acc, w, color="#1f4e79", label="Accuracy")
    ax.bar(x + w / 2, f1, w, color="#e1b07e", label="F-measure")
    ax.set_xticks(x)
    ax.set_xticklabels([labels[m] for m in order], rotation=20, ha="right")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score on the 109 held-out events")
    ax.set_title("Same 109 events. The lecture models use only the 22 catalog columns.")
    ax.legend(frameon=False)
    for i, (a, f) in enumerate(zip(acc, f1)):
        ax.text(i - w / 2, a + 0.015, f"{a:.3f}", ha="center", va="bottom", fontsize=9)
        ax.text(i + w / 2, f + 0.015, f"{f:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "14_exominer_vs_lecture.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    exo_fold_rows = []
    for _, row in exo_cv.iterrows():
        exo_fold_rows.append(
            {
                "model": "exominer_adapted",
                "accuracy": float(row.accuracy),
                "f1_planet": float(row.f1),
                "average_precision": float(row.average_precision),
                "fold": int(row.fold),
            }
        )
    fold_plot = pd.concat(
        [
            cv[["model", "accuracy", "f1_planet", "average_precision", "fold"]],
            pd.DataFrame(exo_fold_rows),
        ],
        ignore_index=True,
    )
    fold_plot.to_csv(RES / "exominer_lecture_cv_folds_with_exominer.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=False)
    colors = {
        "majority": "#7f8c8d",
        "tree_entropy_pruned": "#1f4e79",
        "gaussian_nb": "#2e75b6",
        "binned_nb": "#5b8a72",
        "exominer_adapted": "#c45911",
    }
    for ax, metric, ylabel, title in [
        (
            axes[0],
            "accuracy",
            "Accuracy on the fold",
            "Five-fold accuracy. Two ExoMiner folds collapse at 0.5.",
        ),
        (
            axes[1],
            "average_precision",
            "Average precision on the fold",
            "Average precision stays high for every model.",
        ),
    ]:
        for i, name in enumerate(order):
            vals = fold_plot.loc[fold_plot["model"] == name, metric].to_numpy(dtype=float)
            jitter = (np.arange(len(vals)) - (len(vals) - 1) / 2) * 0.06
            ax.scatter(
                np.full(len(vals), i) + jitter,
                vals,
                s=48,
                color=colors[name],
                zorder=3,
                label=labels[name] if ax is axes[0] else None,
            )
            mean_v = float(np.mean(vals))
            ax.hlines(
                mean_v,
                i - 0.28,
                i + 0.28,
                colors=colors[name],
                linewidth=2.2,
                zorder=2,
            )
            for xv, yv in zip(np.full(len(vals), i) + jitter, vals):
                ax.text(xv, float(yv) + 0.02, f"{float(yv):.2f}", ha="center", va="bottom", fontsize=7, color="#333")
            ax.text(i, mean_v - 0.06, f"μ={mean_v:.2f}", ha="center", va="top", fontsize=8, color=colors[name])
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([labels[m] for m in order], rotation=22, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle(
        "Same star-wise folds. Lecture models see only the 22 catalog columns.",
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG / "16_exominer_cv_fold_spread.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(test.to_string(index=False))
    print(summary.to_string(index=False))
    print(root)
    print(fold_plot.groupby("model")[["accuracy", "average_precision"]].agg(["mean", "std"]))


if __name__ == "__main__":
    main()

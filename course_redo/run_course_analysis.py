"""
Course-aligned Kepler vetting analysis.

Follows the lecture sequence:
  preprocessing (clean, redundant attributes, normalization),
  holdout and stratified k-fold,
  decision tree (entropy, gain ratio, Gini, early stop, pruning),
  naive Bayes (Gaussian, and binned counts with Laplacian correction),
  outlier analysis (Gaussian 3-sigma, distance, LOF, k-means, DBSCAN),
  one ensemble beyond the lectures (random forest).

The positive class is a confirmed planet. The other class in the main task
is a false-positive KOI. Random field stars are only a control task.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    pairwise_distances,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

SEED = 42
TEST_SIZE = 0.30
CORR_PEARSON = 0.90
CORR_SPEARMAN = 0.98
MIN_SIDE = 0.05  # ranking tables: each side of a split keeps at least 5%

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"
RES = OUT / "results"

CANDIDATES = [
    "rms",
    "mad",
    "skew",
    "kurt",
    "outlier_frac",
    "bls_period",
    "bls_duration",
    "bls_depth",
    "log10_bls_depth",
    "bls_snr",
    "log10_bls_snr",
    "bls_sde",
    "odd_even_depth_diff",
    "secondary_depth",
    "uv_shape_ratio",
    "n_transits",
    "bls_loglike",
]

SHORT = {
    "rms": "RMS",
    "mad": "MAD",
    "skew": "skew",
    "kurt": "kurtosis",
    "outlier_frac": "outlier fraction",
    "bls_period": "period",
    "bls_duration": "duration",
    "bls_depth": "depth",
    "log10_bls_depth": "log10 depth",
    "bls_snr": "SNR",
    "log10_bls_snr": "log10 SNR",
    "bls_sde": "SDE",
    "odd_even_depth_diff": "odd-even depth",
    "secondary_depth": "secondary depth",
    "uv_shape_ratio": "U/V shape",
    "n_transits": "transit count",
    "bls_loglike": "BLS loglike",
}

PLANET_C = "#1f4e79"
FP_C = "#c45911"
LEAF_OK = "#d6e3f0"


def short(name: str) -> str:
    return SHORT.get(name, name)


def lecture_style():
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 14,
            "axes.titlesize": 17,
            "axes.labelsize": 14,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
        }
    )


def label_bars(ax, fmt="{:.2f}", fontsize=9, skip_zero=True, horizontal=None):
    """Write the numeric value on every bar of an axes."""
    for patch in ax.patches:
        width = float(patch.get_width())
        height = float(patch.get_height())
        is_h = width > height * 1.4 if horizontal is None else horizontal
        value = width if is_h else height
        if skip_zero and abs(value) < 1e-12:
            continue
        if is_h:
            if width <= 0:
                continue
            x = width + max(0.008, 0.012 * max(ax.get_xlim()[1], 1e-6))
            y = patch.get_y() + height / 2
            ax.text(x, y, fmt.format(value), va="center", ha="left", fontsize=fontsize, color="#222")
        else:
            if height <= 0:
                continue
            x = patch.get_x() + width / 2
            y = height + 0.012
            ax.text(x, y, fmt.format(value), va="bottom", ha="center", fontsize=fontsize, color="#222")


def entropy(counts) -> float:
    total = float(np.sum(counts))
    if total <= 0:
        return 0.0
    p = np.asarray(counts, dtype=float) / total
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def gini_impurity(counts) -> float:
    total = float(np.sum(counts))
    if total <= 0:
        return 0.0
    p = np.asarray(counts, dtype=float) / total
    return float(1.0 - np.sum(p ** 2))


def class_counts(y) -> np.ndarray:
    y = np.asarray(y)
    return np.array([(y == 0).sum(), (y == 1).sum()], dtype=float)


def lof_within(X: np.ndarray, k: int, metric: str = "manhattan"):
    """LOF inside one set. Matches the lecture: self excluded, ties kept."""
    D = pairwise_distances(X, metric=metric)
    np.fill_diagonal(D, np.inf)
    n = len(X)
    kdist = np.zeros(n)
    neigh = []
    for i in range(n):
        order = np.argsort(D[i])
        kdist[i] = D[i, order[k - 1]]
        neigh.append(np.where(D[i] <= kdist[i] + 1e-12)[0])
    lrd = np.zeros(n)
    for i in range(n):
        reach = [max(kdist[j], D[i, j]) for j in neigh[i]]
        lrd[i] = len(neigh[i]) / np.sum(reach)
    lof = np.zeros(n)
    for i in range(n):
        lof[i] = np.mean([lrd[j] / lrd[i] for j in neigh[i]])
    return {"lof": lof, "kdist": kdist, "neigh": neigh, "D": D, "lrd": lrd}


def lof_novelty(train: np.ndarray, test: np.ndarray, k: int, metric: str = "manhattan"):
    """Score test points against a training set of normal objects."""
    base = lof_within(train, k, metric=metric)
    D = pairwise_distances(test, train, metric=metric)
    lof = np.zeros(len(test))
    lrd = np.zeros(len(test))
    for i in range(len(test)):
        order = np.argsort(D[i])
        kdist = D[i, order[k - 1]]
        nbrs = np.where(D[i] <= kdist + 1e-12)[0]
        reach = [max(base["kdist"][j], D[i, j]) for j in nbrs]
        lrd[i] = len(nbrs) / np.sum(reach)
        lof[i] = np.mean([base["lrd"][j] / lrd[i] for j in nbrs])
    return lof, base


def check_lecture_lof():
    """Lecture 11 four-point example, k=2, Manhattan. Exact fractions, not the rounded 2.03."""
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [3.0, 0.0]])
    out = lof_within(X, k=2, metric="manhattan")
    expect = np.array([0.875, 4.0 / 3.0, 0.875, 2.0])
    if not np.allclose(out["lof"], expect, atol=1e-8):
        raise AssertionError(f"LOF lecture check failed: {out['lof']}")
    if int(np.argmax(out["lof"])) != 3:
        raise AssertionError("Lecture example should rank p4 first")
    print("LOF lecture example reproduced: p4 is the top outlier, LOF = 2.")


def best_binary_split(x, y, criterion: str, min_leaf: int):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    order = np.argsort(x, kind="mergesort")
    xs, ys = x[order], y[order]
    n = len(ys)
    parent_counts = class_counts(ys)
    if criterion == "gini":
        parent = gini_impurity(parent_counts)
    else:
        parent = entropy(parent_counts)
    best = {"score": -np.inf, "threshold": None, "left_n": None, "gain": None}
    left1 = 0
    left0 = 0
    i = 0
    while i < n - 1:
        if ys[i] == 1:
            left1 += 1
        else:
            left0 += 1
        i += 1
        if xs[i] == xs[i - 1]:
            continue
        left_n = left0 + left1
        right_n = n - left_n
        if left_n < min_leaf or right_n < min_leaf:
            continue
        right1 = int((ys == 1).sum() - left1)
        right0 = right_n - right1
        if criterion == "gini":
            left_imp = gini_impurity([left0, left1])
            right_imp = gini_impurity([right0, right1])
        else:
            left_imp = entropy([left0, left1])
            right_imp = entropy([right0, right1])
        gain = parent - (left_n / n) * left_imp - (right_n / n) * right_imp
        score = gain
        if criterion == "gain_ratio":
            info = 0.0
            for nk in (left_n, right_n):
                p = nk / n
                info -= p * np.log2(p)
            score = gain / info if info > 1e-12 else -np.inf
        if score > best["score"] + 1e-15:
            best = {
                "score": float(score),
                "gain": float(gain),
                "threshold": float(0.5 * (xs[i - 1] + xs[i])),
                "left_n": int(left_n),
                "right_n": int(right_n),
                "left_counts": [int(left0), int(left1)],
                "right_counts": [int(right0), int(right1)],
                "left_imp": float(left_imp),
                "right_imp": float(right_imp),
                "parent": float(parent),
            }
    return best


def attribute_table(X: pd.DataFrame, y, min_leaf: int) -> pd.DataFrame:
    rows = []
    for col in X.columns:
        row = {"attribute": col}
        for crit, key in (("entropy", "info_gain"), ("gain_ratio", "gain_ratio"), ("gini", "gini_decrease")):
            spl = best_binary_split(X[col].to_numpy(), y, crit, min_leaf)
            row[key] = spl["score"] if spl["threshold"] is not None else np.nan
            row[f"{key}_threshold"] = spl["threshold"] if spl["threshold"] is not None else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values("info_gain", ascending=False)


def drop_redundant(train_df: pd.DataFrame, y) -> tuple[list[str], list[dict]]:
    cols = list(train_df.columns)
    y = pd.Series(np.asarray(y), index=train_df.index)
    dropped = []
    while True:
        pear = train_df[cols].corr(method="pearson").abs()
        spear = train_df[cols].corr(method="spearman").abs()
        worst = None
        for i, a in enumerate(cols):
            for b in cols[i + 1 :]:
                rp = float(pear.loc[a, b])
                rs = float(spear.loc[a, b])
                if rp >= CORR_PEARSON or rs >= CORR_SPEARMAN:
                    strength = max(rp, rs)
                    if worst is None or strength > worst[0]:
                        worst = (strength, a, b, rp, rs)
        if worst is None:
            break
        _, a, b, rp, rs = worst
        ca = abs(float(train_df[a].corr(y)))
        cb = abs(float(train_df[b].corr(y)))
        drop = a if ca < cb - 1e-12 else b if cb < ca - 1e-12 else (a if a.startswith("bls_") and not a.startswith("log") else b)
        keep = b if drop == a else a
        cols.remove(drop)
        dropped.append(
            {
                "dropped": drop,
                "kept": keep,
                "pearson": rp,
                "spearman": rs,
                "abs_corr_with_label_dropped": abs(float(train_df[drop].corr(y))),
                "abs_corr_with_label_kept": abs(float(train_df[keep].corr(y))),
            }
        )
    return cols, dropped


def prep_fold(train_df: pd.DataFrame, y_train, test_df: pd.DataFrame, cols: list[str] | None = None):
    """Impute from the training fold. Optionally choose the redundant-attribute drop here."""
    use = list(CANDIDATES if cols is None else cols)
    imp = SimpleImputer(strategy="median")
    tr = pd.DataFrame(imp.fit_transform(train_df[use]), columns=use, index=train_df.index)
    te = pd.DataFrame(imp.transform(test_df[use]), columns=use, index=test_df.index)
    dropped = []
    if cols is None:
        kept, dropped = drop_redundant(tr, y_train)
        tr = tr[kept]
        te = te[kept]
    return tr, te, dropped


def metric_row(name: str, y_true, y_pred) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[1, 0])
    tp, fn = int(cm[0, 0]), int(cm[0, 1])
    fp, tn = int(cm[1, 0]), int(cm[1, 1])
    pos, neg = tp + fn, fp + tn
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_planet": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_planet": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_planet": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "accuracy_planet": float(tp / pos) if pos else np.nan,
        "accuracy_fpkoi": float(tn / neg) if neg else np.nan,
    }


def select_ccp_alpha(train_df: pd.DataFrame, y_train, criterion: str) -> float:
    """Inner stratified 5-fold. Prefer a simpler tree within 0.5 accuracy points."""
    y_train = np.asarray(y_train)
    imp = SimpleImputer(strategy="median")
    X_all = imp.fit_transform(train_df)
    path = DecisionTreeClassifier(criterion=criterion, random_state=SEED).cost_complexity_pruning_path(X_all, y_train)
    alphas = path.ccp_alphas[:-1] if len(path.ccp_alphas) > 1 else path.ccp_alphas
    alphas = np.unique(np.concatenate([[0.0], alphas]))
    if len(alphas) > 24:
        pick = np.linspace(0, len(alphas) - 1, 24).astype(int)
        alphas = alphas[pick]
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    best_alpha, best_score = 0.0, -1.0
    for alpha in alphas:
        scores = []
        for itr, iva in inner.split(train_df, y_train):
            clf = DecisionTreeClassifier(criterion=criterion, ccp_alpha=float(alpha), random_state=SEED)
            clf.fit(X_all[itr], y_train[itr])
            scores.append(accuracy_score(y_train[iva], clf.predict(X_all[iva])))
        score = float(np.mean(scores))
        if score > best_score + 1e-4 or (score >= best_score - 0.005 and float(alpha) > best_alpha):
            best_score = score
            best_alpha = float(alpha)
    return best_alpha


class BinnedNB(BaseEstimator, ClassifierMixin):
    """Quantile bins, then categorical naive Bayes. alpha=1 is Laplacian add-one."""

    def __init__(self, n_bins: int = 4, alpha: float = 1.0):
        self.n_bins = n_bins
        self.alpha = alpha

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.binner_ = KBinsDiscretizer(
            n_bins=self.n_bins,
            encode="ordinal",
            strategy="quantile",
            quantile_method="averaged_inverted_cdf",
            subsample=None,
        )
        Xt = np.rint(self.binner_.fit_transform(X)).astype(int)
        self.nb_ = CategoricalNB(alpha=self.alpha)
        self.nb_.fit(Xt, y)
        self.classes_ = self.nb_.classes_
        self.X_bins_ = Xt
        return self

    def _bin(self, X):
        return np.rint(self.binner_.transform(np.asarray(X, dtype=float))).astype(int)

    def predict(self, X):
        return self.nb_.predict(self._bin(X))

    def predict_proba(self, X):
        return self.nb_.predict_proba(self._bin(X))


def fit_models(Xtr, ytr):
    alpha_e = select_ccp_alpha(pd.DataFrame(Xtr), ytr, "entropy")
    alpha_g = select_ccp_alpha(pd.DataFrame(Xtr), ytr, "gini")
    models = {
        "majority": None,
        "tree_entropy_unpruned": DecisionTreeClassifier(criterion="entropy", random_state=SEED),
        "tree_entropy_minleaf8": DecisionTreeClassifier(
            criterion="entropy", min_samples_leaf=8, random_state=SEED
        ),
        "tree_entropy_pruned": DecisionTreeClassifier(
            criterion="entropy", ccp_alpha=alpha_e, random_state=SEED
        ),
        "tree_gini_pruned": DecisionTreeClassifier(criterion="gini", ccp_alpha=alpha_g, random_state=SEED),
        "gaussian_nb": GaussianNB(),
        "binned_nb": BinnedNB(n_bins=4, alpha=1.0),
    }
    fitted = {}
    majority = 0 if np.sum(ytr == 0) >= np.sum(ytr == 1) else 1
    fitted["majority"] = majority
    for name, clf in models.items():
        if name == "majority":
            continue
        clf.fit(Xtr, ytr)
        fitted[name] = clf
    fitted["_alpha_entropy"] = alpha_e
    fitted["_alpha_gini"] = alpha_g
    return fitted


def predict_model(fitted, name, X):
    if name == "majority":
        return np.full(len(X), fitted["majority"], dtype=int)
    return fitted[name].predict(X)


MODEL_ORDER = [
    "majority",
    "tree_entropy_unpruned",
    "tree_entropy_minleaf8",
    "tree_entropy_pruned",
    "tree_gini_pruned",
    "gaussian_nb",
    "binned_nb",
]

MODEL_LABEL = {
    "majority": "Majority class",
    "tree_entropy_unpruned": "Tree, entropy, no pruning",
    "tree_entropy_minleaf8": "Tree, entropy, min leaf 8",
    "tree_entropy_pruned": "Tree, entropy, pruned",
    "tree_gini_pruned": "Tree, Gini, pruned",
    "gaussian_nb": "Gaussian naive Bayes",
    "binned_nb": "Binned naive Bayes (add-one)",
}


def evaluate_split(Xtr, ytr, Xte, yte):
    fitted = fit_models(Xtr, ytr)
    rows = []
    preds = {}
    for name in MODEL_ORDER:
        pred_te = predict_model(fitted, name, Xte)
        pred_tr = predict_model(fitted, name, Xtr)
        row = metric_row(name, yte, pred_te)
        row["train_accuracy"] = float(accuracy_score(ytr, pred_tr))
        row["display"] = MODEL_LABEL[name]
        rows.append(row)
        preds[name] = pred_te
    return fitted, pd.DataFrame(rows), preds


def cross_validate(frame: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    Xdf = frame[CANDIDATES].replace([np.inf, -np.inf], np.nan)
    bucket = {name: [] for name in MODEL_ORDER}
    dropped_sets = []
    for tr_idx, te_idx in outer.split(Xdf, y):
        Xtr_df, Xte_df, dropped = prep_fold(Xdf.iloc[tr_idx], y[tr_idx], Xdf.iloc[te_idx])
        dropped_sets.append(sorted(d["dropped"] for d in dropped))
        fitted, _, _ = evaluate_split(Xtr_df.to_numpy(), y[tr_idx], Xte_df.to_numpy(), y[te_idx])
        # evaluate_split refits; collect metrics from a fresh predict to avoid holding every forest
        for name in MODEL_ORDER:
            pred = predict_model(fitted, name, Xte_df.to_numpy())
            bucket[name].append(metric_row(name, y[te_idx], pred))
        del fitted
    rows = []
    for name, items in bucket.items():
        rec = {"model": name, "display": MODEL_LABEL[name], "folds": len(items)}
        for key in ("accuracy", "precision_planet", "recall_planet", "f1_planet"):
            vals = [it[key] for it in items]
            rec[f"{key}_mean"] = float(np.mean(vals))
            rec[f"{key}_std"] = float(np.std(vals, ddof=1))
        rows.append(rec)
    return pd.DataFrame(rows), dropped_sets


def describe_root(clf: DecisionTreeClassifier, X: pd.DataFrame, y, feature_names: list[str]) -> dict:
    feat = int(clf.tree_.feature[0])
    thr = float(clf.tree_.threshold[0])
    name = feature_names[feat]
    left = X[name].to_numpy() <= thr
    packs = {}
    for side, mask in (("left", left), ("right", ~left)):
        packs[side] = {
            "n": int(mask.sum()),
            "n_fpkoi": int(((y == 0) & mask).sum()),
            "n_planet": int(((y == 1) & mask).sum()),
            "entropy": entropy(class_counts(y[mask])),
            "gini": gini_impurity(class_counts(y[mask])),
        }
    parent_h = entropy(class_counts(y))
    n = len(y)
    gain = parent_h - (packs["left"]["n"] / n) * packs["left"]["entropy"] - (
        packs["right"]["n"] / n
    ) * packs["right"]["entropy"]
    return {
        "feature": name,
        "threshold": thr,
        "parent_entropy": parent_h,
        "parent_n": int(n),
        "parent_planet": int((y == 1).sum()),
        "parent_fpkoi": int((y == 0).sum()),
        "information_gain": float(gain),
        "left_le": packs["left"],
        "right_gt": packs["right"],
        "n_leaves": int(clf.get_n_leaves()),
        "depth": int(clf.get_depth()),
    }


def manual_nb_terms(model: BinnedNB, x_row: np.ndarray, feature_names: list[str]) -> dict:
    xb = model._bin(x_row.reshape(1, -1))[0]
    Xt = model.X_bins_
    # y stored only inside sklearn; recover from class_count_ and category_count_
    classes = list(model.classes_)
    n_total = float(np.sum(model.nb_.class_count_))
    terms = []
    joint = {}
    for ci, c in enumerate(classes):
        log_joint = np.log(model.nb_.class_count_[ci] / n_total)
        pieces = []
        for j, fname in enumerate(feature_names):
            n_cat = int(model.nb_.n_categories_[j])
            count = float(model.nb_.category_count_[j][ci, int(xb[j])])
            nc = float(model.nb_.class_count_[ci])
            alpha = float(model.alpha)
            prob = (count + alpha) / (nc + alpha * n_cat)
            log_joint += np.log(prob)
            pieces.append(
                {
                    "attribute": fname,
                    "bin": int(xb[j]),
                    "count_in_class": count,
                    "class_n": nc,
                    "n_categories": n_cat,
                    "probability": prob,
                }
            )
        joint[int(c)] = {"log_joint": float(log_joint), "joint": float(np.exp(log_joint)), "terms": pieces}
    evidence = sum(v["joint"] for v in joint.values())
    for c in joint:
        joint[c]["posterior"] = joint[c]["joint"] / evidence
    pred = max(joint, key=lambda c: joint[c]["joint"])
    sk = int(model.predict(x_row.reshape(1, -1))[0])
    if pred != sk:
        raise AssertionError(f"Manual naive Bayes {pred} != sklearn {sk}")
    return {"bins": xb.tolist(), "by_class": joint, "prediction": pred}


def univariate_z(train_planets: np.ndarray, X: np.ndarray):
    mu = train_planets.mean(axis=0)
    sigma = train_planets.std(axis=0, ddof=0)
    sigma = np.where(sigma < 1e-12, np.nan, sigma)
    z = (X - mu) / sigma
    return mu, sigma, z


def run_outlier(Xtr, ytr, Xte, yte, feature_names: list[str]):
    """Fit normal-class rules on training planets. Clustering uses all training stars."""
    planet = ytr == 1
    scaler_normal = StandardScaler().fit(Xtr[planet])
    tr_n = scaler_normal.transform(Xtr[planet])
    te_s = scaler_normal.transform(Xte)
    # Distance-based: r so that about 5% of training planets fail the pi=0.05 test.
    pi = 0.05
    n_norm = len(tr_n)
    m = max(1, int(np.ceil(pi * n_norm)))
    nn = NearestNeighbors(n_neighbors=m, metric="manhattan").fit(tr_n)
    dist_m, _ = nn.kneighbors(tr_n)
    r = float(np.quantile(dist_m[:, -1], 0.95))
    te_dist, _ = nn.kneighbors(te_s, n_neighbors=min(n_norm, n_norm))
    # recount with the radius, not with a fixed neighbor count
    Dte = pairwise_distances(te_s, tr_n, metric="manhattan")
    frac = (Dte <= r).sum(axis=1) / n_norm
    dist_flag = frac <= pi

    k_lof = 20
    lof_te, lof_base = lof_novelty(tr_n, te_s, k=k_lof, metric="manhattan")
    lof_cut = float(np.quantile(lof_base["lof"], 0.95))
    lof_flag = lof_te > lof_cut
    lof_flag_gt1 = lof_te > 1.0

    mu, sigma, z_te = univariate_z(Xtr[planet], Xte)
    z_abs = np.abs(z_te)
    gauss_any = np.any(z_abs > 3, axis=1)
    # top feature filled in by caller; per-feature rates here
    per_feature = []
    for j, name in enumerate(feature_names):
        per_feature.append(
            {
                "attribute": name,
                "mu": float(mu[j]),
                "sigma": float(sigma[j]) if np.isfinite(sigma[j]) else None,
                "test_planet_flag_rate": float(np.mean(z_abs[yte == 1, j] > 3)),
                "test_fpkoi_flag_rate": float(np.mean(z_abs[yte == 0, j] > 3)),
            }
        )

    # Clustering on all training rows, Euclidean, scale fit without using labels.
    scaler_all = StandardScaler().fit(Xtr)
    tr_a = scaler_all.transform(Xtr)
    te_a = scaler_all.transform(Xte)
    best_k, best_sil, best_km = None, -1.0, None
    silhouettes = []
    for k in (2, 3, 4):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        lab = km.fit_predict(tr_a)
        if len(np.unique(lab)) < 2:
            continue
        sil = float(silhouette_score(tr_a, lab))
        silhouettes.append({"k": k, "silhouette": sil})
        if sil > best_sil:
            best_k, best_sil, best_km = k, sil, km
    assigned = best_km.predict(te_a)
    centers = best_km.cluster_centers_
    # training cluster sizes and mean distance
    tr_lab = best_km.labels_
    mean_dist = {}
    size = {}
    for c in range(best_k):
        members = tr_a[tr_lab == c]
        d = np.linalg.norm(members - centers[c], axis=1)
        mean_dist[c] = float(d.mean()) if len(d) else np.nan
        size[c] = int(len(d))
    te_d = np.linalg.norm(te_a - centers[assigned], axis=1)
    score = np.array([te_d[i] / mean_dist[assigned[i]] for i in range(len(te_a))])
    # threshold from training planets
    tr_planet_lab = tr_lab[planet]
    tr_planet_x = tr_a[planet]
    tr_pd = np.linalg.norm(tr_planet_x - centers[tr_planet_lab], axis=1)
    tr_pscore = np.array([tr_pd[i] / mean_dist[tr_planet_lab[i]] for i in range(len(tr_pd))])
    km_cut = float(np.quantile(tr_pscore, 0.95))
    small = {c for c, n in size.items() if n < 0.05 * len(tr_a)}
    km_flag = (score > km_cut) | np.array([assigned[i] in small for i in range(len(assigned))])
    contingency = pd.crosstab(
        pd.Series(ytr, name="label"),
        pd.Series(tr_lab, name="cluster"),
        dropna=False,
    )

    nn5 = NearestNeighbors(n_neighbors=5, metric="euclidean").fit(tr_a)
    d5, _ = nn5.kneighbors(tr_a)
    eps = float(np.quantile(d5[:, -1], 0.90))
    db = DBSCAN(eps=eps, min_samples=5, metric="euclidean").fit(tr_a)
    Dtr = pairwise_distances(te_a, tr_a, metric="euclidean")
    db_flag = (Dtr <= eps).sum(axis=1) < 5
    train_noise = db.labels_ == -1

    def rates(flag):
        return {
            "test_planet_flag_rate": float(np.mean(flag[yte == 1])),
            "test_fpkoi_flag_rate": float(np.mean(flag[yte == 0])),
            "n_test_planet_flagged": int(np.sum(flag[yte == 1])),
            "n_test_fpkoi_flagged": int(np.sum(flag[yte == 0])),
            "n_test_planet": int(np.sum(yte == 1)),
            "n_test_fpkoi": int(np.sum(yte == 0)),
        }

    summary = {
        "distance": {"pi": pi, "m": m, "r": r, "metric": "manhattan", **rates(dist_flag)},
        "lof": {
            "k": k_lof,
            "metric": "manhattan",
            "threshold_95": lof_cut,
            "median_test_planet": float(np.median(lof_te[yte == 1])),
            "median_test_fpkoi": float(np.median(lof_te[yte == 0])),
            **rates(lof_flag),
            "flag_rate_gt1_planet": float(np.mean(lof_flag_gt1[yte == 1])),
            "flag_rate_gt1_fpkoi": float(np.mean(lof_flag_gt1[yte == 0])),
        },
        "gaussian_any_feature": rates(gauss_any),
        "kmeans": {
            "k": best_k,
            "silhouette": best_sil,
            "silhouettes": silhouettes,
            "score_threshold_95": km_cut,
            "cluster_sizes": {str(c): size[c] for c in size},
            "small_clusters": sorted(small),
            **rates(km_flag),
        },
        "dbscan": {
            "eps": eps,
            "min_samples": 5,
            "train_noise_planet": float(np.mean(train_noise[planet])),
            "train_noise_fpkoi": float(np.mean(train_noise[~planet])),
            **rates(db_flag),
        },
    }
    return {
        "summary": summary,
        "per_feature_z": per_feature,
        "mu": mu,
        "sigma": sigma,
        "z_te": z_te,
        "lof_te": lof_te,
        "km": best_km,
        "te_a": te_a,
        "tr_a": tr_a,
        "assigned": assigned,
        "km_flag": km_flag,
        "score": score,
        "dist_flag": dist_flag,
        "lof_flag": lof_flag,
        "gauss_any": gauss_any,
        "db_flag": db_flag,
        "contingency": contingency,
        "scaler_normal": scaler_normal,
        "tr_n": tr_n,
    }


def worked_lof_points(X_scaled: np.ndarray, y, kics) -> dict:
    """Six real stars in the plane of the first two principal components."""
    pca = PCA(n_components=2, random_state=SEED)
    Z = pca.fit_transform(X_scaled)
    planet_med = np.median(Z[y == 1], axis=0)
    planet_idx = np.where(y == 1)[0]
    fp_idx = np.where(y == 0)[0]
    d_planet = np.linalg.norm(Z[planet_idx] - planet_med, axis=1)
    d_fp = np.linalg.norm(Z[fp_idx] - planet_med, axis=1)
    chosen_p = planet_idx[np.argsort(d_planet)[:4]]
    near_fp = fp_idx[np.argmin(d_fp)]
    far_fp = fp_idx[np.argmax(d_fp)]
    chosen = list(chosen_p) + [near_fp, far_fp]
    # unique, preserve order
    seen = []
    for i in chosen:
        if i not in seen:
            seen.append(int(i))
    pts = Z[seen]
    out = lof_within(pts, k=2, metric="manhattan")
    labels = []
    for i in seen:
        kind = "planet" if y[i] == 1 else "false-positive KOI"
        labels.append(f"KIC {int(kics[i])} ({kind})")
    return {
        "pca_explained": pca.explained_variance_ratio_.tolist(),
        "points": pts,
        "labels": labels,
        "y": [int(y[i]) for i in seen],
        "kics": [int(kics[i]) for i in seen],
        "lof": out["lof"],
        "lrd": out["lrd"],
        "kdist": out["kdist"],
        "neigh": out["neigh"],
        "D": out["D"],
        "top": int(np.argmax(out["lof"])),
    }


def save_cm_figure(path, rows_by_name, order):
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.4))
    for ax, name in zip(axes.ravel(), order):
        rec = rows_by_name[name]
        draw_cm(ax, rec, MODEL_LABEL[name])
    fig.suptitle("Held-out confusion matrices.  Not planet = false-positive KOI.", fontsize=13, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def draw_cm(ax, rec, title):
    ax.set_axis_off()
    tp, fn, fp, tn = rec["tp"], rec["fn"], rec["fp"], rec["tn"]
    pos, neg = tp + fn, fp + tn
    total = pos + neg
    acc = (tp + tn) / total
    cells = [
        ["", "Planet", "Not planet", "Total", "Accuracy"],
        ["Planet", f"{tp}", f"{fn}", f"{pos}", f"{tp / pos:.1%}"],
        ["Not planet", f"{fp}", f"{tn}", f"{neg}", f"{tn / neg:.1%}"],
        ["Total", f"{tp + fp}", f"{fn + tn}", f"{total}", f"{acc:.1%}"],
    ]
    table = ax.table(cellText=cells, loc="center", cellLoc="center", bbox=[0.02, 0.02, 0.96, 0.78])
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 1.8)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#b0b0b0")
        if r == 0 or c == 0:
            cell.set_facecolor("#e8eef5")
            cell.set_text_props(fontweight="medium")
        elif r == 3 or c == 4:
            cell.set_facecolor("#f7f7f7")
        else:
            cell.set_facecolor("white")
    ax.set_title(title, pad=8)


def plot_all(ctx):
    lecture_style()
    names = ctx["features"]
    # 1 correlation
    corr = ctx["corr"]
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels([short(c) for c in corr.columns], rotation=55, ha="right", fontsize=11)
    ax.set_yticklabels([short(c) for c in corr.columns], fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("Pearson correlation")
    ax.set_title("Training-set correlations before dropping redundant attributes")
    mat = corr.to_numpy()
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7, color="#111")
    fig.tight_layout()
    fig.savefig(FIG / "01_correlation.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # 2 attribute selection
    tab = ctx["attr_table"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 7), sharey=True)
    tab_s = tab.sort_values("info_gain", ascending=True)
    labels = [short(a) for a in tab_s["attribute"]]
    panels = [
        ("info_gain", "Information gain"),
        ("gain_ratio", "Gain ratio"),
        ("gini_decrease", "Gini decrease"),
    ]
    for ax, (col, title) in zip(axes, panels):
        ax.barh(labels, tab_s[col], color=PLANET_C)
        ax.set_title(title)
        ax.set_xlabel("Score of the best binary cut")
        label_bars(ax, fmt="{:.3f}", fontsize=8, horizontal=True)
    fig.suptitle("Root split on the training set (each side keeps at least 5% of the stars)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "02_attribute_selection.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # 3 tree
    clf = ctx["fitted"]["tree_entropy_pruned"]
    fig_w = max(12, min(22, clf.get_n_leaves() * 1.15))
    fig_h = max(6, min(14, clf.get_depth() * 1.35 + 1))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    plot_tree(
        clf,
        feature_names=[short(n) for n in names],
        class_names=["false-positive KOI", "planet"],
        filled=True,
        rounded=True,
        impurity=True,
        fontsize=11,
        ax=ax,
    )
    ax.set_title(
        f"Pruned entropy tree (cost-complexity alpha = {ctx['fitted']['_alpha_entropy']:.4g}, "
        f"{clf.get_n_leaves()} leaves)"
    )
    fig.tight_layout()
    fig.savefig(FIG / "03_decision_tree.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # 4 overfitting
    hold = ctx["holdout"].set_index("model")
    show = [
        "tree_entropy_unpruned",
        "tree_entropy_minleaf8",
        "tree_entropy_pruned",
        "tree_gini_pruned",
        "gaussian_nb",
        "binned_nb",
    ]
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    x = np.arange(len(show))
    w = 0.38
    ax.bar(x - w / 2, [hold.loc[m, "train_accuracy"] for m in show], w, label="Training accuracy", color=PLANET_C)
    ax.bar(x + w / 2, [hold.loc[m, "accuracy"] for m in show], w, label="Test accuracy", color=FP_C)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABEL[m] for m in show], rotation=25, ha="right")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Accuracy")
    ax.set_title("Overfitting check on the held-out split")
    ax.legend(frameon=False)
    label_bars(ax, fmt="{:.3f}", fontsize=8, horizontal=False)
    fig.tight_layout()
    fig.savefig(FIG / "04_overfitting.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # 5 confusion
    by_name = {r["model"]: r for r in ctx["holdout"].to_dict(orient="records")}
    save_cm_figure(
        FIG / "05_confusion_matrices.png",
        by_name,
        ["tree_entropy_unpruned", "tree_entropy_pruned", "gaussian_nb", "binned_nb"],
    )

    # 6 metrics
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    metrics = ["accuracy", "precision_planet", "recall_planet", "f1_planet"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F-measure"]
    x = np.arange(len(metrics))
    w = 0.18
    series = [
        ("tree_entropy_pruned", PLANET_C),
        ("gaussian_nb", "#5b8a72"),
        ("binned_nb", "#7a6a9a"),
    ]
    for i, (m, color) in enumerate(series):
        ax.bar(x + (i - 1) * w, [hold.loc[m, k] for k in metrics], w, label=MODEL_LABEL[m], color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 1.12)
    ax.set_title("Held-out scores (positive class = planet)")
    ax.legend(frameon=False, fontsize=11)
    label_bars(ax, fmt="{:.3f}", fontsize=8, horizontal=False)
    fig.tight_layout()
    fig.savefig(FIG / "06_holdout_metrics.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # 7 cv
    cv = ctx["cv"].set_index("model")
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    show_cv = show
    means = [cv.loc[m, "accuracy_mean"] for m in show_cv]
    stds = [cv.loc[m, "accuracy_std"] for m in show_cv]
    f1m = [cv.loc[m, "f1_planet_mean"] for m in show_cv]
    f1s = [cv.loc[m, "f1_planet_std"] for m in show_cv]
    x = np.arange(len(show_cv))
    ax.bar(x - w, means, w * 2, yerr=stds, capsize=3, label="Accuracy", color=PLANET_C, error_kw={"elinewidth": 1})
    ax.bar(x + w, f1m, w * 2, yerr=f1s, capsize=3, label="F-measure", color="#e1b07e", error_kw={"elinewidth": 1})
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABEL[m] for m in show_cv], rotation=25, ha="right")
    ax.set_ylim(0, 1.15)
    ax.set_title("Stratified 5-fold cross-validation (mean and standard deviation)")
    ax.legend(frameon=False)
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i - w, m + s + 0.02, f"{m:.3f}", ha="center", va="bottom", fontsize=8)
    for i, (m, s) in enumerate(zip(f1m, f1s)):
        ax.text(i + w, m + s + 0.02, f"{m:.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "07_cross_validation.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # 8 gaussian histogram of the root feature, plus per-feature flag rates
    root = ctx["root"]["feature"]
    j = names.index(root)
    mu, sigma = ctx["out"]["mu"][j], ctx["out"]["sigma"][j]
    xtr = ctx["Xtr"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    ax = axes[0]
    ax.hist(xtr[ctx["ytr"] == 1, j], bins=18, density=True, alpha=0.75, color=PLANET_C, label="Training planets")
    ax.hist(xtr[ctx["ytr"] == 0, j], bins=18, density=True, alpha=0.45, color=FP_C, label="Training false-positive KOIs")
    for v, ls in ((mu - 3 * sigma, "--"), (mu, "-"), (mu + 3 * sigma, "--")):
        ax.axvline(v, color="black", lw=1, ls=ls)
    ax.set_xlim(-0.012, 0.035)
    ax.set_xlabel(short(root))
    ax.set_ylabel("Density")
    ax.set_title(f"Gaussian check on {short(root)}")
    ax.legend(frameon=False, fontsize=11)
    ax.text(
        0.98,
        0.72,
        f"μ = {mu:.4f}\nσ = {sigma:.4f}\n±3σ = [{mu - 3 * sigma:.4f}, {mu + 3 * sigma:.4f}]\n"
        "Window stops at 0.035.\nDeeper dips are off the\naxis to the right.",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10,
    )
    ax = axes[1]
    pf = pd.DataFrame(ctx["out"]["per_feature_z"]).sort_values("test_fpkoi_flag_rate")
    ylabels = [short(a) for a in pf["attribute"]]
    ypos = np.arange(len(pf))
    ax.barh(ypos - 0.18, pf["test_planet_flag_rate"], 0.36, color=PLANET_C, label="Test planets")
    ax.barh(ypos + 0.18, pf["test_fpkoi_flag_rate"], 0.36, color=FP_C, label="Test false-positive KOIs")
    ax.set_yticks(ypos)
    ax.set_yticklabels(ylabels, fontsize=11)
    ax.set_xlabel("Fraction with |z| > 3")
    ax.set_xlim(0, 0.42)
    ax.set_title("Univariate 3-sigma flags")
    ax.legend(frameon=False, fontsize=11)
    label_bars(ax, fmt="{:.2f}", fontsize=8, horizontal=True)
    fig.tight_layout()
    fig.savefig(FIG / "08_gaussian_3sigma.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # 9 worked LOF
    w = ctx["worked_lof"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    ax = axes[0]
    show_d = np.array(w["D"], dtype=float)
    np.fill_diagonal(show_d, 0.0)
    ax.axis("off")
    cell = [[f"{v:.2f}" for v in row] for row in show_d]
    col_labels = [f"p{i+1}" for i in range(len(w['labels']))]
    table = ax.table(cellText=cell, rowLabels=col_labels, colLabels=col_labels, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 1.4)
    ax.set_title("Manhattan distance (k = 2)")
    ax = axes[1]
    pts = np.asarray(w["points"], dtype=float)
    top = int(w["top"])
    local = np.ones(len(pts), dtype=bool)
    local[top] = False
    for i, (p, yi) in enumerate(zip(pts, w["y"])):
        if i == top:
            continue
        ax.scatter(p[0], p[1], s=80, color=PLANET_C if yi == 1 else FP_C, zorder=3)
        ax.annotate(
            f"p{i+1}\nLOF {w['lof'][i]:.2f}",
            xy=(p[0], p[1]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=11,
        )
    span = pts[local]
    pad_x = max(0.05, 0.35 * (span[:, 0].max() - span[:, 0].min() + 1e-6))
    pad_y = max(0.05, 0.45 * (span[:, 1].max() - span[:, 1].min() + 1e-6))
    ax.set_xlim(span[:, 0].min() - pad_x, span[:, 0].max() + pad_x)
    ax.set_ylim(span[:, 1].min() - pad_y, span[:, 1].max() + pad_y)
    far = pts[top]
    ax.text(
        0.98,
        0.02,
        f"p{top+1} is off this window\nat ({far[0]:.0f}, {far[1]:.0f}), LOF {w['lof'][top]:.0f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=11,
    )
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.set_title("Nearby stars, same calculation")
    fig.tight_layout()
    fig.savefig(FIG / "09_lof_worked_example.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # 10 LOF scores
    fig, ax = plt.subplots(figsize=(9, 6))
    lof = ctx["out"]["lof_te"]
    yte = ctx["yte"]
    ax.boxplot(
        [lof[yte == 1], lof[yte == 0]],
        labels=["Test planets", "Test false-positive KOIs"],
        patch_artist=True,
        boxprops={"facecolor": "#e8eef5", "edgecolor": "black"},
        medianprops={"color": "black"},
    )
    thr = float(ctx["out"]["summary"]["lof"]["threshold_95"])
    ax.axhline(thr, color=FP_C, ls="--", lw=1, label=f"95th percentile of training planets = {thr:.2f}")
    med_p = float(np.median(lof[yte == 1]))
    med_f = float(np.median(lof[yte == 0]))
    ax.text(1, med_p, f" median {med_p:.2f}", va="center", ha="left", fontsize=10, color=PLANET_C)
    ax.text(2, med_f, f" median {med_f:.2f}", va="center", ha="left", fontsize=10, color=FP_C)
    ax.set_ylabel("Local outlier factor")
    ax.set_title("LOF of held-out stars (fit on training planets, k = 20)")
    ax.legend(frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "10_lof_scores.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # 11 k-means in the plane used only for display
    fig, ax = plt.subplots(figsize=(9, 7))
    pca = PCA(n_components=2, random_state=SEED)
    view = pca.fit_transform(ctx["out"]["te_a"])
    ax.scatter(view[yte == 1, 0], view[yte == 1, 1], s=22, c=PLANET_C, label="Test planet", alpha=0.85)
    ax.scatter(view[yte == 0, 0], view[yte == 0, 1], s=22, c=FP_C, label="Test false-positive KOI", alpha=0.75)
    flagged = ctx["out"]["km_flag"]
    ax.scatter(
        view[flagged, 0],
        view[flagged, 1],
        s=90,
        facecolors="none",
        edgecolors="black",
        linewidths=0.9,
        label="Flagged outlier",
    )
    n_flag_p = int(np.sum(flagged & (yte == 1)))
    n_flag_f = int(np.sum(flagged & (yte == 0)))
    ax.text(
        0.02,
        0.98,
        f"Flagged: {n_flag_p}/85 planets, {n_flag_f}/90 false-positive KOIs",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11,
    )
    ax.set_xlabel("Principal component 1 (display only)")
    ax.set_ylabel("Principal component 2 (display only)")
    ax.set_title(f"k-means outliers in the scaled feature space (k = {ctx['out']['summary']['kmeans']['k']})")
    ax.legend(frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "11_kmeans_outliers.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # 12 method comparison
    fig, ax = plt.subplots(figsize=(11, 6))
    methods = [
        ("Gaussian, any feature |z|>3", "gaussian_any_feature"),
        ("Distance, pi = 0.05", "distance"),
        ("LOF, above training 95%", "lof"),
        ("k-means score or small cluster", "kmeans"),
        ("DBSCAN neighborhood", "dbscan"),
    ]
    yp = np.arange(len(methods))
    planet_r = [ctx["out"]["summary"][k]["test_planet_flag_rate"] for _, k in methods]
    fp_r = [ctx["out"]["summary"][k]["test_fpkoi_flag_rate"] for _, k in methods]
    ax.barh(yp - 0.18, planet_r, 0.36, color=PLANET_C, label="Test planets flagged")
    ax.barh(yp + 0.18, fp_r, 0.36, color=FP_C, label="Test false-positive KOIs flagged")
    ax.set_yticks(yp)
    ax.set_yticklabels([m[0] for m in methods])
    ax.set_xlabel("Flag rate on the held-out stars")
    ax.set_xlim(0, 1.18)
    ax.set_title("Outlier rules, with planets treated as the normal class")
    ax.legend(frameon=False, fontsize=11)
    label_bars(ax, fmt="{:.3f}", fontsize=9, horizontal=True)
    fig.tight_layout()
    fig.savefig(FIG / "12_outlier_comparison.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def dataframe_for(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "hard":
        out = df[df["label"].isin([0, 1])].copy()
        out["y"] = out["label"].astype(int)
    else:
        out = df[df["label"].isin([1, 2])].copy()
        out["y"] = (out["label"] == 1).astype(int)
    return out


def holdout_task(df: pd.DataFrame, mode: str):
    frame = dataframe_for(df, mode)
    y = frame["y"].to_numpy()
    Xdf = frame[CANDIDATES].replace([np.inf, -np.inf], np.nan)
    Xtr_raw, Xte_raw, ytr, yte = train_test_split(
        Xdf, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    Xtr, Xte, dropped = prep_fold(Xtr_raw, ytr, Xte_raw)
    corr = Xtr.join(pd.Series(ytr, index=Xtr.index, name="y")).corr(method="pearson")
    # correlation of the imputed training matrix BEFORE the drop, for the figure
    imp = SimpleImputer(strategy="median")
    before = pd.DataFrame(imp.fit_transform(Xtr_raw), columns=CANDIDATES, index=Xtr_raw.index)
    corr_before = before.corr(method="pearson")
    return {
        "frame_index_train": Xtr.index,
        "frame_index_test": Xte.index,
        "Xtr": Xtr.to_numpy(),
        "Xte": Xte.to_numpy(),
        "ytr": np.asarray(ytr),
        "yte": np.asarray(yte),
        "features": list(Xtr.columns),
        "dropped": dropped,
        "corr_before": corr_before,
        "kic_test": frame.loc[Xte.index, "kic"].to_numpy(),
        "kic_train": frame.loc[Xtr.index, "kic"].to_numpy(),
        "fp_primary_test": frame.loc[Xte.index, "fp_primary"].to_numpy() if mode == "hard" else None,
        "raw_frame": frame,
    }


def outlier_versus_tree(yte, pred, features, out) -> pd.DataFrame:
    """Flag rates on planets, on false positives the tree rejects, and on those it misses."""
    yte = np.asarray(yte)
    pred = np.asarray(pred)
    depth_j = features.index("bls_depth")
    rules = {
        "Gaussian, any feature |z|>3": np.asarray(out["gauss_any"], dtype=bool),
        "Gaussian, depth |z|>3": np.abs(out["z_te"][:, depth_j]) > 3,
        "Distance, pi = 0.05": np.asarray(out["dist_flag"], dtype=bool),
        "LOF, above training 95%": np.asarray(out["lof_flag"], dtype=bool),
        "k-means score or small cluster": np.asarray(out["km_flag"], dtype=bool),
        "DBSCAN neighborhood": np.asarray(out["db_flag"], dtype=bool),
    }
    groups = {
        "test_planets": yte == 1,
        "fpkoi_tree_rejected": (yte == 0) & (pred == 0),
        "fpkoi_tree_called_planet": (yte == 0) & (pred == 1),
    }
    rows = []
    for rule, flag in rules.items():
        row = {"rule": rule}
        for name, mask in groups.items():
            n = int(mask.sum())
            k = int(np.sum(flag & mask))
            row[f"{name}_n"] = n
            row[f"{name}_flagged"] = k
            row[f"{name}_rate"] = float(k / n) if n else np.nan
        flagged_fp = flag & (yte == 0)
        n_flagged_fp = int(flagged_fp.sum())
        row["flagged_fpkoi"] = n_flagged_fp
        row["of_which_tree_already_rejected"] = int(np.sum(flagged_fp & (pred == 0)))
        row["of_which_tree_called_planet"] = int(np.sum(flagged_fp & (pred == 1)))
        rows.append(row)
    return pd.DataFrame(rows)


def plot_outlier_versus_tree(table: pd.DataFrame, path: Path):
    lecture_style()
    fig, ax = plt.subplots(figsize=(10.2, 5.6))
    y = np.arange(len(table))
    h = 0.24
    series = [
        ("test_planets_rate", "test_planets_flagged", "test_planets_n", PLANET_C, "Test planets"),
        (
            "fpkoi_tree_rejected_rate",
            "fpkoi_tree_rejected_flagged",
            "fpkoi_tree_rejected_n",
            "#5b8a72",
            "False positives the tree rejects",
        ),
        (
            "fpkoi_tree_called_planet_rate",
            "fpkoi_tree_called_planet_flagged",
            "fpkoi_tree_called_planet_n",
            FP_C,
            "False positives the tree calls planets",
        ),
    ]
    for i, (rate_col, flag_col, n_col, color, label) in enumerate(series):
        ax.barh(y + (i - 1) * h, table[rate_col], h, color=color, label=label)
        for yi, rate, flagged, n in zip(
            y + (i - 1) * h,
            table[rate_col],
            table[flag_col],
            table[n_col],
        ):
            ax.text(
                float(rate) + 0.01,
                yi,
                f"{float(rate):.2f} ({int(flagged)}/{int(n)})",
                va="center",
                ha="left",
                fontsize=8,
                color="#222",
            )
    ax.set_yticks(y)
    ax.set_yticklabels(table["rule"])
    ax.set_xlim(0, 1.35)
    ax.set_xlabel("Flag rate on the held-out stars")
    ax.set_title("Do outlier rules catch the tree's mistakes?")
    ax.legend(frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)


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
    lecture_style()
    FIG.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    check_lecture_lof()

    df = pd.read_csv(ROOT / "features_v2.csv")
    if not df["kic"].is_unique:
        raise AssertionError("Each row must be one star")
    df = df.replace([np.inf, -np.inf], np.nan)

    baseline = (
        df.groupby("label")["baseline_days"].agg(["count", "median", "mean", "min", "max"]).reset_index()
    )
    baseline.to_csv(RES / "baseline_by_label.csv", index=False)

    hard = holdout_task(df, "hard")
    fitted, holdout, preds = evaluate_split(hard["Xtr"], hard["ytr"], hard["Xte"], hard["yte"])
    holdout.to_csv(RES / "holdout_metrics.csv", index=False)

    root = describe_root(
        fitted["tree_entropy_unpruned"],
        pd.DataFrame(hard["Xtr"], columns=hard["features"]),
        hard["ytr"],
        hard["features"],
    )
    min_leaf = max(5, int(np.ceil(MIN_SIDE * len(hard["ytr"]))))
    attr = attribute_table(pd.DataFrame(hard["Xtr"], columns=hard["features"]), hard["ytr"], min_leaf)
    attr.to_csv(RES / "attribute_selection.csv", index=False)
    pd.DataFrame(hard["dropped"]).to_csv(RES / "dropped_attributes.csv", index=False)

    print("Running stratified 5-fold cross-validation on the hard task...")
    hard_frame = dataframe_for(df, "hard")
    cv, dropped_sets = cross_validate(hard_frame, hard_frame["y"].to_numpy())
    cv.to_csv(RES / "cv_metrics.csv", index=False)

    out = run_outlier(hard["Xtr"], hard["ytr"], hard["Xte"], hard["yte"], hard["features"])
    pd.DataFrame(out["per_feature_z"]).to_csv(RES / "gaussian_feature_flags.csv", index=False)
    out["contingency"].to_csv(RES / "kmeans_contingency_train.csv")

    # Worked LOF uses the normal-class scaling of the training planets, on the test stars,
    # then keeps six of them. The arithmetic is inside those six points.
    te_scaled = out["scaler_normal"].transform(hard["Xte"])
    worked = worked_lof_points(te_scaled, hard["yte"], hard["kic_test"])

    # Naive Bayes walk-through: the held-out star whose two joints are closest.
    bnb = fitted["binned_nb"]
    proba = bnb.predict_proba(hard["Xte"])
    # columns follow classes_
    gap = np.abs(proba[:, 0] - proba[:, 1])
    ex_i = int(np.argmin(gap))
    nb_ex = manual_nb_terms(bnb, hard["Xte"][ex_i], hard["features"])
    nb_ex["kic"] = int(hard["kic_test"][ex_i])
    nb_ex["actual"] = int(hard["yte"][ex_i])
    nb_ex["posterior_gap"] = float(gap[ex_i])

    # zero cells under the binned model
    zero_cells = int(sum(int(np.sum(np.asarray(c) == 0)) for c in bnb.nb_.category_count_))
    bnb_raw = BinnedNB(n_bins=4, alpha=0.0)
    bnb_raw.fit(hard["Xtr"], hard["ytr"])
    laplace_disagreements = int(np.sum(bnb_raw.predict(hard["Xte"]) != bnb.predict(hard["Xte"])))
    bin_counts = {
        name: int(n)
        for name, n in zip(hard["features"], np.atleast_1d(bnb.binner_.n_bins_))
    }

    def _jaccard(a, b, mask):
        aa = np.asarray(a, dtype=bool) & mask
        bb = np.asarray(b, dtype=bool) & mask
        union = int(np.sum(aa | bb))
        return None if union == 0 else float(np.sum(aa & bb) / union)

    fp_mask = hard["yte"] == 0
    flag_agreement = {
        "distance_lof": _jaccard(out["dist_flag"], out["lof_flag"], fp_mask),
        "distance_gaussian": _jaccard(out["dist_flag"], out["gauss_any"], fp_mask),
        "lof_gaussian": _jaccard(out["lof_flag"], out["gauss_any"], fp_mask),
        "lof_dbscan": _jaccard(out["lof_flag"], out["db_flag"], fp_mask),
    }

    err = error_by_flag(hard["fp_primary_test"], hard["yte"], preds["tree_entropy_pruned"])
    err.to_csv(RES / "errors_by_fp_primary.csv", index=False)
    rq3 = outlier_versus_tree(
        hard["yte"], preds["tree_entropy_pruned"], hard["features"], out
    )
    rq3.to_csv(RES / "outlier_versus_tree.csv", index=False)
    plot_outlier_versus_tree(rq3, FIG / "15_outlier_versus_tree.png")

    pred_table = pd.DataFrame(
        {
            "kic": hard["kic_test"],
            "actual": hard["yte"],
            "fp_primary": hard["fp_primary_test"],
        }
    )
    for name in MODEL_ORDER:
        pred_table[name] = preds[name]
    pred_table.to_csv(RES / "holdout_predictions.csv", index=False)

    print("Running the easier control: planet versus random star...")
    easy = holdout_task(df, "easy")
    _, easy_hold, _ = evaluate_split(easy["Xtr"], easy["ytr"], easy["Xte"], easy["yte"])
    easy_hold.to_csv(RES / "easy_holdout_metrics.csv", index=False)

    # Gaussian worked number: test false-positive KOI with the largest |z| on the root feature
    j = hard["features"].index(root["feature"])
    zcol = out["z_te"][:, j]
    z_i = int(np.nanargmax(np.abs(zcol)))
    gauss_ex = {
        "attribute": root["feature"],
        "mu": float(out["mu"][j]),
        "sigma": float(out["sigma"][j]),
        "kic": int(hard["kic_test"][z_i]),
        "actual": int(hard["yte"][z_i]),
        "value": float(hard["Xte"][z_i, j]),
        "z": float(zcol[z_i]),
    }

    tree_txt = export_text(
        fitted["tree_entropy_pruned"],
        feature_names=[short(n) for n in hard["features"]],
        decimals=3,
        show_weights=True,
    )
    (RES / "pruned_tree.txt").write_text(tree_txt, encoding="utf-8")

    ctx = {
        "features": hard["features"],
        "corr": hard["corr_before"],
        "attr_table": attr,
        "fitted": fitted,
        "holdout": holdout,
        "cv": cv,
        "out": out,
        "root": root,
        "worked_lof": worked,
        "Xtr": hard["Xtr"],
        "ytr": hard["ytr"],
        "yte": hard["yte"],
    }
    plot_all(ctx)

    # JSON-safe summary
    def scrub(obj):
        if isinstance(obj, dict):
            return {str(k): scrub(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [scrub(v) for v in obj]
        if isinstance(obj, np.ndarray):
            return scrub(obj.tolist())
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, float):
            return obj
        return obj

    lof_steps = []
    for i, lab in enumerate(worked["labels"]):
        lof_steps.append(
            {
                "id": f"p{i+1}",
                "label": lab,
                "y": worked["y"][i],
                "kdist": float(worked["kdist"][i]),
                "neighbors": [f"p{j+1}" for j in worked["neigh"][i]],
                "lrd": float(worked["lrd"][i]),
                "lof": float(worked["lof"][i]),
            }
        )

    summary = {
        "n_stars": int(len(df)),
        "n_hard": int((df.label.isin([0, 1])).sum()),
        "n_planet": int((df.label == 1).sum()),
        "n_fpkoi": int((df.label == 0).sum()),
        "n_random": int((df.label == 2).sum()),
        "holdout_train": int(len(hard["ytr"])),
        "holdout_test": int(len(hard["yte"])),
        "train_planet": int((hard["ytr"] == 1).sum()),
        "train_fpkoi": int((hard["ytr"] == 0).sum()),
        "test_planet": int((hard["yte"] == 1).sum()),
        "test_fpkoi": int((hard["yte"] == 0).sum()),
        "features_kept": hard["features"],
        "features_dropped": hard["dropped"],
        "cv_dropped_sets": dropped_sets,
        "root_unpruned": root,
        "alphas": {"entropy": fitted["_alpha_entropy"], "gini": fitted["_alpha_gini"]},
        "pruned_leaves": int(fitted["tree_entropy_pruned"].get_n_leaves()),
        "pruned_depth": int(fitted["tree_entropy_pruned"].get_depth()),
        "unpruned_leaves": int(fitted["tree_entropy_unpruned"].get_n_leaves()),
        "unpruned_depth": int(fitted["tree_entropy_unpruned"].get_depth()),
        "binned_zero_cells": zero_cells,
        "laplace_disagreements": laplace_disagreements,
        "bin_counts": bin_counts,
        "flag_agreement_on_test_fpkoi": flag_agreement,
        "nb_example": nb_ex,
        "gaussian_example": gauss_ex,
        "outlier": out["summary"],
        "lof_worked": lof_steps,
        "lof_pca_variance": worked["pca_explained"],
        "holdout": holdout.to_dict(orient="records"),
        "cv": cv.to_dict(orient="records"),
        "easy_holdout": easy_hold.to_dict(orient="records"),
        "easy_features": easy["features"],
        "errors_pruned_tree": err.to_dict(orient="records"),
        "outlier_versus_tree": rq3.to_dict(orient="records"),
        "uv_missing": int(df["uv_shape_ratio"].isna().sum()),
        "baseline": baseline.to_dict(orient="records"),
    }
    (RES / "summary.json").write_text(json.dumps(scrub(summary), indent=2), encoding="utf-8")
    print("Wrote figures to", FIG)
    print("Wrote results to", RES)
    print(holdout[["display", "accuracy", "precision_planet", "recall_planet", "f1_planet", "train_accuracy"]].to_string(index=False))
    print("--- CV accuracy mean ---")
    print(cv[["display", "accuracy_mean", "accuracy_std", "f1_planet_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()






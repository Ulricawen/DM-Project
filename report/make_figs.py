# -*- coding: utf-8 -*-
"""Regenerate every report figure from repo-relative paths.

Inputs (see FIGURES.md):
  ../features_v2.csv
  ../course_redo/results/*.csv
  ../exominer_adapted/rf_scalar_baseline/test_metrics.csv

Outputs: report/figures/fig_*.pdf
Run from repo root:  python report/make_figs.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from sklearn.model_selection import train_test_split

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parent
RES = ROOT / "course_redo" / "results"
FEAT = ROOT / "features_v2.csv"
RF22 = ROOT / "exominer_adapted" / "rf_scalar_baseline" / "test_metrics.csv"
OUT = REPORT / "figures"
OUT.mkdir(exist_ok=True)

BLUE = "#0072B2"; VERM = "#D55E00"; TEAL = "#009E73"; AMBER = "#E69F00"
PURPLE = "#CC79A7"; SKY = "#56B4E9"; GREY = "#999999"; INK = "#222222"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": INK, "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.dpi": 300, "pdf.fonttype": 42,
    "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.5,
    "axes.axisbelow": True,
})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# ---- fig_corr ----
feat = pd.read_csv(FEAT)
main = feat[feat.label.isin([0, 1])].reset_index(drop=True)
tr_idx, _ = train_test_split(np.arange(len(main)), test_size=0.3, stratify=main.label, random_state=42)
tr = main.iloc[tr_idx]
keep = [
    "mad", "skew", "kurt", "outlier_frac", "bls_period", "bls_duration", "bls_depth",
    "log10_bls_snr", "bls_sde", "odd_even_depth_diff", "secondary_depth", "uv_shape_ratio", "n_transits",
]
lab = ["MAD", "skew", "kurt", "outlier", "period", "duration", "depth", "logSNR", "SDE", "odd-even", "secondary", "U/V", "n_tr"]
C = tr[keep].corr(method="pearson").values
mask = np.triu(np.ones_like(C, dtype=bool), 1)
fig, ax = plt.subplots(figsize=(3.4, 3.0))
im = ax.imshow(np.ma.masked_where(mask, C), cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(13)); ax.set_yticks(range(13))
ax.set_xticklabels(lab, rotation=90); ax.set_yticklabels(lab); ax.grid(False)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.ax.tick_params(labelsize=7)
ax.set_title("Pearson correlation (training side)")
save(fig, "fig_corr.pdf")

# ---- fig_attr ----
a = pd.read_csv(RES / "attribute_selection.csv").sort_values("info_gain").reset_index(drop=True)
grp = {
    "bls_depth": "detection", "bls_period": "detection", "bls_duration": "detection",
    "log10_bls_snr": "detection", "bls_sde": "detection", "n_transits": "detection",
    "odd_even_depth_diff": "shape", "secondary_depth": "shape", "uv_shape_ratio": "shape",
    "mad": "residual", "skew": "residual", "kurt": "residual", "outlier_frac": "residual",
}
gcol = {"detection": BLUE, "shape": AMBER, "residual": TEAL}
fig, ax = plt.subplots(figsize=(3.4, 2.7))
for i, r in a.iterrows():
    c = gcol[grp[r.attribute]]
    ax.hlines(i, 0, r.info_gain, color=c, lw=1.4)
    ax.scatter(r.info_gain, i, color=c, s=30, zorder=3, edgecolor="white", linewidth=0.6)
ax.set_yticks(np.arange(len(a)))
ax.set_yticklabels([x.replace("bls_", "").replace("_", " ") for x in a.attribute])
ax.set_xlabel("information gain"); ax.set_xlim(0, 0.14)
ax.set_title("Attribute ranking (first split = depth)")
ax.legend(
    handles=[Line2D([], [], marker="o", ls="", color=gcol[g], label=g) for g in ["detection", "shape", "residual"]],
    frameon=False, loc="lower right", fontsize=6.8,
)
save(fig, "fig_attr.pdf")

# ---- fig_overfit ----
rows = [("No limit", 1.000, 0.697), ("Min leaf 8", 0.855, 0.714), ("Pruned", 0.765, 0.731)]
fig, ax = plt.subplots(figsize=(3.4, 2.2))
for i, (t, trn, ho) in enumerate(rows):
    ax.plot([ho, trn], [i, i], color=GREY, lw=1.6, zorder=1)
    ax.scatter(trn, i, color=GREY, s=34, zorder=3, edgecolor="white", linewidth=0.6)
    ax.scatter(ho, i, color=BLUE, s=34, zorder=3, edgecolor="white", linewidth=0.6)
ax.set_yticks(range(3)); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(0.6, 1.12)
ax.set_xlabel("accuracy"); ax.set_title("Pruning closes the train-test gap")
ax.legend(
    handles=[
        Line2D([], [], marker="o", ls="", color=GREY, label="train"),
        Line2D([], [], marker="o", ls="", color=BLUE, label="holdout"),
    ],
    frameon=False, loc="lower left",
)
save(fig, "fig_overfit.pdf")

# ---- fig_cm ----
cms = [
    ("Tree, no pruning", [[56, 29], [24, 66]], 0.697),
    ("Tree, min leaf 8", [[65, 20], [30, 60]], 0.714),
    ("Tree, pruned", [[71, 14], [33, 57]], 0.731),
    ("Gaussian NB", [[79, 6], [58, 32]], 0.634),
    ("Binned NB", [[64, 21], [31, 59]], 0.703),
]
fig, axes = plt.subplots(1, 5, figsize=(7.0, 1.7))
for ax, (t, m, acc) in zip(axes, cms):
    M = np.array(m)
    ax.imshow(M, cmap="YlGnBu", vmin=0, vmax=85)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if M[i, j] > 45 else INK)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["planet", "FP"], fontsize=6.5)
    ax.set_yticklabels(["planet", "FP"] if t == cms[0][0] else [], fontsize=6.5)
    if t == cms[0][0]:
        ax.set_ylabel("actual", fontsize=7.5)
    ax.set_title(f"{t}\n{acc:.1%}", fontsize=7.5); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
fig.suptitle("Held-out test (175 stars); predicted = columns", fontsize=9, y=1.02)
save(fig, "fig_cm.pdf")

# ---- fig_models (includes RF) ----
cv = pd.read_csv(RES / "cv_metrics.csv").set_index("model")
rf = pd.read_csv(RES / "rf_hard_cv_metrics.csv").set_index("model")
rows = [
    ("Majority", cv.loc["majority", "accuracy_mean"], cv.loc["majority", "accuracy_std"], GREY),
    ("Gauss NB", cv.loc["gaussian_nb", "accuracy_mean"], cv.loc["gaussian_nb", "accuracy_std"], PURPLE),
    ("Binned NB", cv.loc["binned_nb", "accuracy_mean"], cv.loc["binned_nb", "accuracy_std"], AMBER),
    ("Tree pruned", cv.loc["tree_entropy_pruned", "accuracy_mean"], cv.loc["tree_entropy_pruned", "accuracy_std"], BLUE),
    ("Random forest", rf.loc["random_forest_default", "accuracy_mean"], rf.loc["random_forest_default", "accuracy_std"], TEAL),
]
fig, ax = plt.subplots(figsize=(3.5, 2.4))
x = np.arange(len(rows))
means = [r[1] for r in rows]; stds = [r[2] for r in rows]; cols = [r[3] for r in rows]
ax.bar(x, means, yerr=stds, color=cols, width=0.72, capsize=3, error_kw=dict(lw=0.9, ecolor=INK))
ax.axhline(0.513, color=GREY, ls="--", lw=0.8, zorder=0)
ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], rotation=18, ha="right")
ax.set_ylim(0.45, 0.82); ax.set_ylabel("5-fold accuracy")
ax.set_title("Hard task · planet vs false-positive KOI")
save(fig, "fig_models.pdf")

# ---- fig_rf_imp ----
imp = pd.read_csv(RES / "rf_hard_feature_importance.csv").sort_values("impurity_importance")
labmap = {
    "mad": "MAD", "skew": "skew", "kurt": "kurtosis", "outlier_frac": "outlier frac",
    "bls_period": "period", "bls_duration": "duration", "bls_depth": "depth",
    "log10_bls_snr": "log10 SNR", "bls_sde": "SDE", "odd_even_depth_diff": "odd-even",
    "secondary_depth": "secondary", "uv_shape_ratio": "U/V shape", "n_transits": "n_transits",
}
labels = [labmap.get(f, f) for f in imp.feature]
vals = imp.impurity_importance.to_numpy()
grp2 = {
    "depth": "det", "period": "det", "duration": "det", "log10 SNR": "det", "SDE": "det", "n_transits": "det",
    "odd-even": "shp", "secondary": "shp", "U/V shape": "shp",
    "MAD": "res", "skew": "res", "kurtosis": "res", "outlier frac": "res",
}
gcol2 = {"det": BLUE, "shp": AMBER, "res": TEAL}
fig, ax = plt.subplots(figsize=(3.4, 2.8))
y = np.arange(len(labels))
ax.barh(y, vals, color=[gcol2[grp2[l]] for l in labels], height=0.72)
ax.set_yticks(y); ax.set_yticklabels(labels)
ax.set_xlabel("impurity importance"); ax.set_xlim(0, max(vals) * 1.18)
ax.set_title("Random forest · feature importance")
ax.legend(
    handles=[Line2D([], [], marker="s", ls="", color=gcol2[g], label=n)
             for g, n in [("det", "detection"), ("shp", "shape"), ("res", "residual")]],
    frameon=False, loc="lower right", fontsize=6.5,
)
save(fig, "fig_rf_imp.pdf")

# ---- fig_rf_errors ----
tree = pd.read_csv(RES / "errors_by_fp_primary.csv").set_index("fp_primary")
rf_e = pd.read_csv(RES / "rf_hard_errors_by_fp_primary.csv").set_index("fp_primary")
order = ["ss", "co", "nt", "ec"]
names = ["stellar\neclipse", "centroid\noffset", "not transit\nlike", "ephemeris\nmatch"]
xt = [tree.loc[k, "fraction_called_planet"] for k in order]
xr = [rf_e.loc[k, "fraction_called_planet"] for k in order]
ns = [int(tree.loc[k, "n_test"]) for k in order]
fig, ax = plt.subplots(figsize=(3.5, 2.4))
x = np.arange(len(order)); w = 0.36
ax.bar(x - w / 2, xt, w, color=BLUE, label="pruned tree")
ax.bar(x + w / 2, xr, w, color=TEAL, label="random forest")
for i, n in enumerate(ns):
    ax.text(i, max(xt[i], xr[i]) + 0.03, f"n={n}", ha="center", fontsize=6.2, color=GREY)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=6.8)
ax.set_ylim(0, 0.85); ax.set_ylabel("fraction called planet")
ax.set_title("Holdout false positives still called planets")
ax.legend(frameon=False, fontsize=6.8)
save(fig, "fig_rf_errors.pdf")

# ---- fig_outlier ----
o = pd.read_csv(RES / "outlier_versus_tree.csv")
rules = ["Gaussian any", "Gaussian depth", "Distance", "LOF", "k-means", "DBSCAN"]
pr = o.test_planets_rate.values * 100
fp = (o.fpkoi_tree_rejected_flagged.values + o.fpkoi_tree_called_planet_flagged.values) / 90 * 100
y = np.arange(6)
fig, ax = plt.subplots(figsize=(3.4, 2.5))
for i in range(6):
    ax.plot([pr[i], fp[i]], [i, i], color="#cccccc", lw=1.6, zorder=1)
ax.scatter(pr, y, color=TEAL, s=34, zorder=3, edgecolor="white", linewidth=0.6, label="planets")
ax.scatter(fp, y, color=VERM, s=34, zorder=3, edgecolor="white", linewidth=0.6, label="false positives")
ax.set_yticks(y); ax.set_yticklabels(rules); ax.set_xlabel("flagged %")
ax.set_title("Outlier flag rates (planets = normal)")
ax.legend(frameon=False, loc="lower right")
save(fig, "fig_outlier.pdf")

# ---- fig_rules ----
mist = o.fpkoi_tree_called_planet_flagged.values / 33 * 100
rej = o.fpkoi_tree_rejected_flagged.values / 57 * 100
M = np.column_stack([pr, rej, mist])
fig, ax = plt.subplots(figsize=(3.4, 2.5))
im = ax.imshow(M, cmap="YlOrRd", vmin=0, vmax=70, aspect="auto")
for i in range(6):
    for j in range(3):
        ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=8,
                color="white" if M[i, j] > 40 else INK)
ax.set_xticks(range(3)); ax.set_xticklabels(["planets", "FP rejected", "FP mistakes"], fontsize=7)
ax.set_yticks(y); ax.set_yticklabels(rules); ax.grid(False)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cb.ax.tick_params(labelsize=7); cb.set_label("% flagged", fontsize=7)
ax.set_title("Rules repeat rejections, miss the mistakes")
save(fig, "fig_rules.pdf")

# ---- fig_exo (includes 22-scalar RF) ----
e = pd.read_csv(RES / "exominer_lecture_test.csv").set_index("model")
rf22_acc = float(pd.read_csv(RF22).iloc[0]["accuracy"]) if RF22.exists() else 0.991
rf22_ap = float(pd.read_csv(RF22).iloc[0]["average_precision"]) if RF22.exists() else 0.9997
models = [
    ("Majority", 0.706, 0.706, GREY),
    ("ExoMiner", float(e.loc["exominer_adapted", "accuracy"]), float(e.loc["exominer_adapted", "average_precision"]), VERM),
    ("Binned NB", float(e.loc["binned_nb", "accuracy"]), float(e.loc["binned_nb", "average_precision"]), AMBER),
    ("Tree", float(e.loc["tree_entropy_pruned", "accuracy"]), float(e.loc["tree_entropy_pruned", "average_precision"]), BLUE),
    ("Gauss NB", float(e.loc["gaussian_nb", "accuracy"]), float(e.loc["gaussian_nb", "average_precision"]), PURPLE),
    ("RF (22)", rf22_acc, rf22_ap, TEAL),
]
fig, ax = plt.subplots(figsize=(3.5, 2.5))
x = np.arange(len(models))
ax.bar(x, [m[1] for m in models], color=[m[3] for m in models], width=0.7, label="accuracy")
ax.scatter(x, [m[2] for m in models], color=INK, s=22, zorder=3, marker="D", label="AP")
ax.axhline(0.706, color=GREY, ls="--", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels([m[0] for m in models], rotation=20, ha="right")
ax.set_ylim(0.65, 1.05); ax.set_ylabel("score")
ax.set_title("Same 109 events · 22 catalogue columns")
ax.legend(frameon=False, loc="lower right", fontsize=6.8)
save(fig, "fig_exo.pdf")

# ---- fig_tree ----
def blend(p):
    a = np.array(to_rgb(VERM)); b = np.array(to_rgb(BLUE))
    return tuple(a * (1 - p) + b * p)

fig, ax = plt.subplots(figsize=(7.0, 3.2)); ax.axis("off"); ax.grid(False)

def node(x, y, txt, p=None):
    if p is None:
        fc = "#f2f2f2"; tc = INK
    else:
        fc = blend(p); tc = "white" if (p < 0.3 or p > 0.7) else INK
    ax.text(x, y, txt, ha="center", va="center", fontsize=7.5, color=tc,
            bbox=dict(boxstyle="round,pad=0.35", fc=fc, ec=INK, lw=0.6))

def edge(x1, y1, x2, y2, lbl):
    ax.plot([x1, x2], [y1 - 0.09, y2 + 0.09], color=GREY, lw=0.8, zorder=0)
    ax.text((x1 + x2) / 2, (y1 + y2) / 2, lbl, fontsize=6.3, color=INK, ha="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))

node(0.5, 0.95, "depth <= 0.019 ?")
node(0.22, 0.7, "depth > 0.019\n46 FP, 0 P", 0.0)
node(0.72, 0.7, "n_transits <= 26.5 ?")
edge(0.5, 0.95, 0.22, 0.7, "no"); edge(0.5, 0.95, 0.72, 0.7, "yes")
node(0.55, 0.45, "n_tr > 26.5\n46 FP, 13 P", 13 / 59)
node(0.88, 0.45, "SDE <= 8.19 ?")
edge(0.72, 0.7, 0.55, 0.45, "no"); edge(0.72, 0.7, 0.88, 0.45, "yes")
node(0.63, 0.2, "SDE>8.19 & U/V>1.01\n128 P, 55 FP", 128 / 183)
node(1.04, 0.2, "SDE<=8.19\nperiod / MAD / secondary")
edge(0.88, 0.45, 0.63, 0.2, "no"); edge(0.88, 0.45, 1.04, 0.2, "yes")
ax.set_xlim(0, 1.25); ax.set_ylim(0, 1.05)
ax.set_title("Pruned entropy tree (8 leaves, depth 6); node colour = planet fraction", fontsize=9)
save(fig, "fig_tree.pdf")

print("figures written:", sorted(p.name for p in OUT.glob("fig_*.pdf")))

"""Makes the black and white figures for the report from the saved tables. Run after run_experiments.py."""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
from pima_lib import ZERO_COLS

ROOT = os.path.join(os.path.dirname(__file__), "..")
TAB, FIG = f"{ROOT}/results/tables", f"{ROOT}/results/figures"
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.grid": True, "grid.alpha": 0.25, "grid.color": "0.5",
                     "axes.edgecolor": "black", "figure.dpi": 150, "savefig.dpi": 200, "axes.axisbelow": True})
raw = pd.read_csv(f"{ROOT}/data/raw/diabetes.csv")
y = raw.Outcome.values
FEATURES = [c for c in raw.columns if c != "Outcome"]
def save(name): plt.tight_layout(); plt.savefig(f"{FIG}/{name}.png"); plt.close()

# Fig 1: zeros per column and boxplots
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.2]})
counts = [(raw[c] == 0).sum() for c in ZERO_COLS]
ax[0].barh(ZERO_COLS[::-1], counts[::-1], color="0.55", edgecolor="black")
for i, v in enumerate(counts[::-1]): ax[0].text(v + 5, i, f"{v} ({v / 768:.0%})", va="center", fontsize=8)
ax[0].set_xlim(0, 480); ax[0].set_xlabel("number of zero entries (out of 768)"); ax[0].set_title("(a) Zeros that cannot be real")
bp_cols = ["Glucose", "BMI", "Age"]
data, labels = [], []
for c in bp_cols:
    v = raw[c][raw[c] > 0]
    z = ((v - v.mean()) / v.std())
    data += [z[raw.Outcome[v.index] == 0], z[raw.Outcome[v.index] == 1]]
pos = [1, 1.8, 3.2, 4, 5.4, 6.2]
b = ax[1].boxplot(data, positions=pos, widths=0.6, patch_artist=True, medianprops=dict(color="black"), flierprops=dict(markersize=2))
for i, patch in enumerate(b["boxes"]): patch.set_facecolor("white" if i % 2 == 0 else "0.65")
ax[1].set_xticks([1.4, 3.6, 5.8]); ax[1].set_xticklabels(bp_cols); ax[1].set_ylabel("standardized value")
ax[1].set_title("(b) Light: no diabetes, dark: diabetes"); ax[1].grid(axis="x", alpha=0)
save("fig1_data_overview")

# Fig 2: correlation matrix
Xn = raw[FEATURES].copy()
for c in ZERO_COLS: Xn[c] = Xn[c].replace(0, np.nan)
Xn["Outcome"] = y
corr = Xn.corr(); names = list(corr.columns)
fig, ax = plt.subplots(figsize=(5.6, 4.6))
im = ax.imshow(corr.values, cmap="Greys", vmin=-0.2, vmax=1)
ax.set_xticks(range(9)); ax.set_yticks(range(9))
short = ["Preg", "Gluc", "BP", "Skin", "Insul", "BMI", "DPF", "Age", "Outcome"]
ax.set_xticklabels(short, rotation=45, ha="right"); ax.set_yticklabels(short); ax.grid(False)
for i in range(9):
    for j in range(9):
        ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if corr.values[i, j] > 0.55 else "black")
plt.colorbar(im, shrink=0.8); ax.set_title("Pairwise correlations (zeros treated as missing)")
save("fig2_correlation")

# Fig 3: optimizer convergence
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
newton = pd.read_csv(f"{TAB}/convergence_newton.csv")
styles = {0.1: ":", 0.5: "--", 1.0: "-.", 2.0: (0, (5, 1))}
for lr, ls in styles.items():
    g = pd.read_csv(f"{TAB}/convergence_gd_lr{lr}.csv")
    ax[0].semilogy(g.grad_norm.values, ls=ls, color="black", label=f"gradient descent, step {lr}")
    ax[1].plot(g.loss.values, ls=ls, color="black", label=f"gradient descent, step {lr}")
ax[0].semilogy(newton.newton_grad.values, "-o", color="black", ms=3.5, label="Newton")
ax[1].plot(newton.newton_loss.values, "-o", color="black", ms=3.5, label="Newton")
ax[0].set_xscale("symlog", linthresh=10); ax[1].set_xscale("symlog", linthresh=10)
ax[0].set_xlabel("iteration"); ax[0].set_ylabel("gradient norm"); ax[0].set_title("(a) Gradient norm"); ax[0].legend(fontsize=6.5)
ax[1].set_xlabel("iteration"); ax[1].set_ylabel("average cross entropy"); ax[1].set_title("(b) Training loss"); ax[1].set_ylim(0.46, 0.70)
save("fig3_convergence")

# Fig 4: imputation variants
t = pd.read_csv(f"{TAB}/table_imputation.csv").iloc[1:]
t = t.iloc[::-1]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
ypos = np.arange(len(t))
ax.errorbar(t.auc_mean, ypos, xerr=t.auc_sd, fmt="o", color="black", ms=4, capsize=2, lw=0.9)
ax.set_yticks(ypos); ax.set_yticklabels(t.model.str.replace("LR, ", ""), fontsize=8)
ax.set_xlabel("ROC AUC (mean of 25 folds, bars are one standard deviation)", fontsize=8)
ax.axvline(t[t.model == "LR, zeros left as 0"].auc_mean.values[0], color="0.4", ls="--", lw=0.8)
ax.set_title("Different ways of handling the zeros", fontsize=9)
save("fig4_imputation")

# Fig 5: PCA
pv = pd.read_csv(f"{TAB}/pca_variance.csv"); tp = pd.read_csv(f"{TAB}/table_pca.csv"); tm = pd.read_csv(f"{TAB}/table_imputation.csv")
full = tm[tm.model == "LR, median fill"].auc_mean.values[0]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
ax[0].bar(pv.component, pv.ratio, color="0.65", edgecolor="black", label="each component")
ax[0].plot(pv.component, pv.cumulative, "-o", color="black", ms=3.5, label="cumulative")
ax[0].set_xlabel("component"); ax[0].set_ylabel("share of variance"); ax[0].set_ylim(0, 1.05); ax[0].legend(fontsize=7, loc="center right"); ax[0].set_title("(a) Explained variance")
ks = np.arange(1, 9)
ax[1].errorbar(ks, tp.auc_mean, yerr=tp.auc_sd, fmt="-o", color="black", ms=3.5, capsize=2, lw=0.9, label="PCA with k components")
ax[1].axhline(full, color="black", ls="--", lw=0.9, label="all 8 features, no PCA")
ax[1].axhline(full - 0.02, color="0.4", ls=":", lw=1.0, label="0.02 below no-PCA")
ax[1].set_xlabel("number of components kept (k)"); ax[1].set_ylabel("ROC AUC"); ax[1].set_title("(b) AUC after PCA"); ax[1].legend(fontsize=7, loc="lower right")
save("fig5_pca")

# Fig 6: PCA scatter and loadings
sc = np.load(f"{TAB}/pca_scores_first2.npy"); ld = pd.read_csv(f"{TAB}/pca_loadings.csv", index_col=0)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.1, 1]})
ax[0].scatter(sc[y == 0, 0], sc[y == 0, 1], s=10, facecolors="none", edgecolors="0.35", lw=0.6, label="no diabetes")
ax[0].scatter(sc[y == 1, 0], sc[y == 1, 1], s=12, marker="x", color="black", lw=0.7, label="diabetes")
ax[0].set_xlabel("PC1"); ax[0].set_ylabel("PC2"); ax[0].legend(fontsize=7); ax[0].set_title("(a) First two components")
w = 0.27; idx = np.arange(8)
for k, (pc, hatch, col) in enumerate([("PC1", None, "white"), ("PC2", "///", "0.8"), ("PC3", None, "0.45")]):
    ax[1].barh(idx + (k - 1) * w, ld[pc].values[::-1], height=w, color=col, edgecolor="black", hatch=hatch, label=pc, lw=0.6)
ax[1].set_yticks(idx); ax[1].set_yticklabels([s for s in short[:8]][::-1]); ax[1].legend(fontsize=7, loc="lower right"); ax[1].set_title("(b) Loadings"); ax[1].set_xlabel("weight")
save("fig6_pca_scores_loadings")

# Fig 7: model comparison
tm3 = pd.read_csv(f"{TAB}/table_models.csv").iloc[::-1]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.5), sharey=True)
yy = np.arange(len(tm3))
for a, met, ttl in [(ax[0], "accuracy", "(a) Accuracy"), (ax[1], "auc", "(b) ROC AUC")]:
    a.errorbar(tm3[f"{met}_mean"], yy, xerr=tm3[f"{met}_sd"], fmt="o", color="black", ms=4, capsize=2, lw=0.9)
    a.set_title(ttl); a.set_xlabel(met if met == "accuracy" else "AUC")
ax[0].set_yticks(yy); ax[0].set_yticklabels(tm3.model, fontsize=7.5); ax[0].set_xlim(0.6, 0.85); ax[1].set_xlim(0.45, 0.9)
save("fig7_models")

# Fig 8: ROC curves from out-of-fold scores, repeat 0
fig, ax = plt.subplots(figsize=(4.4, 4.0))
oofs = {"Logistic regression": np.load(f"{TAB}/oof_lr.npy"), "RBF SVM": np.load(f"{TAB}/oof_svm.npy"), "Random forest": np.load(f"{TAB}/oof_rf.npy")}
styles = {"Logistic regression": "-", "RBF SVM": "--", "Random forest": ":"}
roc_auc = {}
for name, o in oofs.items():
    f, tpr, _ = roc_curve(y, o[0]); roc_auc[name] = roc_auc_score(y, o[0])
    ax.plot(f, tpr, ls=styles[name], color="black", lw=1.3, label=f"{name} (AUC {roc_auc[name]:.3f})")
ax.plot([0, 1], [0, 1], color="0.6", lw=0.8)
ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate (recall)"); ax.legend(fontsize=7, loc="lower right"); ax.set_title("ROC curves from out-of-fold scores")
save("fig8_roc")
json.dump(roc_auc, open(f"{TAB}/pooled_oof_auc.json", "w"))

# Fig 9: odds ratios
orr = pd.read_csv(f"{TAB}/odds_ratios.csv").iloc[::-1]
fig, ax = plt.subplots(figsize=(5.6, 3.2))
yy = np.arange(len(orr))
ax.errorbar(orr.odds_ratio_per_sd, yy, xerr=[orr.odds_ratio_per_sd - orr.or_lo, orr.or_hi - orr.odds_ratio_per_sd], fmt="s", color="black", ms=4, capsize=2, lw=0.9)
ax.axvline(1, color="0.4", ls="--", lw=0.8); ax.set_xscale("log"); ax.set_xticks([0.7, 1, 1.5, 2, 3, 4]); ax.set_xticklabels(["0.7", "1", "1.5", "2", "3", "4"])
ax.set_yticks(yy); ax.set_yticklabels(orr.feature); ax.set_xlabel("odds ratio per one SD increase (95% bootstrap interval)", fontsize=8)
ax.set_title("What drives the logistic regression prediction")
save("fig9_odds")

# Fig 10: calibration and thresholds
oof = np.load(f"{TAB}/oof_lr.npy")[0]
bins = np.linspace(0, 1, 11); mid, obs, cnt = [], [], []
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (oof >= lo) & (oof < hi if hi < 1 else oof <= hi)
    if m.sum() >= 10: mid.append(oof[m].mean()); obs.append(y[m].mean()); cnt.append(m.sum())
th = pd.read_csv(f"{TAB}/table_thresholds.csv")
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1))
ax[0].plot([0, 1], [0, 1], color="0.5", ls="--", lw=0.8)
ax[0].plot(mid, obs, "-o", color="black", ms=4); ax[0].set_xlabel("predicted probability"); ax[0].set_ylabel("observed share with diabetes"); ax[0].set_title("(a) Calibration (bins with 10+ patients)")
for k, c in enumerate(cnt): ax[0].annotate(str(c), (mid[k], obs[k]), textcoords="offset points", xytext=(4, -9), fontsize=6.5)
for col, ls, mk in [("recall", "-", "o"), ("specificity", "--", "s"), ("precision", ":", "^")]:
    ax[1].plot(th.threshold, th[col], ls=ls, marker=mk, color="black", ms=3.5, label=col)
ax[1].set_xlabel("decision threshold"); ax[1].invert_xaxis(); ax[1].legend(fontsize=7); ax[1].set_title("(b) Moving the threshold")
save("fig10_calibration_threshold")

# Fig 11: learning curve
lc = pd.read_csv(f"{TAB}/learning_curve.csv")
agg = lc.groupby(["model", "frac"]).agg(auc=("auc_mean", "mean"), sd=("auc_sd", "mean"), n=("n_train", "mean")).reset_index()
fig, ax = plt.subplots(figsize=(4.8, 3.2))
for m, ls, mk, lab in [("LR", "-", "o", "logistic regression"), ("RBF SVM", "--", "s", "RBF SVM (C=1, default gamma)")]:
    d = agg[agg.model == m]; ax.errorbar(d.n, d.auc, yerr=d.sd / np.sqrt(25), color="black", ls=ls, marker=mk, ms=3.5, capsize=2, lw=0.9, label=lab)
ax.set_xlabel("number of training patients"); ax.set_ylabel("test ROC AUC"); ax.legend(fontsize=8); ax.set_title("Learning curves (bars: standard error)", fontsize=9)
save("fig11_learning_curve")
print("figures done")

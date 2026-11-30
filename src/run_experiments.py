"""Runs every experiment for the MAT 422 final project and saves tables to results/tables.

Usage (from the repo root):  python src/run_experiments.py
All randomness uses fixed seeds, so the numbers can be reproduced.
"""
import json, os, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, recall_score, precision_score, brier_score_loss
from sklearn.model_selection import RepeatedStratifiedKFold, GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
sys.path.insert(0, os.path.dirname(__file__))
from pima_lib import MyLogReg, pca_svd, nadeau_bengio, ZERO_COLS, sigmoid, log_loss_mean

warnings.filterwarnings("ignore")
ROOT = os.path.join(os.path.dirname(__file__), "..")
TAB = os.path.join(ROOT, "results", "tables")
os.makedirs(TAB, exist_ok=True)
SEED = 42
t0 = time.time()
LOG = open(os.path.join(ROOT, "results", "run_log.txt"), "w")
def say(*a):
    s = " ".join(str(x) for x in a)
    print(s); LOG.write(s + "\n"); LOG.flush()

raw = pd.read_csv(os.path.join(ROOT, "data", "raw", "diabetes.csv"))
FEATURES = [c for c in raw.columns if c != "Outcome"]
y = raw["Outcome"].values
X_zero = raw[FEATURES].copy()                      # zeros left as they are
X_nan = raw[FEATURES].copy()
for c in ZERO_COLS:
    X_nan[c] = X_nan[c].replace(0, np.nan)         # zeros treated as missing
say("rows", len(raw), "positives", int(y.sum()), "negatives", int((1 - y).sum()))
say("zeros per column:", {c: int((raw[c] == 0).sum()) for c in ZERO_COLS})
say("rows with at least one impossible zero:", int((raw[ZERO_COLS] == 0).any(axis=1).sum()))

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
SPLITS = list(cv.split(X_zero, y))
J = len(SPLITS)
n_train, n_test = len(SPLITS[0][0]), len(SPLITS[0][1])
say("folds:", J, "train size", n_train, "test size", n_test)

def score_of(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)

def evaluate(pipe, X, name, keep_oof=False):
    """Fit on each training fold, score on the matching test fold. Same folds for every model."""
    rows, oof = [], np.zeros((5, len(y))) if keep_oof else None
    for k, (tr, te) in enumerate(SPLITS):
        m = clone(pipe).fit(X.iloc[tr], y[tr])
        s = score_of(m, X.iloc[te]); pred = m.predict(X.iloc[te])
        r = dict(model=name, fold=k, accuracy=accuracy_score(y[te], pred), auc=roc_auc_score(y[te], s),
                 f1=f1_score(y[te], pred), recall=recall_score(y[te], pred),
                 precision=precision_score(y[te], pred, zero_division=0))
        if hasattr(m, "predict_proba"):
            r["brier"] = brier_score_loss(y[te], s)
        rows.append(r)
        if keep_oof:
            oof[k // 5, te] = s          # repeat index = k // 5 (5 folds per repeat)
    df = pd.DataFrame(rows)
    return (df, oof) if keep_oof else df

def summarize(dfs):
    big = pd.concat(dfs)
    cols = [c for c in ["accuracy", "auc", "f1", "recall", "precision", "brier"] if c in big]
    g = big.groupby("model", sort=False)[cols]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd"))
    return out

def paired(a, b, label):
    """Paired comparison of AUC and accuracy for two result frames (b minus a) with the corrected test."""
    res = {"comparison": label}
    for met in ["auc", "accuracy"]:
        d = b[met].values - a[met].values
        m, se, t, p, ci = nadeau_bengio(d, n_train, n_test)
        res.update({f"{met}_diff": m, f"{met}_lo": ci[0], f"{met}_hi": ci[1], f"{met}_p": p,
                    f"{met}_folds_better": float(np.mean(d > 0))})
    return res

def lr_pipe(imputer=None, scaler=True, model=None, indicator=False, order="impute_first"):
    steps = []
    if imputer == "median": steps.append(("imp", SimpleImputer(strategy="median", add_indicator=indicator)))
    elif imputer == "mean": steps.append(("imp", SimpleImputer(strategy="mean", add_indicator=indicator)))
    if scaler: steps.append(("sc", StandardScaler()))
    if imputer == "knn": steps.append(("imp", KNNImputer(n_neighbors=5)))
    steps.append(("clf", model if model is not None else MyLogReg("newton")))
    return Pipeline(steps)

# ---------------------------------------------------------------- 0. sanity: my logistic regression vs scikit-learn
say("\n== 0. checks on my logistic regression ==")
Xs = StandardScaler().fit_transform(X_zero.values)
mine_n = MyLogReg("newton", record=True).fit(Xs, y)
sk = LogisticRegression(penalty=None, tol=1e-12, max_iter=10000).fit(Xs, y)
say("Newton iterations:", mine_n.n_iter_, " max |coef diff| vs sklearn:", float(np.abs(mine_n.coef_ - sk.coef_[0]).max()),
    " intercept diff:", float(abs(mine_n.intercept_ - sk.intercept_[0])))
conv = {}
for lr in [0.1, 0.5, 1.0, 2.0]:
    g = MyLogReg("gd", lr=lr, max_iter=200000, tol=1e-8, record=True).fit(Xs, y)
    conv[lr] = g
    say(f"GD lr={lr}: iterations {g.n_iter_}, max |coef diff| vs Newton {np.abs(g.coef_ - mine_n.coef_).max():.2e}")
# conditioning: raw vs standardized
def hess(X):
    X1 = np.hstack([np.ones((len(X), 1)), X]); b = MyLogReg("newton").fit(X, y)
    p = sigmoid(X1 @ np.r_[b.intercept_, b.coef_]); H = (X1 * (p * (1 - p))[:, None]).T @ X1 / len(X)
    ev = np.linalg.eigvalsh(H); return ev.max() / ev.min(), ev
raw_X = X_zero.values.astype(float)
kappa_raw, _ = hess(raw_X)
kappa_std, ev_std = hess(Xs)
say("Hessian condition number, raw features:", kappa_raw, " standardized:", kappa_std, " min eigenvalue standardized:", ev_std.min())
g_raw = MyLogReg("gd", lr=1e-4, max_iter=200000, tol=1e-6).fit(raw_X, y)
say("GD on raw (unscaled) features, lr 1e-4: iterations", g_raw.n_iter_, "(cap 200000), final grad tol 1e-6")
pd.DataFrame({"newton_loss": pd.Series([h[0] for h in mine_n.history_]),
              "newton_grad": pd.Series([h[1] for h in mine_n.history_])}).to_csv(f"{TAB}/convergence_newton.csv", index=False)
for lr, g in conv.items():
    pd.DataFrame(g.history_, columns=["loss", "grad_norm"]).to_csv(f"{TAB}/convergence_gd_lr{lr}.csv", index=False)
json.dump({"newton_iter": mine_n.n_iter_, "kappa_raw": kappa_raw, "kappa_std": kappa_std,
           "gd_iters": {str(k): v.n_iter_ for k, v in conv.items()}, "gd_raw_iters": g_raw.n_iter_,
           "coef_diff_newton_sk": float(np.abs(mine_n.coef_ - sk.coef_[0]).max())}, open(f"{TAB}/optimizer_checks.json", "w"))

# fold-by-fold agreement
agree = []
for tr, te in SPLITS[:25]:
    p = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    Xtr = p.fit_transform(X_nan.iloc[tr]); Xte = p.transform(X_nan.iloc[te])
    a = MyLogReg("newton").fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
    b = LogisticRegression(penalty=None, tol=1e-12, max_iter=10000).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
    agree.append(np.abs(a - b).max())
say("largest probability difference between my Newton fit and sklearn over 25 folds:", max(agree))

# ---------------------------------------------------------------- 1. baseline and logistic regression variants (RQ1)
say("\n== 1. baseline and imputation variants (RQ1) ==")
res = {}
res["Baseline (majority class)"] = evaluate(Pipeline([("clf", DummyClassifier(strategy="most_frequent"))]), X_zero, "Baseline (majority class)")
res["LR, zeros left as 0"] = evaluate(lr_pipe(None), X_zero, "LR, zeros left as 0")
res["LR, median fill"] = evaluate(lr_pipe("median"), X_nan, "LR, median fill")
res["LR, mean fill"] = evaluate(lr_pipe("mean"), X_nan, "LR, mean fill")
res["LR, median fill + missing flags"] = evaluate(lr_pipe("median", indicator=True), X_nan, "LR, median fill + missing flags")
res["LR, KNN fill (k=5)"] = evaluate(lr_pipe("knn"), X_nan, "LR, KNN fill (k=5)")
Xdrop = X_nan.drop(columns=["Insulin", "SkinThickness"])
res["LR, drop Insulin and SkinThickness"] = evaluate(lr_pipe("median"), Xdrop, "LR, drop Insulin and SkinThickness")
# leave-one-column experiments: fill only one column, others left as 0
for c in ZERO_COLS:
    Xc = X_zero.copy(); Xc[c] = X_nan[c]
    res[f"LR, fill only {c}"] = evaluate(lr_pipe("median"), Xc, f"LR, fill only {c}")
t1 = summarize(res.values()); t1.to_csv(f"{TAB}/table_imputation.csv")
say(t1[["accuracy_mean", "accuracy_sd", "auc_mean", "auc_sd", "f1_mean", "recall_mean"]].round(4).to_string())
ref = res["LR, zeros left as 0"]
tests1 = pd.DataFrame([paired(ref, res[k], f"{k} minus zeros left as 0") for k in res if k.startswith("LR") and k != "LR, zeros left as 0"])
tests1.to_csv(f"{TAB}/tests_imputation.csv", index=False)
say(tests1.round(4).to_string())

# ---------------------------------------------------------------- 2. PCA (RQ2)
say("\n== 2. PCA (RQ2) ==")
prep = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
Xfull = prep.fit_transform(X_nan)
Vt, var, scores = pca_svd(Xfull)
skp = PCA().fit(Xfull)
say("my SVD explained variance vs sklearn, max abs diff:", float(np.abs(var - skp.explained_variance_).max()))
ratio = var / var.sum()
say("explained variance ratio:", np.round(ratio, 4), " cumulative:", np.round(np.cumsum(ratio), 4))
pd.DataFrame({"component": np.arange(1, 9), "eigenvalue": var, "ratio": ratio, "cumulative": np.cumsum(ratio)}).to_csv(f"{TAB}/pca_variance.csv", index=False)
pd.DataFrame(Vt.T, index=FEATURES, columns=[f"PC{j}" for j in range(1, 9)]).to_csv(f"{TAB}/pca_loadings.csv")
pd.DataFrame({"component": np.arange(1, 9), "corr_with_outcome": [np.corrcoef(scores[:, j], y)[0, 1] for j in range(8)]}).to_csv(f"{TAB}/pca_outcome_corr.csv", index=False)
np.save(f"{TAB}/pca_scores_first2.npy", scores[:, :2])
pca_res = {}
for k in range(1, 9):
    pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("pca", PCA(n_components=k)), ("clf", MyLogReg("newton"))])
    pca_res[k] = evaluate(pipe, X_nan, f"PCA {k} + LR")
t2 = summarize(pca_res.values()); t2.to_csv(f"{TAB}/table_pca.csv"); say(t2[["accuracy_mean", "auc_mean", "auc_sd", "f1_mean", "recall_mean"]].round(4).to_string())
full = res["LR, median fill"]
tests2 = pd.DataFrame([paired(full, pca_res[k], f"PCA {k} minus full") for k in range(1, 8)])
tests2.to_csv(f"{TAB}/tests_pca.csv", index=False); say(tests2.round(4).to_string())

# ---------------------------------------------------------------- 3. SVM and other models (RQ3 and comparison)
say("\n== 3. model comparison (RQ3) ==")
inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
def tuned(est, grid):
    return GridSearchCV(est, grid, cv=inner, scoring="roc_auc", n_jobs=-1)
med = lambda clf: Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", clf)])
models = {
    "LR (Newton, my code)": med(MyLogReg("newton")),
    "LR with L2, C tuned": med(tuned(LogisticRegression(max_iter=5000), {"C": 2.0 ** np.arange(-6, 7, 2)})),
    "LDA": med(LinearDiscriminantAnalysis()),
    "Gaussian naive Bayes": med(GaussianNB()),
    "kNN, k tuned": med(tuned(KNeighborsClassifier(), {"n_neighbors": [5, 9, 15, 21, 31, 41]})),
    "Linear SVM, C tuned": med(tuned(SVC(kernel="linear"), {"C": 2.0 ** np.arange(-6, 5, 2)})),
    "RBF SVM, C and gamma tuned": med(tuned(SVC(kernel="rbf"), {"C": 2.0 ** np.arange(-3, 8, 2), "gamma": 2.0 ** np.arange(-9, 0, 2)})),
    "Random forest (300 trees)": med(RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1)),
    "Gradient boosting": med(GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=SEED)),
}
mres = {"Baseline (majority class)": res["Baseline (majority class)"]}
oof_store = {}
for name, pipe in models.items():
    t = time.time()
    keep = name in ("LR (Newton, my code)", "RBF SVM, C and gamma tuned", "Random forest (300 trees)")
    out = evaluate(pipe, X_nan, name, keep_oof=keep)
    if keep: out, oof_store[name] = out
    mres[name] = out; say(f"  {name}: {time.time() - t:.1f}s")
t3 = summarize(mres.values()); t3.to_csv(f"{TAB}/table_models.csv"); say(t3.round(4).to_string())
OOF_FILES = {"LR (Newton, my code)": "oof_lr.npy", "RBF SVM, C and gamma tuned": "oof_svm.npy", "Random forest (300 trees)": "oof_rf.npy"}
for name in oof_store: np.save(f"{TAB}/{OOF_FILES[name]}", oof_store[name])
base = mres["LR (Newton, my code)"]
tests3 = pd.DataFrame([paired(base, mres[k], f"{k} minus LR") for k in models if k != "LR (Newton, my code)"])
tests3.to_csv(f"{TAB}/tests_models.csv", index=False); say(tests3.round(4).to_string())
for k in ["RBF SVM, C and gamma tuned"]:
    pass
# hyperparameters the SVM picked in a single fit on all data (for reporting only)
full_svm = GridSearchCV(SVC(), {"C": 2.0 ** np.arange(-3, 8, 2), "gamma": 2.0 ** np.arange(-9, 0, 2)}, cv=inner, scoring="roc_auc").fit(Xfull, y)
say("SVM grid search on all data (for illustration only), best:", full_svm.best_params_, "AUC", round(full_svm.best_score_, 4))

# ---------------------------------------------------------------- 3b. does the zero handling matter for other model families?
say("\n== 3b. zero handling for other models ==")
zr = {}
for nm, mk in [("RBF SVM", lambda: SVC(kernel="rbf", C=1.0, gamma="scale")),
               ("Random forest", lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1)),
               ("Gradient boosting", lambda: GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=SEED))]:
    a = evaluate(Pipeline([("sc", StandardScaler()), ("clf", mk())]), X_zero, f"{nm}, zeros left as 0")
    b = evaluate(med(mk()), X_nan, f"{nm}, median fill")
    zr[nm] = (a, b)
tz = summarize([x for pair in zr.values() for x in pair]); tz.to_csv(f"{TAB}/table_zero_other_models.csv"); say(tz[["accuracy_mean", "auc_mean"]].round(4).to_string())
tzt = pd.DataFrame([paired(a, b, f"{nm}: median fill minus zeros left as 0") for nm, (a, b) in zr.items()])
tzt.to_csv(f"{TAB}/tests_zero_other_models.csv", index=False); say(tzt.round(4).to_string())

# ---------------------------------------------------------------- 4. sanity: shuffled labels
say("\n== 4. shuffled-label check ==")
rng = np.random.default_rng(SEED); aucs = []
y_true = y.copy()
for rep in range(5):
    ys = rng.permutation(y_true)
    for tr, te in SPLITS[rep * 5:(rep + 1) * 5]:
        p = lr_pipe("median").fit(X_nan.iloc[tr], ys[tr]); aucs.append(roc_auc_score(ys[te], p.predict_proba(X_nan.iloc[te])[:, 1]))
say("shuffled labels: mean AUC", np.mean(aucs), "sd", np.std(aucs, ddof=1), "min", min(aucs), "max", max(aucs))
json.dump({"mean": float(np.mean(aucs)), "sd": float(np.std(aucs, ddof=1)), "min": float(min(aucs)), "max": float(max(aucs)), "n": len(aucs)}, open(f"{TAB}/shuffle_check.json", "w"))

# ---------------------------------------------------------------- 5. coefficients and odds ratios (fit on all data), bootstrap CI
say("\n== 5. odds ratios ==")
b_full = MyLogReg("newton").fit(Xfull, y)
rng = np.random.default_rng(SEED); boots = []
for _ in range(2000):
    idx = rng.integers(0, len(y), len(y))
    try:
        boots.append(MyLogReg("newton").fit(Xfull[idx], y[idx]).coef_)
    except np.linalg.LinAlgError:
        pass
boots = np.array(boots)
orr = pd.DataFrame({"feature": FEATURES, "coef": b_full.coef_, "odds_ratio_per_sd": np.exp(b_full.coef_),
                    "or_lo": np.exp(np.percentile(boots, 2.5, axis=0)), "or_hi": np.exp(np.percentile(boots, 97.5, axis=0))})
orr.to_csv(f"{TAB}/odds_ratios.csv", index=False); say(orr.round(3).to_string()); say("intercept", b_full.intercept_, "bootstraps used", len(boots))

# ---------------------------------------------------------------- 6. thresholds and calibration from out-of-fold LR scores
say("\n== 6. thresholds ==")
oof = oof_store["LR (Newton, my code)"]            # shape (5 repeats, n): each row has one out-of-fold score per patient
p_bar = oof.mean(axis=0)
rows = []
for thr in [0.5, 0.4, 0.35, 0.3, 0.25, 0.2]:
    pred = np.mean([(oof[r] >= thr) for r in range(5)], axis=0)  # fraction of repeats flagging; use per-repeat metrics instead
    tps = [(((oof[r] >= thr) & (y == 1)).sum(), ((oof[r] >= thr) & (y == 0)).sum(), ((oof[r] < thr) & (y == 1)).sum(), ((oof[r] < thr) & (y == 0)).sum()) for r in range(5)]
    tp, fp, fn, tn = np.mean(tps, axis=0)
    rows.append(dict(threshold=thr, TP=tp, FP=fp, FN=fn, TN=tn, recall=tp / (tp + fn), specificity=tn / (tn + fp), precision=tp / (tp + fp), accuracy=(tp + tn) / len(y)))
thr_df = pd.DataFrame(rows); thr_df.to_csv(f"{TAB}/table_thresholds.csv", index=False); say(thr_df.round(3).to_string())
np.save(f"{TAB}/oof_lr_mean_scores.npy", p_bar)

# ---------------------------------------------------------------- 7. learning curve
say("\n== 7. learning curve ==")
lc = []
fracs = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
rng = np.random.default_rng(SEED)
for k, (tr, te) in enumerate(SPLITS):
    for f in fracs:
        n_use = int(round(f * len(tr)))
        sub = rng.choice(tr, n_use, replace=False) if f < 1 else tr
        if len(np.unique(y[sub])) < 2: continue
        for name, pipe in [("LR", lr_pipe("median")), ("RBF SVM", med(SVC(kernel="rbf", C=1.0, gamma="scale")))]:
            m = clone(pipe).fit(X_nan.iloc[sub], y[sub]); s = score_of(m, X_nan.iloc[te])
            lc.append(dict(model=name, frac=f, n_train=n_use, auc=roc_auc_score(y[te], s), accuracy=accuracy_score(y[te], m.predict(X_nan.iloc[te]))))
lc = pd.DataFrame(lc).groupby(["model", "frac", "n_train"]).agg(auc_mean=("auc", "mean"), auc_sd=("auc", "std"), acc_mean=("accuracy", "mean")).reset_index()
lc.to_csv(f"{TAB}/learning_curve.csv", index=False); say(lc.round(4).to_string())

# ---------------------------------------------------------------- 8. extra: fixed single split check and class-weight variant
say("\n== 8. recall-oriented variant ==")
cw = evaluate(med(LogisticRegression(penalty=None, class_weight="balanced", max_iter=5000)), X_nan, "LR, balanced class weights")
cw_sum = summarize([cw]); say(cw_sum.round(4).to_string()); cw_sum.to_csv(f"{TAB}/table_balanced.csv")

# all per-fold results in one file for the record
allres = pd.concat([*res.values(), *pca_res.values(), *mres.values(), cw]); allres.to_csv(f"{TAB}/all_fold_results.csv", index=False)
say("\nfinished in", round(time.time() - t0, 1), "seconds")

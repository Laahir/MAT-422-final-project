import json, os, re
import numpy as np, pandas as pd
R = os.path.join(os.path.dirname(__file__), "..", "results")
T = f"{R}/tables"
ti = pd.read_csv(f"{T}/table_imputation.csv").set_index("model")
tp = pd.read_csv(f"{T}/table_pca.csv").set_index("model")
tm = pd.read_csv(f"{T}/table_models.csv").set_index("model")
t1 = pd.read_csv(f"{T}/tests_imputation.csv").set_index("comparison")
t2 = pd.read_csv(f"{T}/tests_pca.csv").set_index("comparison")
t3 = pd.read_csv(f"{T}/tests_models.csv").set_index("comparison")
pv = pd.read_csv(f"{T}/pca_variance.csv"); ld = pd.read_csv(f"{T}/pca_loadings.csv", index_col=0)
orr = pd.read_csv(f"{T}/odds_ratios.csv").set_index("feature")
th = pd.read_csv(f"{T}/table_thresholds.csv")
bal = pd.read_csv(f"{T}/table_balanced.csv").iloc[0]
opt = json.load(open(f"{T}/optimizer_checks.json")); shuf = json.load(open(f"{T}/shuffle_check.json")); roc = json.load(open(f"{T}/pooled_oof_auc.json"))
lc = pd.read_csv(f"{T}/learning_curve.csv")
log = open(f"{R}/run_log.txt").read()
times = {m.group(1).strip(): float(m.group(2)) for m in re.finditer(r"^\s{2}(.+?): ([\d.]+)s$", log, re.M)}
raw = pd.read_csv(f"{R}/../data/raw/diabetes.csv")
def f(x, n=3): return f"{x:.{n}f}"
def pct(x, n=1): return f"{100 * x:.{n}f}%"
def sgn(x, n=3): return f"{x:+.{n}f}"

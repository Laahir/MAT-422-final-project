"""Helpers for the MAT 422 final project: logistic regression written from scratch, PCA via SVD, and a corrected paired test."""
import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin

ZERO_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def log_loss_mean(X1, y, beta):
    """Average cross-entropy for design matrix X1 (with a column of ones)."""
    z = X1 @ beta
    return float(np.mean(np.logaddexp(0, z) - y * z))


class MyLogReg(BaseEstimator, ClassifierMixin):
    """Unpenalized logistic regression fit by Newton's method or by gradient descent.

    method="newton": beta <- beta - H^{-1} g, with g = X^T (p - y) / n and H = X^T W X / n.
    method="gd": beta <- beta - lr * g, with a fixed step size.
    """

    def __init__(self, method="newton", lr=0.5, max_iter=100, tol=1e-10, record=False):
        self.method = method
        self.lr = lr
        self.max_iter = max_iter
        self.tol = tol
        self.record = record

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        n, d = X.shape
        X1 = np.hstack([np.ones((n, 1)), X])
        beta = np.zeros(d + 1)
        self.history_ = []
        self.classes_ = np.array([0, 1])
        for it in range(self.max_iter):
            p = sigmoid(X1 @ beta)
            g = X1.T @ (p - y) / n
            if self.record:
                self.history_.append((log_loss_mean(X1, y, beta), float(np.linalg.norm(g))))
            if np.linalg.norm(g) < self.tol:
                break
            if self.method == "newton":
                W = p * (1 - p)
                H = (X1 * W[:, None]).T @ X1 / n
                beta = beta - np.linalg.solve(H, g)
            else:
                beta = beta - self.lr * g
        self.n_iter_ = it + 1
        self.intercept_ = beta[0]
        self.coef_ = beta[1:]
        return self

    def decision_function(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        p = sigmoid(self.decision_function(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)


def pca_svd(X, k=None):
    """PCA by SVD of the centered data. Returns components (rows), explained variance, scores."""
    Xc = X - X.mean(axis=0)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = s ** 2 / (len(X) - 1)
    if k is not None:
        Vt, var = Vt[:k], var[:k]
    return Vt, var, Xc @ Vt.T


def nadeau_bengio(diffs, n_train, n_test):
    """Corrected resampled t-test (Nadeau and Bengio, 2003) on paired per-fold differences.

    Returns (mean difference, standard error, t, two sided p, 95 percent confidence interval).
    """
    d = np.asarray(diffs, float)
    J = len(d)
    mean = d.mean()
    var = d.var(ddof=1)
    se = np.sqrt((1.0 / J + n_test / n_train) * var)
    if se == 0:
        return mean, 0.0, np.inf, 0.0, (mean, mean)
    t = mean / se
    p = 2 * stats.t.sf(abs(t), J - 1)
    h = stats.t.ppf(0.975, J - 1) * se
    return mean, se, t, p, (mean - h, mean + h)

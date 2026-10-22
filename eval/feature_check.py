"""Step 0 feature check, train window only (SPEC section 11): is there any signal for a sizer to learn?

- Per-feature Pearson and Spearman correlation with ret_pct (r_multiple if absent; same ranks).
- L2 logistic regression, win (r > 0) vs loss, cross-validated AUC with chronological folds (no shuffling,
  so a fold never trains on its own future neighbours' close relatives more than time order allows).
- A label-permutation null for the AUC, so "beats chance" has a number attached.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, stats


def auc(y: np.ndarray, score: np.ndarray) -> float:
    """Mann-Whitney AUC (ties count half)."""
    y = np.asarray(y).astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = stats.rankdata(score)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> np.ndarray:
    """Returns weights [bias, w...]. Features should already be standardized. Bias is not penalized."""
    Xb = np.hstack([np.ones((len(X), 1)), X])

    def loss(w):
        z = Xb @ w
        nll = np.logaddexp(0, z).sum() - y @ z
        g = Xb.T @ (1 / (1 + np.exp(-z)) - y)
        return nll + 0.5 * l2 * (w[1:] ** 2).sum(), g + l2 * np.concatenate([[0.0], w[1:]])

    return optimize.minimize(loss, np.zeros(Xb.shape[1]), jac=True, method="L-BFGS-B").x


def predict_logit(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    return w[0] + X @ w[1:]


def cv_auc(X: np.ndarray, y: np.ndarray, n_folds: int = 5, l2: float = 1.0) -> tuple[float, list[float]]:
    """Chronological K-fold: rows must be in time order. Standardization is fit inside each training fold.
    Returns (pooled out-of-fold AUC, per-fold AUCs)."""
    folds = np.array_split(np.arange(len(y)), n_folds)
    oof = np.full(len(y), np.nan)
    per_fold = []
    for k, test_idx in enumerate(folds):
        tr = np.concatenate([f for j, f in enumerate(folds) if j != k])
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd < 1e-12] = 1.0
        w = fit_logistic((X[tr] - mu) / sd, y[tr], l2)
        oof[test_idx] = predict_logit(w, (X[test_idx] - mu) / sd)
        per_fold.append(auc(y[test_idx], oof[test_idx]))
    return auc(y, oof), per_fold


def feature_check(train: pd.DataFrame, cols: list[str], n_perm: int = 200, seed: int = 0) -> dict:
    train = train.sort_values("entry_time")
    r = train["ret_pct" if "ret_pct" in train else "r_multiple"].to_numpy(float)
    y = (r > 0).astype(float)
    X = train[cols].astype(float).to_numpy()
    X = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
    X = np.nan_to_num(X)

    corr = []
    for j, c in enumerate(cols):
        x = X[:, j]
        if x.std() < 1e-12:
            corr.append({"feature": c, "pearson": np.nan, "pearson_p": np.nan, "spearman": np.nan,
                         "spearman_p": np.nan, "single_feature_auc": np.nan})
            continue
        pr, pp = stats.pearsonr(x, r)
        sr, sp = stats.spearmanr(x, r)
        corr.append({"feature": c, "pearson": pr, "pearson_p": pp, "spearman": sr, "spearman_p": sp,
                     "single_feature_auc": auc(y, x)})
    corr = pd.DataFrame(corr).sort_values("spearman", key=lambda s: -s.abs()).reset_index(drop=True)

    out = {"n": int(len(y)), "win_rate": float(y.mean()), "correlations": corr}
    if len(y) < 20 or y.min() == y.max():
        out.update(cv_auc=float("nan"), fold_aucs=[], perm_p=float("nan"), perm_null_95=float("nan"))
        return out
    pooled, folds = cv_auc(X, y)
    rng = np.random.default_rng(seed)
    null = np.array([cv_auc(X, rng.permutation(y))[0] for _ in range(n_perm)])
    out.update(cv_auc=pooled, fold_aucs=folds, perm_p=float((null >= pooled).mean()),
               perm_null_95=float(np.nanpercentile(null, 95)))
    return out

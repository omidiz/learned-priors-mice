"""Shared statistics: split-half reliability, residualisation, ICC."""
import glob

import numpy as np
import pandas as pd
from scipy import stats

N_BOOT = 2000
RNG = np.random.default_rng(0)


def read_all(results_dirs, name):
    files = sorted({f for d in results_dirs for f in glob.glob(f"{d}/**/{name}*.csv", recursive=True)})
    frames = []
    for f in files:
        try:
            frames.append(pd.read_csv(f))
        except pd.errors.EmptyDataError:  # e.g. recovery.csv of a run without recovery
            pass
    return pd.concat(frames, ignore_index=True).drop_duplicates() if frames else pd.DataFrame()


def split_half(df, a, b):
    """Spearman r between halves, Spearman-Brown corrected, with bootstrap 95% CI."""
    d = df[[a, b]].replace([np.inf, -np.inf], np.nan).dropna()
    n = len(d)
    if n < 10:
        return {"n": n}
    r = stats.spearmanr(d[a], d[b])[0]
    boots = []
    x, y = d[a].to_numpy(), d[b].to_numpy()
    for _ in range(N_BOOT):
        i = RNG.integers(0, n, n)
        boots.append(stats.spearmanr(x[i], y[i])[0])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    sb = lambda v: 2 * v / (1 + v)  # noqa: E731
    return {"n": n, "r": round(float(r), 3), "ci": [round(float(lo), 3), round(float(hi), 3)],
            "spearman_brown": round(float(sb(r)), 3), "p": float(f"{stats.spearmanr(x, y)[1]:.2g}")}


def residualize(df, col, covars):
    """Residuals of col after OLS on covariates (categoricals one-hot encoded)."""
    d = df[[col] + covars].replace([np.inf, -np.inf], np.nan).dropna()
    X = pd.get_dummies(d[covars], drop_first=True, dtype=float)
    X.insert(0, "const", 1.0)
    beta, *_ = np.linalg.lstsq(X.to_numpy(), d[col].to_numpy(), rcond=None)
    return pd.Series(d[col].to_numpy() - X.to_numpy() @ beta, index=d.index)


def icc1(sess, col, min_sessions=4):
    """One-way random-effects ICC(1) and ICC(1,k) of session-level values."""
    d = sess[["subject", col]].replace([np.inf, -np.inf], np.nan).dropna()
    d = d.groupby("subject").filter(lambda g: len(g) >= min_sessions)
    g = d.groupby("subject")[col]
    k = g.size()
    n, N = len(k), len(d)
    if n < 5:
        return {"n_mice": n}
    grand = d[col].mean()
    msb = (k * (g.mean() - grand) ** 2).sum() / (n - 1)
    msw = ((d[col] - g.transform("mean")) ** 2).sum() / (N - n)
    k0 = (N - (k ** 2).sum() / N) / (n - 1)
    icc = (msb - msw) / (msb + (k0 - 1) * msw)
    return {"n_mice": n, "n_sessions": N, "icc1": round(float(icc), 3),
            "icc1k_mean_sessions": round(float((msb - msw) / msb), 3)}

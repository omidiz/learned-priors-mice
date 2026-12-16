"""Behavioural models of prior updating in the IBL block task.

Model: on each trial the mouse holds a subjective prior p_t = P(stimulus on left).
After each trial it is updated with a delta rule

    p_{t+1} = p_t + alpha * (s_t - p_t)

where s_t = 1 if the stimulus was on the left ("stimulus kernel") or if the mouse
chose left ("action kernel"), else 0. alpha is the learning rate, i.e. the speed
of prior updating; the equivalent memory time constant is tau = -1 / ln(1 - alpha)
trials. Choices follow a logistic model

    P(choose left) = sigmoid( b[contrast level] + w * 2 * (p_t - 0.5) )

with one free bias per signed-contrast level (a non-parametric psychometric
curve) and a prior weight w. alpha is fitted by maximum likelihood (grid search
followed by bounded refinement); b and w are profiled out by penalised logistic
regression at each alpha.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, minimize_scalar
from scipy.signal import lfilter

KERNELS = ("stimulus", "action")
ALPHA_GRID = np.geomspace(0.002, 0.8, 30)
RIDGE = 1.0  # L2 penalty; keeps weights finite when high-contrast trials are perfect


# --------------------------------------------------------------------------- data
def prepare_session(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived columns and drop no-go trials (choice == 0).

    IBL convention (verified on the data): choice == +1 is a leftward report,
    i.e. the correct response when the stimulus is on the left.
    """
    df = df.sort_values("trial")
    cl = df["contrastLeft"].to_numpy(float)
    cr = df["contrastRight"].to_numpy(float)
    out = pd.DataFrame({
        "trial": df["trial"].to_numpy(),
        "signed_contrast": np.round(np.nan_to_num(cl) - np.nan_to_num(cr), 4),
        "stim_left": ~np.isnan(cl),
        "choice": df["choice"].to_numpy(),
        "pLeft": np.round(df["probabilityLeft"].to_numpy(float), 2),
        "correct": df["feedbackType"].to_numpy() == 1,
    })
    if "firstMovement_times" in df and "stimOn_times" in df:
        out["rt"] = df["firstMovement_times"].to_numpy(float) - df["stimOn_times"].to_numpy(float)
    out = out[out.choice != 0].reset_index(drop=True)
    out["choice_left"] = out.choice == 1
    return out


def prior_trace(s: np.ndarray, alpha: float, p0: float = 0.5) -> np.ndarray:
    """Prior held *before* each trial, given update signals s (0/1)."""
    y = lfilter([alpha], [1.0, -(1.0 - alpha)], s.astype(float), zi=[(1.0 - alpha) * p0])[0]
    return np.concatenate([[p0], y[:-1]])


# ------------------------------------------------------------- logistic regression
def _logreg(X: np.ndarray, y: np.ndarray, lam: float = RIDGE, iters: int = 50):
    """Penalised logistic regression by Newton's method. Returns (nll, weights)."""
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        z = X @ w
        p = 1.0 / (1.0 + np.exp(-z))
        g = X.T @ (p - y) + lam * w
        H = (X * (p * (1 - p))[:, None]).T @ X + lam * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    z = X @ w
    nll = np.sum(np.logaddexp(0, z) - y * z)  # unpenalised negative log-likelihood
    return nll, w


class _Design:
    """Pre-computed pieces of the design matrix for a set of sessions."""

    def __init__(self, sessions: list[pd.DataFrame], kernel: str):
        levels = np.unique(np.concatenate([s.signed_contrast.to_numpy() for s in sessions]))
        self.signals, self.masks, Xc, ys, oracle = [], [], [], [], []
        for s in sessions:
            sig = (s.stim_left if kernel == "stimulus" else s.choice_left).to_numpy()
            m = (s.pLeft != 0.5).to_numpy()  # first ~90 trials are unbiased: not fitted
            self.signals.append(sig)
            self.masks.append(m)
            Xc.append((s.signed_contrast.to_numpy()[m, None] == levels[None, :]).astype(float))
            ys.append(s.choice_left.to_numpy()[m].astype(float))
            oracle.append(2 * (s.pLeft.to_numpy()[m] - 0.5))
        self.Xc = np.vstack(Xc)
        self.y = np.concatenate(ys)
        self.oracle = np.concatenate(oracle)

    def prior_regressor(self, alpha: float) -> np.ndarray:
        return np.concatenate([2 * (prior_trace(sig, alpha)[m] - 0.5)
                               for sig, m in zip(self.signals, self.masks)])

    def nll(self, alpha: float):
        X = np.column_stack([self.Xc, self.prior_regressor(alpha)])
        return _logreg(X, self.y)


def fit_alpha(sessions: list[pd.DataFrame], kernel: str = "stimulus") -> dict:
    """Fit the learning rate alpha on one or more prepared sessions.

    The prior is reset to 0.5 at the start of each session; psychometric biases
    and the prior weight are shared across the sessions passed in.
    """
    d = _Design(sessions, kernel)
    n = len(d.y)
    if n < 50:
        return {"kernel": kernel, "n_trials": n}
    grid_nll = np.array([d.nll(a)[0] for a in ALPHA_GRID])
    i = int(np.argmin(grid_nll))
    lo = np.log(ALPHA_GRID[max(i - 1, 0)])
    hi = np.log(ALPHA_GRID[min(i + 1, len(ALPHA_GRID) - 1)])
    res = minimize_scalar(lambda la: d.nll(np.exp(la))[0], bounds=(lo, hi),
                          method="bounded", options={"xatol": 1e-3})
    alpha = float(np.exp(res.x))
    nll, w = d.nll(alpha)
    nll0, _ = _logreg(d.Xc, d.y)  # no prior
    nll_or, _ = _logreg(np.column_stack([d.Xc, d.oracle]), d.y)  # knows the true block
    return {
        "kernel": kernel,
        "alpha": alpha,
        "log10_alpha": np.log10(alpha),
        "tau_trials": -1.0 / np.log1p(-alpha),
        "w_prior": float(w[-1]),
        "nll": float(nll),
        "nll_noprior": float(nll0),
        "nll_oracle": float(nll_or),
        "alpha_at_bound": i in (0, len(ALPHA_GRID) - 1),
        "n_trials": n,
    }


# ------------------------------------------------------------- model-free measure
def _expo(t, a, b, tau):
    return a - (a - b) * np.exp(-t / tau)


def switch_curve(sessions: list[pd.DataFrame], max_t: int = 40, max_contrast: float = 0.0625):
    """Probability of choosing the side favoured by the *new* block, as a function of
    trials since an (uncued) block switch. Only low-contrast trials are used, where
    choices are driven mostly by the prior.

    Returns (curve DataFrame, fit dict with tau_mf = model-free updating time constant).
    """
    k = np.zeros(max_t)
    n = np.zeros(max_t)
    for s in sessions:
        pl = s.pLeft.to_numpy()
        sw = np.where((pl[1:] != pl[:-1]) & np.isin(pl[:-1], (0.2, 0.8)) & np.isin(pl[1:], (0.2, 0.8)))[0] + 1
        low = np.abs(s.signed_contrast.to_numpy()) <= max_contrast
        cl = s.choice_left.to_numpy()
        for j in sw:
            new_left = pl[j] == 0.8
            for t in range(max_t):
                i = j + t
                if i >= len(pl) or pl[i] != pl[j]:
                    break
                if low[i]:
                    k[t] += cl[i] == new_left
                    n[t] += 1
    t = np.arange(max_t)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = k / n
    curve = pd.DataFrame({"t": t, "p_new": p, "n": n})
    ok = n > 0
    fit = {"tau_mf": np.nan, "p_start": np.nan, "p_asym": np.nan, "n_switch_trials": int(n.sum())}
    if ok.sum() >= 10:
        try:
            sig = 1 / np.sqrt(np.maximum(n[ok], 1))
            (a, b, tau), _ = curve_fit(_expo, t[ok], p[ok], p0=(0.75, 0.35, 5.0), sigma=sig,
                                       bounds=([0, 0, 0.1], [1, 1, 200]), maxfev=10000)
            fit.update(tau_mf=tau, p_start=b, p_asym=a)
        except (RuntimeError, ValueError):
            pass
    return curve, fit


# ------------------------------------------------------------------ descriptives
def session_descriptives(s: pd.DataFrame) -> dict:
    hi = np.abs(s.signed_contrast) >= 0.5
    zero = s.signed_contrast == 0
    blk = s.pLeft != 0.5
    out = {
        "n_valid_trials": len(s),
        "acc_high_contrast": float(s.correct[hi].mean()) if hi.any() else np.nan,
        "acc_all": float(s.correct.mean()),
        # prior effect: P(left | 0% contrast, left block) - P(left | 0%, right block)
        "bias_shift_zero": float(s.choice_left[zero & blk & (s.pLeft == 0.8)].mean()
                                 - s.choice_left[zero & blk & (s.pLeft == 0.2)].mean()),
    }
    if "rt" in s:
        out["median_rt"] = float(np.nanmedian(s.rt)) if np.isfinite(s.rt).any() else np.nan
    return out

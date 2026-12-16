"""Model family for prior updating, with cross-validation and simulation (step 02).

All models share a non-parametric psychometric part (one bias per signed-contrast
level) and differ in the "prior" regressors added to the logit of P(choose left):

  none          no prior
  stim          delta rule on stimulus side          (alpha_s, w_s)
  action        delta rule on the mouse's own choices (alpha_a, w_a)
  bayes         Bayesian observer of the hidden 0.8/0.2 blocks with a subjective
                hazard rate h (probability of a block switch per trial) (h, w_b)
  stim+action   both delta rules                     (alpha_s, w_s, alpha_a, w_a)
  bayes+action  Bayesian block inference + choice history (h, w_b, alpha_a, w_a)
  win+lose      choice history split by outcome: one trace of choices updated only
                after rewarded trials (alpha_r, w_r) and one only after errors
                (alpha_e, w_e); w_e < 0 means "lose-shift", w_e > 0 perseveration

The hybrids separate *inference about the block* (stimulus-driven) from
*choice history / perseveration* (action-driven), which a single kernel conflates.

Each regressor is 2 * (p - 0.5) where p is the corresponding estimate of
P(stimulus on left) (or of the running choice frequency). Biases and weights are
fitted by penalised logistic regression; alpha / h by grid search + refinement.
The prior traces depend only on the parameters, not on which trials are used for
fitting, so cross-validation folds and split halves are just row masks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from .models import prior_trace

RIDGE = 1.0
A_GRID = np.geomspace(0.002, 0.9, 16)   # 1-D searches
A_GRID2 = np.geomspace(0.005, 0.9, 8)   # 2-D searches
H_GRID = np.geomspace(0.002, 0.5, 20)   # hazard rates (true task: ~1/60 per trial)
MODELS = ("none", "stim", "action", "bayes", "stim+action", "bayes+action", "win+lose")
N_EXTRA = {"none": 0, "stim": 2, "action": 2, "bayes": 2, "stim+action": 4, "bayes+action": 4,
           "win+lose": 4}
WEIGHTS = {"none": [], "stim": ["w_s"], "action": ["w_a"], "bayes": ["w_b"],
           "stim+action": ["w_s", "w_a"], "bayes+action": ["w_b", "w_a"], "win+lose": ["w_r", "w_e"]}
PAIRS = {"stim+action": ("s", "a"), "win+lose": ("r", "e")}  # two delta-rule traces
LOG_A_MIN, LOG_A_MAX = np.log(0.002), np.log(0.95)


class Mouse:
    """Concatenated trials of one mouse (prepared sessions, date order)."""

    def __init__(self, sessions: list[pd.DataFrame]):
        cat = pd.concat(sessions, ignore_index=True)
        lens = [len(s) for s in sessions]
        self.n_sess = len(sessions)
        self.bounds = np.r_[0, np.cumsum(lens)]
        self.sid = np.repeat(np.arange(len(sessions)), lens)
        self.sc = cat.signed_contrast.to_numpy()
        self.stim = cat.stim_left.to_numpy().astype(float)
        self.cho = cat.choice_left.to_numpy().astype(float)
        self.pL = cat.pLeft.to_numpy()
        self.correct = cat.correct.to_numpy().astype(bool)
        self.levels = np.unique(self.sc)
        self.Xc = (self.sc[:, None] == self.levels[None, :]).astype(float)
        self.fit_rows = self.pL != 0.5  # unbiased first ~90 trials: not in likelihood
        self._bayes = None

    def with_choices(self, choices: np.ndarray) -> "Mouse":
        """Copy with simulated choices (stimulus-driven caches stay valid)."""
        m = object.__new__(Mouse)
        m.__dict__.update(self.__dict__)
        m.cho = choices.astype(float)
        # outcomes follow the simulated choices (needed by the win+lose traces)
        m.correct = m.cho == m.stim
        return m

    def delta(self, which: str, alpha: float) -> np.ndarray:
        """Delta-rule trace before each trial. which: 's' stimulus side, 'a' choice,
        'r' choice updated only after rewarded trials, 'e' only after errors."""
        sig = self.stim if which == "s" else self.cho
        out = np.empty_like(sig)
        for a, b in zip(self.bounds[:-1], self.bounds[1:]):
            if which in ("s", "a"):
                out[a:b] = prior_trace(sig[a:b], alpha)
            else:
                upd = self.correct[a:b] if which == "r" else ~self.correct[a:b]
                post = prior_trace(sig[a:b][upd], alpha)  # value *before* each update
                after = np.r_[post[1:], post[-1] + alpha * (sig[a:b][upd][-1] - post[-1])] if upd.any() else post
                k = np.cumsum(np.r_[0, upd[:-1].astype(int)])  # updates completed before trial t
                out[a:b] = np.where(k > 0, np.r_[0.5, after][k], 0.5)
        return 2 * (out - 0.5)

    def bayes_h(self, h: float) -> np.ndarray:
        """Bayesian predictive regressor for one (continuous) hazard rate."""
        out = np.empty(len(self.stim))
        for a, b in zip(self.bounds[:-1], self.bounds[1:]):
            pi = 0.5
            for t in range(a, b):
                out[t] = 0.2 + 0.6 * pi
                post = 0.8 * pi / (0.2 + 0.6 * pi) if self.stim[t] else 0.2 * pi / (0.8 - 0.6 * pi)
                pi = (1 - h) * post + h * (1 - post)
        return 2 * (out - 0.5)

    def bayes(self) -> np.ndarray:
        """Bayesian predictive P(stim left) for every hazard rate in H_GRID: (n_trials, n_h)."""
        if self._bayes is None:
            H = H_GRID
            out = np.empty((len(self.stim), len(H)))
            for a, b in zip(self.bounds[:-1], self.bounds[1:]):
                pi = np.full(len(H), 0.5)  # P(left block)
                for t in range(a, b):
                    out[t] = 0.2 + 0.6 * pi
                    if self.stim[t]:
                        post = 0.8 * pi / (0.2 + 0.6 * pi)
                    else:
                        post = 0.2 * pi / (0.8 - 0.6 * pi)
                    pi = (1 - H) * post + H * (1 - post)
            self._bayes = 2 * (out - 0.5)
        return self._bayes


# ----------------------------------------------------------------------- fitting
def logreg(X, y, w0=None, lam=RIDGE, iters=40):
    """Penalised logistic regression (Newton). Returns (unpenalised NLL, weights)."""
    w = np.zeros(X.shape[1]) if w0 is None or len(w0) != X.shape[1] else w0.copy()
    for _ in range(iters):
        z = X @ w
        p = 1.0 / (1.0 + np.exp(-z))
        g = X.T @ (p - y) + lam * w
        H = (X * (p * (1 - p))[:, None]).T @ X + lam * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-6:
            break
    z = X @ w
    return float(np.sum(np.logaddexp(0, z) - y * z)), w


def regressors(m: Mouse, model: str, p: dict):
    if model == "none":
        return None
    cols = []
    if model == "win+lose":
        return np.column_stack([m.delta("r", p["alpha_r"]), m.delta("e", p["alpha_e"])])
    if model in ("stim", "stim+action"):
        cols.append(m.delta("s", p["alpha_s"]))
    if model in ("bayes", "bayes+action"):
        cols.append(m.bayes()[:, int(np.argmin(np.abs(H_GRID - p["h"])))])
    if model in ("action", "stim+action", "bayes+action"):
        cols.append(m.delta("a", p["alpha_a"]))
    return np.column_stack(cols)


def _design(m, rows, R):
    return m.Xc[rows] if R is None else np.column_stack([m.Xc[rows], R[rows]])


def fit_model(m: Mouse, model: str, rows: np.ndarray) -> dict:
    """Maximum-likelihood fit of one model on the trials selected by `rows`."""
    y = m.cho[rows]
    st = {"w": None}

    def nll(R):
        v, w = logreg(_design(m, rows, R), y, st["w"])
        st["w"] = w
        return v

    p: dict = {}
    if model in ("stim", "action"):
        k = "s" if model == "stim" else "a"
        f = lambda la: nll(m.delta(k, np.exp(la))[:, None])  # noqa: E731
        g = [f(np.log(a)) for a in A_GRID]
        i = int(np.argmin(g))
        lo, hi = np.log(A_GRID[max(i - 1, 0)]), np.log(A_GRID[min(i + 1, len(A_GRID) - 1)])
        r = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 0.01})
        p[f"alpha_{k}"] = float(np.exp(r.x))
    elif model == "bayes":
        B = m.bayes()
        g = [nll(B[:, j:j + 1]) for j in range(len(H_GRID))]
        p["h"] = float(H_GRID[int(np.argmin(g))])
    elif model in PAIRS:
        k1, k2 = PAIRS[model]
        D1 = {a: m.delta(k1, a) for a in A_GRID2}
        D2 = {a: m.delta(k2, a) for a in A_GRID2}
        g = {(a, b): nll(np.column_stack([D1[a], D2[b]])) for a in A_GRID2 for b in A_GRID2}
        a0, b0 = min(g, key=g.get)

        def f2(x):
            x = np.clip(x, LOG_A_MIN, LOG_A_MAX)
            return nll(np.column_stack([m.delta(k1, np.exp(x[0])), m.delta(k2, np.exp(x[1]))]))
        r = minimize(f2, np.log([a0, b0]), method="Nelder-Mead",
                     options={"xatol": 0.02, "fatol": 0.01, "maxiter": 60})
        x = np.clip(r.x, LOG_A_MIN, LOG_A_MAX)
        p[f"alpha_{k1}"], p[f"alpha_{k2}"] = float(np.exp(x[0])), float(np.exp(x[1]))
    elif model == "bayes+action":
        B = m.bayes()
        Da = {a: m.delta("a", a) for a in A_GRID2}
        g = {(j, a): nll(np.column_stack([B[:, j], Da[a]]))
             for j in range(len(H_GRID)) for a in A_GRID2}
        j0, a0 = min(g, key=g.get)
        i = int(np.where(A_GRID2 == a0)[0][0])
        lo = np.log(A_GRID2[max(i - 1, 0)])
        hi = np.log(A_GRID2[min(i + 1, len(A_GRID2) - 1)])
        f = lambda la: nll(np.column_stack([B[:, j0], m.delta("a", np.exp(la))]))  # noqa: E731
        r = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 0.01})
        p["h"], p["alpha_a"] = float(H_GRID[j0]), float(np.exp(r.x))

    R = regressors(m, model, p)
    v, w = logreg(_design(m, rows, R), y)
    K = m.Xc.shape[1]
    out = {"model": model, "nll": v, "n": int(rows.sum()), **p}
    out.update(dict(zip(WEIGHTS[model], map(float, w[K:]))))
    out["_w"] = w
    return out


def test_nll(m: Mouse, fit: dict, rows: np.ndarray) -> float:
    R = regressors(m, fit["model"], fit)
    z = _design(m, rows, R) @ fit["_w"]
    y = m.cho[rows]
    return float(np.sum(np.logaddexp(0, z) - y * z))


def cv_folds(m: Mouse, k: int = 5):
    """Session-wise folds (round robin over date-ordered sessions)."""
    k = min(k, m.n_sess)
    for f in range(k):
        test = (m.sid % k == f) & m.fit_rows
        yield m.fit_rows & ~test, test


# -------------------------------------------------------------------- simulation
def simulate(m: Mouse, fit: dict, rng: np.random.Generator) -> np.ndarray:
    """Simulate choices from a fitted model on the mouse's own trial sequence."""
    model, w = fit["model"], fit["_w"]
    K = m.Xc.shape[1]
    base = m.Xc @ w[:K]
    names = WEIGHTS[model]
    if "w_s" in names:
        base = base + fit["w_s"] * m.delta("s", fit["alpha_s"])
    if "w_b" in names:
        base = base + fit["w_b"] * m.bayes()[:, int(np.argmin(np.abs(H_GRID - fit["h"])))]
    if not {"w_a", "w_r", "w_e"} & set(names):
        return (rng.random(len(base)) < 1 / (1 + np.exp(-base))).astype(float)
    c = np.empty(len(base))
    u = rng.random(len(base))
    wa, aa = fit.get("w_a", 0.0), fit.get("alpha_a", 0.0)
    wr, ar = fit.get("w_r", 0.0), fit.get("alpha_r", 0.0)
    we, ae = fit.get("w_e", 0.0), fit.get("alpha_e", 0.0)
    for a, b in zip(m.bounds[:-1], m.bounds[1:]):
        pa = pr = pe = 0.5
        for t in range(a, b):
            z = base[t] + 2 * (wa * (pa - 0.5) + wr * (pr - 0.5) + we * (pe - 0.5))
            c[t] = float(u[t] < 1 / (1 + np.exp(-z)))
            pa += aa * (c[t] - pa)
            if c[t] == m.stim[t]:  # simulated choice rewarded
                pr += ar * (c[t] - pr)
            else:
                pe += ae * (c[t] - pe)
    return c


def fit_bayes_continuous(m: Mouse, rows: np.ndarray) -> dict:
    """Bayes model with a continuous hazard rate: grid search, then bounded refinement in log h."""
    grid = fit_model(m, "bayes", rows)
    j = int(np.argmin(np.abs(H_GRID - grid["h"])))
    lo, hi = np.log(H_GRID[max(j - 1, 0)]), np.log(H_GRID[min(j + 1, len(H_GRID) - 1)])
    y = m.cho[rows]

    def f(lh):
        return logreg(_design(m, rows, m.bayes_h(np.exp(lh))[:, None]), y)[0]
    r = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 0.02})
    h = float(np.exp(r.x))
    v, w = logreg(_design(m, rows, m.bayes_h(h)[:, None]), y)
    return {"model": "bayes_cont", "h": h, "w_b": float(w[-1]), "nll": v, "n": int(rows.sum())}

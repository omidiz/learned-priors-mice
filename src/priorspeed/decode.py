"""Decoding the prior from pre-stimulus population activity (per session x region).

For each session and brain region with enough good units, pre-stimulus spike
counts (-600..-100 ms) are used in cross-validated ridge regression to predict:

  * the true block side (+1 left / -1 right; Findling et al. 2025 style)
  * the same target in pseudo-sessions: block sequences re-drawn from the task's
    generative process. They control for slow drifts that make *any* slowly
    varying target decodable; the encoding strength is a z-score against them.
  * delta-rule traces of the mouse's own choices (action kernel) and Bayesian
    block posteriors for a grid of learning rates / hazard rates (exploratory:
    the best-decoded rate is biased towards slow traces by neural drift).

Neural updating speed (drift-robust): the cross-validated block prediction is
aligned to the uncued block switches and sign-flipped to the new block; slow
drifts cancel because switches alternate in direction. An exponential fit of
this curve gives tau_neural (trials) and the switch amplitude.

All targets share one SVD per fold (multi-output ridge), so this is fast.
Folds are contiguous blocks of trials (interleaved folds would leak through the
temporal autocorrelation of the targets).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from . import hybrid, models

LAMBDAS = np.array([1.0, 10.0, 100.0, 1e3, 1e4])
N_PSEUDO = int(os.environ.get("PRIORSPEED_N_PSEUDO", 100))
# Fully cross-fitted coupling (review round 6): for each test fold, the decoder's training target
# uses the learning rate fitted without that fold, units are scaled on the training folds only,
# and lambda is chosen by an inner cross-validation over the training folds.
CROSSFIT = os.environ.get("PRIORSPEED_CROSSFIT", "0") == "1"
N_FOLDS = 5
MIN_UNITS = 5
MIN_TRIALS = 250
EXCLUDE_REGIONS = {"root", "void", "unknown"}


def pseudo_blocks(n: int, rng: np.random.Generator, n_unbiased: int = 90) -> np.ndarray:
    """IBL block generator: 90 unbiased trials, then alternating 0.2/0.8 blocks with
    lengths ~ exponential(60) truncated to [20, 100]."""
    out = np.full(n, 0.5)
    t, side = n_unbiased, rng.random() < 0.5
    while t < n:
        while True:
            L = int(rng.exponential(60))
            if 20 <= L <= 100:
                break
        out[t:t + L] = 0.8 if side else 0.2
        t += L
        side = not side
    return out


def cv_ridge_r2(X: np.ndarray, Y: np.ndarray, n_folds: int = N_FOLDS):
    """Cross-validated R^2 for every column of Y (best lambda per column), and the
    cross-validated prediction of column 0 at its best lambda."""
    n = len(X)
    folds = np.array_split(np.arange(n), n_folds)
    pred = np.zeros((len(LAMBDAS),) + Y.shape)
    for te in folds:
        tr = np.setdiff1d(np.arange(n), te)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        ym = Y[tr].mean(0)
        U, s, Vt = np.linalg.svd(Xtr, full_matrices=False)
        UtY = U.T @ (Y[tr] - ym)
        for i, lam in enumerate(LAMBDAS):
            W = Vt.T @ ((s / (s ** 2 + lam))[:, None] * UtY)
            pred[i, te] = Xte @ W + ym
    sst = ((Y - Y.mean(0)) ** 2).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = 1 - ((pred - Y[None]) ** 2).sum(1) / sst[None]
    r2[:, sst == 0] = np.nan
    best = np.argmax(np.nan_to_num(r2, nan=-np.inf), axis=0)
    return np.nanmax(r2, 0), pred[best, :, np.arange(Y.shape[1])].T  # (n, n_targets)


def _expo(k, a, b, tau):
    return a - (a - b) * np.exp(-k / tau)


def switch_curve(pred: np.ndarray, pleft: np.ndarray, pre: int = 10, post: int = 40):
    """Block prediction aligned to block switches (sign: + = new block side)."""
    sw = np.where((pleft[1:] != pleft[:-1]))[0] + 1
    ks = np.arange(-pre, post)
    acc, cnt = np.zeros(len(ks)), np.zeros(len(ks))
    for j in sw:
        s = 1.0 if pleft[j] > 0.5 else -1.0
        for i, k in enumerate(ks):
            t = j + k
            if 0 <= t < len(pred) and (k < 0 or pleft[t] == pleft[j]) and (k >= 0 or pleft[t] == pleft[j - 1]):
                acc[i] += s * pred[t]
                cnt[i] += 1
    with np.errstate(invalid="ignore"):
        curve = acc / cnt
    return ks, curve, len(sw)


def fit_switch(ks, curve):
    post = (ks >= 0) & np.isfinite(curve)
    base = np.nanmean(curve[ks < 0])
    early = np.nanmean(curve[(ks >= 0) & (ks < 5)]) - base
    late = np.nanmean(curve[(ks >= 10) & (ks < 40)]) - base
    # model-free speed index: fraction of the switch completed in the first 5 trials
    out = {"tau_neural": np.nan, "switch_amp": late, "early_frac": early / late if late > 0 else np.nan}
    if post.sum() < 10 or not np.isfinite(base):
        return out
    try:
        (a, b, tau), _ = curve_fit(_expo, ks[post], curve[post], p0=(np.nanmax(curve[post]), base, 5.0),
                                   bounds=([-10, -10, 0.5], [10, 10, 60]), maxfev=5000)
        out["tau_neural"] = tau
    except (RuntimeError, ValueError):
        pass
    return out


def _pseudo_mouse(prep: pd.DataFrame, pleft: np.ndarray, levels: np.ndarray, rng) -> hybrid.Mouse:
    """Pseudo-session: new block sequence and stimulus sides, real contrast magnitudes."""
    left = rng.random(len(prep)) < pleft
    mag = np.abs(prep.signed_contrast.to_numpy())
    sc = np.round(np.where(left, mag, -mag), 4)
    sc = np.where(np.isin(sc, levels), sc, mag)  # a level unseen in the real session -> nearest seen
    df = pd.DataFrame({"signed_contrast": sc, "stim_left": left, "choice_left": False,
                       "pLeft": pleft, "correct": False})
    m = hybrid.Mouse([df])
    m.levels = levels
    m.Xc = (sc[:, None] == levels[None, :]).astype(float)
    return m


def _lags(x: np.ndarray, k: int) -> np.ndarray:
    return np.r_[np.zeros(k), x[:-k]] if k < len(x) else np.zeros(len(x))


def session_targets(trials: pd.DataFrame, rng: np.random.Generator, common=None):
    """Targets for one session, on the trials used for decoding.

    block      true block side (+-1) and N_PSEUDO pseudo-session versions
    prior      the mouse's subjective prior: action-kernel trace with the learning
               rate fitted to this session's choices; pseudo versions are traces of
               choices simulated from the same fitted model on pseudo-sessions
               (Findling et al. 2025)
    prior_cv   the same trace, but with the learning rate fitted WITHOUT the test fold
               (no leakage into the coupling analysis)
    base       behavioural covariates for the coupling analysis, also fold-wise: the
               fold-wise behavioural prior, win+lose traces, choice / reward / stimulus
               of the previous 3 trials, slow drift
    """
    raw = trials.sort_values("trial").reset_index(drop=True)
    prep = models.prepare_session(raw)          # drops no-go trials (as in the behaviour models)
    m = hybrid.Mouse([prep])
    use = (prep.pLeft != 0.5).to_numpy().copy()
    if common is not None:
        use = use & np.isin(prep.trial.to_numpy(), list(common))
    tid = prep.trial.to_numpy()[use]
    fit = hybrid.fit_model(m, "action", m.fit_rows)
    pseudo_b, pseudo_p = [], []
    for _ in range(N_PSEUDO):
        pl = pseudo_blocks(len(prep), rng)
        pseudo_b.append(2 * (pl[use] - 0.5) / 0.6)
        pm = _pseudo_mouse(prep, pl, m.levels, rng)
        sim = pm.with_choices(hybrid.simulate(pm, fit, rng))
        pseudo_p.append(sim.delta("a", fit["alpha_a"])[use])
    # contiguous folds over the decoding trials (identical to cv_ridge_r2)
    n_use = int(use.sum())
    use_idx = np.where(use)[0]
    fold = np.zeros(n_use, int)
    for k, idx in enumerate(np.array_split(np.arange(n_use), N_FOLDS)):
        fold[idx] = k
    prior_cv = np.zeros(n_use)
    prior_fold = np.zeros((n_use, N_FOLDS))  # column k: trace with alpha fitted without fold k
    wl_cv = np.zeros((n_use, 2))
    for k in range(N_FOLDS):
        test_rows = np.zeros(len(prep), bool)
        test_rows[use_idx[fold == k]] = True
        f_a = hybrid.fit_model(m, "action", m.fit_rows & ~test_rows)
        f_w = hybrid.fit_model(m, "win+lose", m.fit_rows & ~test_rows)
        prior_fold[:, k] = m.delta("a", f_a["alpha_a"])[use]
        prior_cv[fold == k] = prior_fold[fold == k, k]
        wl_cv[fold == k] = np.column_stack([m.delta("r", f_w["alpha_r"]), m.delta("e", f_w["alpha_e"])])[use][fold == k]
    tg = {"block": (2 * (prep.pLeft.to_numpy() - 0.5) / 0.6)[use],
          "pseudo": np.column_stack(pseudo_b) if pseudo_b else np.zeros((n_use, 0)),
          "prior": m.delta("a", fit["alpha_a"])[use],
          "prior_cv": prior_cv,
          "prior_fold": prior_fold,
          "pseudo_prior": np.column_stack(pseudo_p) if pseudo_p else np.zeros((n_use, 0)),
          "action": np.column_stack([m.delta("a", a)[use] for a in hybrid.A_GRID]),
          "bayes": m.bayes()[use]}
    tg["sc"] = prep.signed_contrast.to_numpy()[use]
    tn = np.linspace(-1, 1, len(prep))[use]
    c = 2 * prep.choice_left.to_numpy().astype(float) - 1
    r = 2 * prep.correct.to_numpy().astype(float) - 1
    st = 2 * prep.stim_left.to_numpy().astype(float) - 1
    lags = []
    for k in (1, 2, 3):  # pre-stimulus activity encodes the recent past: choice, reward, stimulus
        lc, lr = _lags(c, k), _lags(r, k)
        lags += [lc, lr, lc * lr, _lags(st, k)]
    # CV-fold indicators: contiguous folds give each fold's predictions its own offset
    fd = (fold[:, None] == np.arange(1, N_FOLDS)[None, :]).astype(float)
    tg["drift"] = np.column_stack([m.delta("a", 0.02)[use], tn, tn ** 2] + [x[use] for x in lags] + [fd])
    tg["base_prior"] = np.column_stack([prior_cv, wl_cv])
    # "saturated" behavioural basis (no fitted parameters, so no leakage): true block, Bayesian
    # posteriors at several hazard rates, stimulus- and choice-history traces at several rates
    hj = [int(np.argmin(np.abs(hybrid.H_GRID - h))) for h in (0.005, 0.02, 0.05, 0.2)]
    tg["sat"] = np.column_stack([(2 * (prep.pLeft.to_numpy() - 0.5) / 0.6)[use]]
                                + [m.bayes()[use, j] for j in hj]
                                + [m.delta(k, a)[use] for k in ("s", "a") for a in (0.05, 0.2, 0.5)])
    rt = prep["rt"].to_numpy() if "rt" in prep else np.full(len(prep), np.nan)
    tg["early"] = ~(rt[use] >= EARLY_RT)  # movement before/at stimulus onset (or unknown)
    tg["choice"] = prep.choice_left.to_numpy()[use].astype(float)
    beh = {"alpha_a_session": fit["alpha_a"], "w_a_session": fit["w_a"]}
    return tid, tg, beh


def session_prior_trace(trials: pd.DataFrame) -> np.ndarray:
    """Behavioural prior (action kernel, session-fitted rate) on the biased trials: used as
    a session-permutation null target for OTHER sessions."""
    prep = models.prepare_session(trials.sort_values("trial").reset_index(drop=True))
    m = hybrid.Mouse([prep])
    fit = hybrid.fit_model(m, "action", m.fit_rows)
    return m.delta("a", fit["alpha_a"])[m.fit_rows]


LOW_CONTRAST = 0.0625
EARLY_RT = 0.08  # s; earlier first movements indicate movement preparation before the stimulus


def coupling_by_contrast(tg: dict, yhat: np.ndarray, levels: np.ndarray, rows=None) -> dict:
    """Wald z of the decoded prior separately for 0%, low (6.25%) and higher contrasts,
    on an optional subset of trials (e.g. excluding early movements)."""
    rows = np.ones(len(yhat), bool) if rows is None else rows
    sc = tg["sc"][rows]
    a = np.abs(sc)
    cats = [(a == 0), (a > 0) & (a <= LOW_CONTRAST), (a > LOW_CONTRAST)]
    z = yhat[rows]
    if not np.isfinite(z).all() or z.std() == 0 or rows.sum() < 100:
        return {"zero": np.nan, "low6": np.nan, "high": np.nan}
    z = (z - z.mean()) / z.std()
    Xc = (sc[:, None] == levels[None, :]).astype(float)
    X = np.column_stack([Xc, tg["base_prior"][rows], tg["drift"][rows]] + [z * k for k in cats])
    _, w = hybrid.logreg(X, tg["choice"][rows])
    p = 1 / (1 + np.exp(-X @ w))
    H = (X * (p * (1 - p))[:, None]).T @ X + hybrid.RIDGE * np.eye(X.shape[1])
    se = np.sqrt(np.diag(np.linalg.inv(H)))[-3:]
    out = dict(zip(("zero", "low6", "high"), w[-3:] / se))
    # effect size: change in P(choice) per SD of the neural prior at p = 0.5 is ~ beta / 4
    out.update({f"dP_{k}": float(v) / 4 for k, v in zip(("zero", "low6", "high"), w[-3:])})
    return out


def coupling_single(tg: dict, yhat: np.ndarray, levels: np.ndarray, extra=None, rows=None, min_rows=100) -> tuple:
    """One coefficient for the standardised neural estimate over all contrasts.
    Returns (Wald z, coefficient). extra: additional base columns."""
    rows = np.ones(len(yhat), bool) if rows is None else rows
    z = yhat[rows]
    if not np.isfinite(z).all() or z.std() == 0 or rows.sum() < min_rows:
        return np.nan, np.nan
    z = (z - z.mean()) / z.std()
    sc = tg["sc"][rows]
    cols = [(sc[:, None] == levels[None, :]).astype(float), tg["base_prior"][rows], tg["drift"][rows]]
    if extra is not None:
        cols.append(extra[rows])
    X = np.column_stack(cols + [z])
    _, w = hybrid.logreg(X, tg["choice"][rows])
    p = 1 / (1 + np.exp(-X @ w))
    H = (X * (p * (1 - p))[:, None]).T @ X + hybrid.RIDGE * np.eye(X.shape[1])
    se = np.sqrt(np.linalg.inv(H)[-1, -1])
    return float(w[-1] / se), float(w[-1])


def synthetic_coupling_null(tg, yhat, target, levels, rng, k=50, extra=None):
    """Coupling expected from behavioural-model misspecification alone: a synthetic
    decoder output with the SAME correlation to the behavioural prior and the same
    temporal structure of its residual (circularly shifted, so its alignment with
    choices is destroyed). Returns (true wald, null mean, null sd)."""
    zy = (yhat - yhat.mean()) / (yhat.std() + 1e-12)
    zt = (target - target.mean()) / (target.std() + 1e-12)
    rho = float(np.mean(zy * zt))
    res = zy - rho * zt
    true, _ = coupling_single(tg, yhat, levels, extra)
    null = []
    n = len(zy)
    for _ in range(k):
        sh = int(rng.integers(n // 10, n - n // 10))
        null.append(coupling_single(tg, rho * zt + np.roll(res, sh), levels, extra)[0])
    null = np.array([v for v in null if np.isfinite(v)])
    return true, (null.mean() if len(null) else np.nan), (null.std() if len(null) else np.nan), rho


def _ac(x, lag):
    x = np.asarray(x, float) - np.mean(x)
    return float(np.sum(x[lag:] * x[:-lag]) / (np.sum(x * x) + 1e-12)) if len(x) > lag + 5 else np.nan


def _lowfreq(x, period=100):
    """Fraction of variance at periods longer than `period` trials."""
    x = np.asarray(x, float) - np.mean(x)
    f = np.fft.rfftfreq(len(x))
    pw = np.abs(np.fft.rfft(x)) ** 2
    return float(pw[(f > 0) & (f < 1 / period)].sum() / (pw[f > 0].sum() + 1e-12))


def choice_coupling(tg: dict, yhat: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Does a neural prior estimate predict choices beyond the behavioural model?

    For each column of yhat (true decoder, then pseudo decoders): logistic model of
    choice with psychometric biases + behavioural prior trace + the standardised
    neural estimate, split by low/high contrast. Returns (n_cols, 2) coefficients
    [v_low, v_high]."""
    sc = tg["sc"]
    Xc = (sc[:, None] == levels[None, :]).astype(float)
    low = (np.abs(sc) <= LOW_CONTRAST).astype(float)
    base = np.column_stack([Xc, tg["base_prior"], tg["drift"]])
    out = np.full((yhat.shape[1], 4), np.nan)  # v_low, v_high, wald z_low, wald z_high
    w0 = None
    for j in range(yhat.shape[1]):
        z = yhat[:, j]
        if not np.isfinite(z).all() or z.std() == 0:
            continue
        z = (z - z.mean()) / z.std()
        X = np.column_stack([base, z * low, z * (1 - low)])
        _, w = hybrid.logreg(X, tg["choice"], w0)
        w0 = w
        out[j, :2] = w[-2:]
        if j == 0:  # Wald z of the true decoder's coefficients
            p = 1 / (1 + np.exp(-X @ w))
            H = (X * (p * (1 - p))[:, None]).T @ X + hybrid.RIDGE * np.eye(X.shape[1])
            se = np.sqrt(np.diag(np.linalg.inv(H)))[-2:]
            out[j, 2:] = w[-2:] / se
    return out


def _coupling_stats(tg: dict, yhat: np.ndarray) -> dict:
    """Coupling of the decoded subjective prior with choices, vs pseudo-session decoders."""
    v = choice_coupling(tg, yhat, np.unique(tg["sc"]))
    out = {}
    for i, name in enumerate(("low", "high")):
        true, null = v[0, i], v[1:, i]
        null = null[np.isfinite(null)]
        out[f"v_{name}"] = true
        out[f"z_couple_{name}"] = (true - null.mean()) / (null.std() + 1e-9) if len(null) > 10 else np.nan
        out[f"p_couple_{name}"] = (np.sum(null >= true) + 1) / (len(null) + 1) if len(null) > 10 else np.nan
        out[f"wald_z_{name}"] = v[0, 2 + i]  # primary: coefficient vs 0, drift controlled
    lev = np.unique(tg["sc"])
    for k, val in coupling_by_contrast(tg, yhat[:, 0], lev).items():
        out[k if k.startswith("dP_") else f"wz_{k}"] = val
    for k, val in coupling_by_contrast(tg, yhat[:, 0], lev, rows=~tg["early"]).items():
        out[(k + "_noearly") if k.startswith("dP_") else f"wz_{k}_noearly"] = val
    out["frac_early"] = float(tg["early"].mean())
    return out


_REGIONS = None


def _cosmos(atlas_ids: np.ndarray) -> np.ndarray:
    global _REGIONS
    if _REGIONS is None:
        from iblatlas.regions import BrainRegions
        _REGIONS = BrainRegions()
    out = np.asarray(_REGIONS.id2acronym(atlas_ids, mapping="Cosmos"), dtype=object)
    out[np.asarray(atlas_ids) < 0] = "unknown"
    return out


MOVE_FEATURES = ["me_left", "me_right", "pupil", "wheel_disp", "wheel_speed", "licks"]


def movement_matrix(move: pd.DataFrame, tid: np.ndarray) -> np.ndarray:
    """z-scored pre-stimulus movement features aligned to the decoding trials (NaN -> 0)."""
    M = move.drop_duplicates("trial").set_index("trial").reindex(tid)
    cols = []
    for c in MOVE_FEATURES:
        if c not in M or M[c].notna().sum() < 50:
            continue
        x = M[c].to_numpy(float)
        if c in ("licks", "wheel_disp", "wheel_speed"):
            x = np.log1p(np.clip(x, 0, None) * (100 if c == "wheel_disp" else 1))
        x = (x - np.nanmean(x)) / (np.nanstd(x) + 1e-9)
        cols.append(np.nan_to_num(x))
    return np.column_stack(cols) if cols else np.zeros((len(tid), 0))


def analyse_session(eid: str, trials: pd.DataFrame, probes: list[tuple[dict, pd.DataFrame]], seed: int = 0,
                    perm_traces: list | None = None, move: pd.DataFrame | None = None):
    """probes: list of (npz arrays, units table). Returns one row per (level, region):
    level 'beryl' (~300 regions), 'cosmos' (~10 divisions) and 'all' (all units).
    perm_traces: behavioural prior traces of OTHER sessions (session-permutation null)."""
    rng = np.random.default_rng(seed)
    common = None
    for arr, _ in probes:  # trials present in every probe (stimOn_times defined)
        common = set(arr["trial"].tolist()) if common is None else common & set(arr["trial"].tolist())
    tid, tg, beh = session_targets(trials, rng, common)
    if len(tid) < MIN_TRIALS:
        return []
    blocks, regions, rates, atlas = [], [], [], []
    for arr, units in probes:
        pos = pd.Series(np.arange(len(arr["trial"])), index=arr["trial"])
        idx = pos.reindex(tid).to_numpy()
        blocks.append(arr["counts_pre"][:, idx.astype(int)].T.astype(float))
        regions.append(units.region.to_numpy())
        atlas.append(units.atlas_id.to_numpy())
        rates.append(units.firing_rate.to_numpy())
    if not blocks:
        return []
    Xall, beryl, fr = np.hstack(blocks), np.concatenate(regions), np.concatenate(rates)
    cos = _cosmos(np.concatenate(atlas).astype(int))
    valid = ~np.isin(beryl, list(EXCLUDE_REGIONS))
    groups = [("beryl", r, beryl == r) for r in sorted(set(beryl) - EXCLUDE_REGIONS)]
    groups += [("cosmos", r, (cos == r) & valid) for r in sorted(set(cos) - EXCLUDE_REGIONS)]
    groups += [("all", "all", valid)]
    n = len(tid)
    perm = [t[:n] for t in (perm_traces or []) if len(t) >= n][:N_PSEUDO]
    P = np.column_stack(perm) if perm else np.zeros((n, 0))
    Y = np.column_stack([tg["block"], tg["pseudo"], tg["prior"], tg["pseudo_prior"], tg["prior_cv"], P,
                         tg["action"], tg["bayes"]])
    i_prior = 1 + N_PSEUDO
    i_cv = 2 + 2 * N_PSEUDO
    i_perm = i_cv + 1
    i_act = i_perm + P.shape[1]
    nA = tg["action"].shape[1]
    half = np.arange(n) < n // 2
    Mv = movement_matrix(move, tid) if move is not None else np.zeros((n, 0))
    tg_mv = dict(tg, drift=np.column_stack([tg["drift"], Mv])) if Mv.shape[1] else None
    rows = []
    for level, r, cols in groups:
        X = Xall[:, cols]
        X = X[:, X.std(0) > 0]
        if X.shape[1] < MIN_UNITS:
            continue
        r2, preds = cv_ridge_r2(X, Y)
        pred = preds[:, 0]
        r2_true, r2_null = r2[0], r2[1:1 + N_PSEUDO]
        r2_prior, r2_pnull = r2[i_prior], r2[i_prior + 1:i_cv]
        r2_perm = r2[i_perm:i_act]
        r2_act = r2[i_act:i_act + nA]
        r2_bay = r2[i_act + nA:]
        left = tg["block"] > 0
        d = np.abs(X[left].mean(0) - X[~left].mean(0)) / (X.std(0) + 1e-6)
        row = {
            # coupling: true = decoder of the fold-wise prior; null = pseudo-prior decoders
            **_coupling_stats(tg, np.column_stack([preds[:, i_cv], preds[:, i_prior + 1:i_cv]])),
            "eid": eid, "level": level, "region": r, "n_units": X.shape[1], "n_trials": n,
            "r2_block": r2_true, "null_mean": r2_null.mean(), "null_sd": r2_null.std(),
            "z_block": (r2_true - r2_null.mean()) / (r2_null.std() + 1e-9),
            "p_block": (np.sum(r2_null >= r2_true) + 1) / (N_PSEUDO + 1),
            "r2_prior": r2_prior, "z_prior": (r2_prior - np.nanmean(r2_pnull)) / (np.nanstd(r2_pnull) + 1e-9),
            "p_prior": (np.sum(r2_pnull >= r2_prior) + 1) / (N_PSEUDO + 1), **beh,
            "n_perm": len(r2_perm),
            "z_prior_perm": ((r2_prior - np.nanmean(r2_perm)) / (np.nanstd(r2_perm) + 1e-9)) if len(r2_perm) > 10 else np.nan,
            "p_prior_perm": ((np.sum(r2_perm >= r2_prior) + 1) / (len(r2_perm) + 1)) if len(r2_perm) > 10 else np.nan,
            "alpha_neural_action_explor": hybrid.A_GRID[int(np.nanargmax(r2_act))],
            "r2_action_best": np.nanmax(r2_act),
            "h_neural_explor": hybrid.H_GRID[int(np.nanargmax(r2_bay))], "r2_bayes_best": np.nanmax(r2_bay),
            **fit_switch(*switch_curve(pred, tg["block"])[:2]),
            "n_switches": switch_curve(pred, tg["block"])[2],
            "pre_rate_hz": X.mean() / 0.5, "unit_rate_hz": float(np.mean(fr[cols])),
            "block_mod_d": float(np.mean(d)),
        }
        if tg_mv is not None:
            lev = np.unique(tg["sc"])
            # (a) movements added to the choice model
            for k, v in coupling_by_contrast(tg_mv, preds[:, i_cv], lev).items():
                row[(k + "_move") if k.startswith("dP_") else f"wz_{k}_move"] = v
            if level in ("all", "cosmos"):
                # (b) movement-related variance removed from the neural activity before decoding
                M1 = np.column_stack([np.ones(n), Mv])
                beta = np.linalg.lstsq(M1, X, rcond=None)[0]
                Xr = X - M1 @ beta + X.mean(0)
                row["move_r2_neural"] = float(1 - Xr.var(0).sum() / (X.var(0).sum() + 1e-9))
                Yr = np.column_stack([tg["prior"], tg["pseudo_prior"], tg["prior_cv"], P])
                r2r, pr_r = cv_ridge_r2(Xr[:, Xr.std(0) > 0], Yr)
                npz = tg["pseudo_prior"].shape[1]
                r2r_null = r2r[1:1 + npz]
                row["z_prior_moveres"] = (r2r[0] - np.nanmean(r2r_null)) / (np.nanstd(r2r_null) + 1e-9)
                r2r_perm = r2r[2 + npz:]
                if len(r2r_perm) > 10:
                    row["z_prior_perm_moveres"] = (r2r[0] - np.nanmean(r2r_perm)) / (np.nanstd(r2r_perm) + 1e-9)
                pr_r = pr_r[:, :2 + npz]  # keep columns up to prior_cv for the coupling below
                for k, v in coupling_by_contrast(tg_mv, pr_r[:, -1], lev).items():
                    row[(k + "_moveres") if k.startswith("dP_") else f"wz_{k}_moveres"] = v
                cw = choice_coupling(tg_mv, pr_r[:, -1:], lev)
                row["wald_z_low_moveres"], row["wald_z_high_moveres"] = cw[0, 2], cw[0, 3]
        if level in ("all", "cosmos"):  # within-session split-half reliability of prior encoding
            Yh = np.column_stack([tg["prior"], tg["pseudo_prior"]])
            for name, sel in (("h1", half), ("h2", ~half)):
                if sel.sum() >= 120:
                    r2h, _ = cv_ridge_r2(X[sel], Yh[sel])
                    row[f"z_prior_{name}"] = (r2h[0] - np.nanmean(r2h[1:])) / (np.nanstd(r2h[1:]) + 1e-9)
                    row[f"r2_prior_{name}"] = r2h[0]
            # ---- misspecification tests (round-2 review)
            lev = np.unique(tg["sc"])
            yh = preds[:, i_cv]
            extra_mv = Mv if Mv.shape[1] else None
            sat = np.column_stack([tg["sat"], Mv]) if Mv.shape[1] else tg["sat"]
            t0, m0, s0, rho = synthetic_coupling_null(tg, yh, tg["prior_cv"], lev, rng, extra=extra_mv)
            t1, m1, s1, _ = synthetic_coupling_null(tg, yh, tg["prior_cv"], lev, rng, extra=sat)
            row.update({"rho_decoder_prior": rho,
                        "wald_all": t0, "wald_all_synnull_mean": m0, "z_vs_synnull": (t0 - m0) / (s0 + 1e-9),
                        "wald_all_sat": t1, "wald_all_sat_synnull_mean": m1, "z_sat_vs_synnull": (t1 - m1) / (s1 + 1e-9)})
            zc = np.abs(tg["sc"]) == 0
            row["wald_zero_sat"] = coupling_single(tg, yh, lev, sat, rows=zc, min_rows=40)[0]
            # cross-validated session selection: coupling on the 2nd half only
            row["wald_all_h2"], row["beta_all_h2"] = coupling_single(tg, yh, lev, extra_mv, rows=~half)
            row["wald_all_sat_h2"] = coupling_single(tg, yh, lev, sat, rows=~half)[0]
            # null diagnostics: autocorrelation / low-frequency power of the targets
            pp = tg["pseudo_prior"]
            row.update({"ac10_true": _ac(tg["prior"], 10), "ac50_true": _ac(tg["prior"], 50),
                        "lf_true": _lowfreq(tg["prior"]),
                        "ac10_pseudo": np.mean([_ac(pp[:, j], 10) for j in range(min(20, pp.shape[1]))]),
                        "ac50_pseudo": np.mean([_ac(pp[:, j], 50) for j in range(min(20, pp.shape[1]))]),
                        "lf_pseudo": np.mean([_lowfreq(pp[:, j]) for j in range(min(20, pp.shape[1]))]),
                        "r2_pseudo_mean": float(np.nanmean(r2_pnull)), "r2_pseudo_sd": float(np.nanstd(r2_pnull)),
                        "r2_perm_mean": float(np.nanmean(r2_perm)) if len(r2_perm) else np.nan,
                        "r2_perm_sd": float(np.nanstd(r2_perm)) if len(r2_perm) else np.nan})
            if P.shape[1]:
                row.update({"ac10_perm": np.mean([_ac(P[:, j], 10) for j in range(min(20, P.shape[1]))]),
                            "ac50_perm": np.mean([_ac(P[:, j], 50) for j in range(min(20, P.shape[1]))]),
                            "lf_perm": np.mean([_lowfreq(P[:, j]) for j in range(min(20, P.shape[1]))])})
        rows.append(row)
    return rows


# ---------------------------------------------------------------- step 14 (review round 3)
def cv_ridge_folds(X: np.ndarray, y: np.ndarray, n_folds: int = N_FOLDS):
    """Contiguous-fold ridge decoding of one target (same folds and lambdas as cv_ridge_r2).
    Returns the out-of-fold prediction at the best lambda, and per fold: test correlation,
    training (in-sample) correlation, and the cosine of the fold's weights with the weights
    of all other folds (are the decoders of different folds the same axis?)."""
    n = len(X)
    folds = np.array_split(np.arange(n), n_folds)
    pred = np.zeros((len(LAMBDAS), n))
    Ws = np.zeros((len(LAMBDAS), n_folds, X.shape[1]))
    r_tr = np.zeros((len(LAMBDAS), n_folds))
    for k, te in enumerate(folds):
        tr = np.setdiff1d(np.arange(n), te)
        mu, sd = X.mean(0), X.std(0) + 1e-6  # common scaling so that fold weights are comparable
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        ym = y[tr].mean()
        U, s, Vt = np.linalg.svd(Xtr, full_matrices=False)
        Uty = U.T @ (y[tr] - ym)
        for i, lam in enumerate(LAMBDAS):
            w = Vt.T @ ((s / (s ** 2 + lam)) * Uty)
            Ws[i, k] = w
            pred[i, te] = Xte @ w + ym
            r_tr[i, k] = np.corrcoef(Xtr @ w, y[tr])[0, 1]
    r2 = 1 - ((pred - y[None]) ** 2).sum(1) / (((y - y.mean()) ** 2).sum() + 1e-12)
    b = int(np.argmax(r2))
    r_te = np.array([np.corrcoef(pred[b, te], y[te])[0, 1] if y[te].std() > 0 else np.nan for te in folds])
    W = Ws[b]
    cos = []
    for k in range(n_folds):
        o = W[np.arange(n_folds) != k].mean(0)
        cos.append(float(W[k] @ o / (np.linalg.norm(W[k]) * np.linalg.norm(o) + 1e-12)))
    return pred[b], float(r2[b]), r_te, r_tr[b], np.array(cos), folds


def cv_ridge_crossfit(X: np.ndarray, Yf: np.ndarray, y_cv: np.ndarray, n_folds: int = N_FOLDS):
    """Fully cross-fitted version of cv_ridge_folds. For outer fold k, the training target is
    Yf[:, k] (learning rate fitted without fold k), units are z-scored with training-fold
    statistics, and lambda is chosen by an inner contiguous cross-validation over the remaining
    folds. Diagnostics are computed against y_cv, the out-of-fold target used for coupling.
    Returns the same tuple as cv_ridge_folds."""
    n = len(X)
    folds = np.array_split(np.arange(n), n_folds)
    pred = np.zeros(n)
    W = np.zeros((n_folds, X.shape[1]))
    r_tr = np.zeros(n_folds)

    def ridge(Xa, ya, lam):
        U, s, Vt = np.linalg.svd(Xa, full_matrices=False)
        return Vt.T @ ((s / (s ** 2 + lam)) * (U.T @ ya))

    for k, te in enumerate(folds):
        inner = [f for j, f in enumerate(folds) if j != k]
        tr = np.concatenate(inner)
        y = Yf[:, k]
        score = np.zeros(len(LAMBDAS))
        for j, vf in enumerate(inner):  # inner CV: leave one training fold out
            it = np.concatenate([f for i, f in enumerate(inner) if i != j])
            mu, sd = X[it].mean(0), X[it].std(0) + 1e-6
            ym = y[it].mean()
            U, s, Vt = np.linalg.svd((X[it] - mu) / sd, full_matrices=False)
            Uty = U.T @ (y[it] - ym)
            Xv = (X[vf] - mu) / sd
            for i, lam in enumerate(LAMBDAS):
                score[i] += ((Xv @ (Vt.T @ ((s / (s ** 2 + lam)) * Uty)) + ym - y[vf]) ** 2).sum()
        lam = LAMBDAS[int(np.argmin(score))]
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xtr = (X[tr] - mu) / sd
        ym = y[tr].mean()
        w = ridge(Xtr, y[tr] - ym, lam)
        W[k] = w
        pred[te] = (X[te] - mu) / sd @ w + ym
        r_tr[k] = np.corrcoef(Xtr @ w, y[tr])[0, 1]
    r2 = 1 - ((pred - y_cv) ** 2).sum() / (((y_cv - y_cv.mean()) ** 2).sum() + 1e-12)
    r_te = np.array([np.corrcoef(pred[te], y_cv[te])[0, 1] if y_cv[te].std() > 0 else np.nan for te in folds])
    cos = []
    for k in range(n_folds):
        o = W[np.arange(n_folds) != k].mean(0)
        cos.append(float(W[k] @ o / (np.linalg.norm(W[k]) * np.linalg.norm(o) + 1e-12)))
    return pred, float(r2), r_te, r_tr, np.array(cos), folds


def analyse_coupling(eid: str, trials: pd.DataFrame, probes: list, seed: int = 0, move: pd.DataFrame | None = None):
    """Coupling only (no pseudo-session decoding), levels 'all' and 'cosmos':
    base and saturated behavioural models, each with the synthetic-decoder null, on the
    neural activity as recorded and after regressing out pre-stimulus movements; and the
    fold-level diagnostics of the decoder sign."""
    rng = np.random.default_rng(seed)
    common = None
    for arr, _ in probes:
        common = set(arr["trial"].tolist()) if common is None else common & set(arr["trial"].tolist())
    tid, tg, _ = session_targets(trials, rng, common)
    if len(tid) < MIN_TRIALS:
        return []
    blocks, atlas, beryl = [], [], []
    for arr, units in probes:
        pos = pd.Series(np.arange(len(arr["trial"])), index=arr["trial"])
        idx = pos.reindex(tid).to_numpy()
        blocks.append(arr["counts_pre"][:, idx.astype(int)].T.astype(float))
        atlas.append(units.atlas_id.to_numpy())
        beryl.append(units.region.to_numpy())
    Xall, beryl = np.hstack(blocks), np.concatenate(beryl)
    cos = _cosmos(np.concatenate(atlas).astype(int))
    valid = ~np.isin(beryl, list(EXCLUDE_REGIONS))
    groups = [("cosmos", r, (cos == r) & valid) for r in sorted(set(cos) - EXCLUDE_REGIONS)]
    groups += [("all", "all", valid)]
    n = len(tid)
    half = np.arange(n) < n // 2
    zc = np.abs(tg["sc"]) == 0
    lev = np.unique(tg["sc"])
    Mv = movement_matrix(move, tid) if move is not None else np.zeros((n, 0))
    has_mv = Mv.shape[1] > 0
    extra_b = Mv if has_mv else None
    sat = np.column_stack([tg["sat"], Mv]) if has_mv else tg["sat"]
    target = tg["prior_cv"]
    rows = []
    for level, r, cols in groups:
        X = Xall[:, cols]
        X = X[:, X.std(0) > 0]
        if X.shape[1] < MIN_UNITS:
            continue
        row = {"eid": eid, "level": level, "region": r, "n_units": X.shape[1], "n_trials": n,
               "has_video": has_mv}
        variants = [("", X)]
        if has_mv:
            M1 = np.column_stack([np.ones(n), Mv])
            Xr = X - M1 @ np.linalg.lstsq(M1, X, rcond=None)[0] + X.mean(0)
            variants.append(("_moveres", Xr[:, Xr.std(0) > 0]))
        for sfx, Xv in variants:
            if CROSSFIT:
                yh, r2, r_te, r_tr, cs, folds = cv_ridge_crossfit(Xv, tg["prior_fold"], target)
            else:
                yh, r2, r_te, r_tr, cs, folds = cv_ridge_folds(Xv, target)
            t0, m0, s0, rho = synthetic_coupling_null(tg, yh, target, lev, rng, extra=extra_b)
            t1, m1, s1, _ = synthetic_coupling_null(tg, yh, target, lev, rng, extra=sat)
            _, b1 = coupling_single(tg, yh, lev, sat)
            row.update({f"r2_cv{sfx}": r2, f"rho_decoder_prior{sfx}": rho,
                        f"wald_base{sfx}": t0, f"z_base_vs_syn{sfx}": (t0 - m0) / (s0 + 1e-9),
                        f"wald_sat{sfx}": t1, f"syn_sat_mean{sfx}": m1, f"z_sat_vs_syn{sfx}": (t1 - m1) / (s1 + 1e-9),
                        f"dP_sat{sfx}": b1 / 4 if np.isfinite(b1) else np.nan,
                        f"wald_zero_sat{sfx}": coupling_single(tg, yh, lev, sat, rows=zc, min_rows=40)[0],
                        f"wald_sat_h2{sfx}": coupling_single(tg, yh, lev, sat, rows=~half)[0]})
            fid = np.zeros(n, int)
            for k, te in enumerate(folds):
                fid[te] = k
            fm_y = pd.Series(yh).groupby(fid).transform("mean").to_numpy()
            fm_t = pd.Series(target).groupby(fid).transform("mean").to_numpy()
            row[f"rho_within{sfx}"] = float(np.corrcoef(yh - fm_y, target - fm_t)[0, 1])
            row[f"rho_between{sfx}"] = float(np.corrcoef(pd.Series(yh).groupby(fid).mean(),
                                                          pd.Series(target).groupby(fid).mean())[0, 1])
            if sfx == "":
                # fold-level decoder sign: test vs training correlation, weight stability, and the
                # coupling inside each fold (does its sign follow the fold's decoder sign?)
                for k, te in enumerate(folds):
                    rk = np.zeros(n, bool)
                    rk[te] = True
                    row[f"r_test_f{k}"] = r_te[k]
                    row[f"r_train_f{k}"] = r_tr[k]
                    row[f"cos_w_f{k}"] = cs[k]
                    row[f"wald_f{k}"] = coupling_single(tg, yh, lev, extra_b, rows=rk, min_rows=60)[0]
        rows.append(row)
    return rows

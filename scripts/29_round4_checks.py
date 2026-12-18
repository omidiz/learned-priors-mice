"""Round-4 review checks (no new data; runs in seconds-minutes from committed results).

  A. Bayesian scaling: log-log slope of prior weight w_r on logit sensitivity (all sessions
     and cross-split), compared with ideal Bayesian observers on the IBL contrast set that
     differ only in sensory noise (shared prior belief), with a softmax decision rule; and
     with observers that differ only in decision noise.
  B. Split-half reliability of w_r controlling all covariates, with logit sensitivity in
     place of raw accuracy (Fig 3D covariate).
  C. Midbrain (Cosmos MB): unit share and prior decoding per Beryl nucleus (descriptive).
  A2. The same ideal observers analysed with the mouse pipeline: IBL-like sessions (90 unbiased
     trials, then 0.2/0.8 blocks of 20-100 trials), the win+lose model fitted on the biased
     trials (prior weight w_r) and the lapse-corrected logit sensitivity of
     scripts/26_sensitivity_logit.py; five seeds per condition. Points are written to
     ideal_observer_points.csv (mice: mouse_scaling_points.csv) for fig. S3.
  A3. Mouse slope (bootstrap over mice) against each observer slope: difference and p value.

    python scripts/29_round4_checks.py --out results/step14/round4 [--sections AB]
    (section C needs iblatlas; without it the previous section C is kept from the output file)

    python scripts/29_round4_checks.py --out results/step14/round4
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from priorspeed import hybrid  # noqa: E402

LEVELS = np.array([0, 0.0625, 0.125, 0.25, 1.0])


def ideal_observer(sig, beta, rng, n=60000):
    pl = np.repeat(rng.choice([0.2, 0.8], size=n // 50 + 1), 50)[:n]
    left = rng.random(n) < pl
    c = rng.choice(LEVELS, n)
    sc = np.where(left, c, -c)
    x = sc + rng.normal(0, sig, n)
    ll = np.mean([norm.pdf(x, m, sig) for m in LEVELS], 0)
    lr = np.mean([norm.pdf(x, -m, sig) for m in LEVELS], 0)
    lo = np.log(pl / (1 - pl)) + np.log(ll + 1e-300) - np.log(lr + 1e-300)
    cho = (rng.random(n) < 1 / (1 + np.exp(-beta * lo))).astype(float)
    lev = np.unique(sc)
    X = np.column_stack([(sc[:, None] == lev).astype(float), 2 * (pl - 0.5) / 0.6])
    _, w = hybrid.logreg(X, cho)
    coef = dict(zip(lev, w[:-1], strict=True))
    return np.mean([(coef[m] - coef[-m]) / 2 for m in (0.0625, 0.125)]), w[-1]


def slope(x, y):
    r = stats.linregress(np.log(x), np.log(y))
    return {"slope": round(float(r.slope), 3), "ci": [round(float(r.slope - 1.96 * r.stderr), 3),
                                                     round(float(r.slope + 1.96 * r.stderr), 3)]}


def _s26():
    spec = importlib.util.spec_from_file_location("s26", ROOT / "scripts/26_sensitivity_logit.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def ibl_session(rng, sig, beta, n=600, n_unb=90):
    """One IBL-like session of an ideal observer with the true block prior (prepared trials)."""
    from priorspeed import models
    pl = np.full(n, 0.5)
    t, cur = n_unb, rng.choice([0.2, 0.8])
    while t < n:
        L = int(np.clip(rng.exponential(60), 20, 100))
        pl[t:t + L] = cur
        cur, t = 1 - cur, t + L
    left = rng.random(n) < pl
    c = rng.choice(LEVELS, n)
    sc = np.where(left, c, -c)
    x = sc + rng.normal(0, sig, n)
    ll = np.mean([norm.pdf(x, m, sig) for m in LEVELS], 0)
    lr = np.mean([norm.pdf(x, -m, sig) for m in LEVELS], 0)
    lo = np.log(pl / (1 - pl)) + np.log(ll + 1e-300) - np.log(lr + 1e-300)
    cl = rng.random(n) < 1 / (1 + np.exp(-np.clip(beta * lo, -500, 500)))
    df = pd.DataFrame({"trial": np.arange(n), "contrastLeft": np.where(left, c, np.nan),
                       "contrastRight": np.where(left, np.nan, c), "choice": np.where(cl, 1, -1),
                       "probabilityLeft": pl, "feedbackType": np.where(cl == left, 1, -1)})
    return models.prepare_session(df)


def observer_pipeline(sig, beta, rng, s26, n_sess=100):
    """(logit sensitivity, win+lose w_r, coefficient on the true block prior) of one observer."""
    m = hybrid.Mouse([ibl_session(rng, sig, beta) for _ in range(n_sess)])
    f = hybrid.fit_model(m, "win+lose", m.fit_rows)
    s = s26.measures(None, m, np.ones(len(m.sc), bool), (f["alpha_r"], f["alpha_e"]))["s_logit"]
    r = m.fit_rows
    _, w = hybrid.logreg(np.column_stack([m.Xc[r], 2 * (m.pL[r] - 0.5) / 0.6]), m.cho[r])
    return s, f["w_r"], w[-1]


def ideal_pipeline(seeds=range(5)):
    s26 = _s26()
    sigs = [0.05, 0.08, 0.12, 0.18, 0.25, 0.35]
    conds = {f"sensory_noise_only_beta_{b}": [(s, 50.0 if b == "inf" else b) for s in sigs]
             for b in (0.5, 1.0, 2.0, "inf")}
    conds["decision_noise_only_sigma_0.15"] = [(0.15, b) for b in (0.4, 0.7, 1.0, 1.5, 2.5)]
    out, pts = {}, []
    for name, grid in conds.items():
        sl_w, sl_t, wr = [], [], []
        for seed in seeds:
            rng = np.random.default_rng(1000 + seed)
            v = np.array([observer_pipeline(sg, b, rng, s26) for sg, b in grid])
            pts += [{"condition": name, "seed": seed, "sigma": sg, "kappa": b, "s_logit": s, "w_r": w,
                     "w_true_prior": wt} for (sg, b), (s, w, wt) in zip(grid, v, strict=True)]
            sl_w.append(np.polyfit(np.log(v[:, 0]), np.log(v[:, 1]), 1)[0])
            sl_t.append(np.polyfit(np.log(v[:, 0]), np.log(v[:, 2]), 1)[0])
            wr.append(np.median(v[:, 1]))
        out[name] = {"slope_w_r": {"mean": round(float(np.mean(sl_w)), 3),
                                   "range": [round(float(min(sl_w)), 3), round(float(max(sl_w)), 3)]},
                     "slope_true_prior_coefficient": {"mean": round(float(np.mean(sl_t)), 3),
                                                      "range": [round(float(min(sl_t)), 3), round(float(max(sl_t)), 3)]},
                     "median_w_r": round(float(np.mean(wr)), 2), "seeds": len(sl_w),
                     "slopes_by_seed": [round(float(x), 4) for x in sl_w]}
    return out, pd.DataFrame(pts)


def compare_slopes(mouse_x, mouse_y, ideal, n_boot=10000, seed=3):
    """Mouse log-log slope (bootstrap over mice) against each observer's slope (mean over seeds):
    difference, bootstrap 95% CI of the difference and a two-sided bootstrap p value."""
    lx, ly = np.log(np.asarray(mouse_x)), np.log(np.asarray(mouse_y))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(lx), (n_boot, len(lx)))
    bs = np.array([np.polyfit(lx[i], ly[i], 1)[0] for i in idx])
    b0 = float(np.polyfit(lx, ly, 1)[0])
    res = {"mouse_slope": round(b0, 3), "mouse_bootstrap_ci": [round(float(q), 3) for q in np.percentile(bs, [2.5, 97.5])]}
    for name, v in ideal.items():
        d = bs - v["slope_w_r"]["mean"]
        p = 2 * min((d >= 0).mean(), (d <= 0).mean())
        res[name] = {"difference": round(b0 - v["slope_w_r"]["mean"], 3),
                     "ci": [round(float(q), 3) for q in np.percentile(d, [2.5, 97.5])],
                     "p_bootstrap": round(float(max(p, 1 / n_boot)), 4)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/step14/round4")
    ap.add_argument("--sections", default="ABC", help="any of A, B, C (A includes A2)")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    prev_f = out / "summary_round4.json"
    prev = json.loads(prev_f.read_text()) if prev_f.exists() else {}
    meta = pd.read_csv(ROOT / "results/step03/mouse_meta.csv").set_index("subject")
    wt = set(meta[meta.group == "wt"].index)
    L = pd.read_csv(ROOT / "results/step14/sensitivity_logit/sensitivity_logit_measures.csv")
    F = pd.read_csv(ROOT / "results/step03/winlose/model_fits.csv")
    F = F[(F.model == "win+lose") & F.subject.isin(wt)]
    W = F.pivot_table(index="subject", columns="subset", values="w_r")
    R = {}

    # A. scaling
    A = L[L.subset == "all"].set_index("subject")[["s_logit"]].join(W["all"].rename("w")).dropna()
    A = A[(A.s_logit > 0) & (A.w > 0)]
    S = L.set_index(["subject", "subset"]).s_logit.unstack("subset")
    c = pd.concat([S.h1.rename("s1"), S.h2.rename("s2"), W.h1.rename("w1"), W.h2.rename("w2")], axis=1).dropna()
    c = c[(c[["s1", "s2", "w1", "w2"]] > 0).all(axis=1)]
    rel = float(np.corrcoef(np.log(c.s1), np.log(c.s2))[0, 1])
    cross = (slope(c.s1, c.w2)["slope"] + slope(c.s2, c.w1)["slope"]) / 2
    R["A_mice"] = {"n": len(A), "all_sessions": slope(A.s_logit, A.w),
                   "cross_split_mean_slope": round(cross, 3), "log_s_half_reliability": round(rel, 3),
                   "cross_split_corrected": round(cross / rel, 3),
                   "logit_s_range_5_95": [round(float(q), 2) for q in A.s_logit.quantile([0.05, 0.95])]}
    rng = np.random.default_rng(2)
    sigs = [0.05, 0.08, 0.12, 0.18, 0.25, 0.35]
    sim = {}
    for beta in (0.5, 1.0, 2.0, np.inf):
        sw = [ideal_observer(s, 50.0 if beta == np.inf else beta, rng) for s in sigs]
        s_, w_ = map(np.array, zip(*sw, strict=True))
        sim[f"sensory_noise_only_beta_{beta}"] = {"s_range": [round(float(s_.min()), 2), round(float(s_.max()), 2)],
                                                  "w_range": [round(float(w_.min()), 2), round(float(w_.max()), 2)],
                                                  "slope": round(float(np.polyfit(np.log(s_), np.log(w_), 1)[0]), 3)}
    sw = [ideal_observer(0.15, b, rng) for b in (0.4, 0.7, 1.0, 1.5, 2.5)]
    s_, w_ = map(np.array, zip(*sw, strict=True))
    sim["decision_noise_only_sigma_0.15"] = {"slope": round(float(np.polyfit(np.log(s_), np.log(w_), 1)[0]), 3)}
    R["A_ideal_observer"] = sim  # coefficient on the true block prior, contrast-coefficient sensitivity
    A.rename(columns={"w": "w_r"}).to_csv(out / "mouse_scaling_points.csv")
    if "A" in args.sections:
        R["A2_ideal_observer_mouse_pipeline"], P = ideal_pipeline()
        P.to_csv(out / "ideal_observer_points.csv", index=False)
    else:
        R["A2_ideal_observer_mouse_pipeline"] = prev.get("A2_ideal_observer_mouse_pipeline")
    R["A3_mouse_vs_ideal_slopes"] = compare_slopes(A.s_logit, A.w, R["A2_ideal_observer_mouse_pipeline"])

    # B. reliability with logit sensitivity as covariate
    spec = importlib.util.spec_from_file_location("s15", ROOT / "scripts/15_summarize_revision.py")
    s15 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s15)
    cov = pd.read_csv(ROOT / "results/step09/all/revision_cov.csv").set_index(["subject", "subset"]).unstack("subset")
    h = W[["h1", "h2"]].dropna().copy()
    for hh in ("h1", "h2"):
        for k in ("lapse", "median_rt", "frac_disengaged"):
            h[f"{k}_{hh}"] = cov[(k, hh)].reindex(h.index)
        h[f"slogit_{hh}"] = S[hh].reindex(h.index)
        h[f"acc_{hh}"] = cov[("sensitivity", hh)].reindex(h.index)
        h[f"logn_{hh}"] = np.log(cov[("n_trials", hh)].reindex(h.index))
    h = h.join(meta[["sex", "age_weeks_at_first_session"]]).dropna()
    h["sex"] = h.sex.astype(str)
    B = {"raw": s15.split_half(h, "h1", "h2")}
    for name, sens in (("all_covariates_raw_accuracy_v3", "acc"), ("all_covariates_logit_sensitivity", "slogit")):
        for hh in ("h1", "h2"):
            h[f"res_{hh}"] = s15.residualize(h, hh, [f"lapse_{hh}", f"{sens}_{hh}", f"median_rt_{hh}",
                                                     f"frac_disengaged_{hh}", f"logn_{hh}", "sex",
                                                     "age_weeks_at_first_session"])
        B[name] = s15.split_half(h, "res_h1", "res_h2")
    R["B_reliability_w_r"] = B
    # the same for every model weight shown in Fig 3D (logit sensitivity as the covariate)
    spec13 = importlib.util.spec_from_file_location("f13", ROOT / "scripts/13_figures.py")
    f13 = importlib.util.module_from_spec(spec13)
    spec13.loader.exec_module(f13)
    FA = f13.load(ROOT)[2]
    B4, B4P = {}, {}
    REV = pd.read_csv(ROOT / "results/step09/all/revision_fits.csv")
    U = REV[(REV.kind == "unbiased") & REV.subject.isin(wt)].pivot_table(index="subject", columns="subset", values="w_a")
    PERS = pd.DataFrame({"u1": U["h1"], "u2": U["h2"]})
    for lab, (model, col) in {"w_r (win+lose)": ("win+lose", "w_r"), "w_a (action)": ("action", "w_a"),
                              "w_b (bayes+action)": ("bayes+action", "w_b"), "w_b (bayes)": ("bayes", "w_b")}.items():
        g = FA[(FA.model == model) & FA.subject.isin(wt)].pivot_table(index="subject", columns="subset",
                                                                       values=col)[["h1", "h2"]].dropna()
        g = g.join(h.drop(columns=["h1", "h2", "res_h1", "res_h2"], errors="ignore"), how="inner")
        for hh in ("h1", "h2"):
            g[f"res_{hh}"] = s15.residualize(g, hh, [f"lapse_{hh}", f"slogit_{hh}", f"median_rt_{hh}",
                                                     f"frac_disengaged_{hh}", f"logn_{hh}", "sex",
                                                     "age_weeks_at_first_session"])
        B4[lab] = s15.split_half(g, "res_h1", "res_h2")
        # perseveration (unbiased-trial choice-trace weight, same half) together with all covariates
        gp = g.join(PERS, how="inner").dropna(subset=["u1", "u2"])
        for hh, uu in (("h1", "u1"), ("h2", "u2")):
            gp[f"res_{hh}"] = s15.residualize(gp, hh, [uu, f"lapse_{hh}", f"slogit_{hh}", f"median_rt_{hh}",
                                                       f"frac_disengaged_{hh}", f"logn_{hh}", "sex",
                                                       "age_weeks_at_first_session"])
        B4P[lab] = s15.split_half(gp, "res_h1", "res_h2")
    R["B_all_models_logit_covariates"] = B4
    R["B_all_models_logit_covariates_and_perseveration"] = B4P

    # C. midbrain nuclei
    try:
        from iblatlas.regions import BrainRegions
    except ImportError:
        BrainRegions = None
    if "C" not in args.sections or BrainRegions is None:
        R["C_midbrain_nuclei"] = prev.get("C_midbrain_nuclei")
        prev_f.write_text(json.dumps(R, indent=2, default=str))
        print(json.dumps({k: R[k] for k in ("A_mice", "A2_ideal_observer_mouse_pipeline", "A3_mouse_vs_ideal_slopes")}, indent=1))
        return
    br = BrainRegions()
    M = pd.read_csv(ROOT / "results/step13/neural_metrics.csv")
    M = M[M.subject.isin(wt) & (M.level == "beryl")]
    cos = {a: br.id2acronym(br.acronym2id(np.array([a])), mapping="Cosmos")[0] for a in M.region.unique()}
    mb = M[M.region.map(cos) == "MB"]
    tot = mb.n_units.sum()
    C = {}
    for r, g in mb.groupby("region"):
        e = {"units": int(g.n_units.sum()), "unit_share": round(float(g.n_units.sum() / tot), 3),
             "sessions": int(g.eid.nunique()), "mice": int(g.subject.nunique())}
        for col in ("z_prior", "z_prior_perm"):
            x = g.groupby("subject")[col].mean().dropna()
            if len(x) >= 5:
                e[col] = {"mean": round(float(x.mean()), 2), "p": float("%.2g" % stats.ttest_1samp(x, 0).pvalue),
                          "mice": len(x)}
        C[r] = e
    R["C_midbrain_nuclei"] = dict(sorted(C.items(), key=lambda kv: -kv[1]["units"]))
    (out / "summary_round4.json").write_text(json.dumps(R, indent=2, default=str))
    print(json.dumps({k: R[k] for k in ("A_mice", "A_ideal_observer", "B_reliability_w_r")}, indent=1))
    print({k: (v["unit_share"], v.get("z_prior_perm")) for k, v in list(R["C_midbrain_nuclei"].items())[:6]})


if __name__ == "__main__":
    main()

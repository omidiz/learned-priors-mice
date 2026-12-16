"""Round-4 review checks (no new data; runs in seconds-minutes from committed results).

  A. Bayesian scaling: log-log slope of prior weight w_r on logit sensitivity (all sessions
     and cross-split), compared with ideal Bayesian observers on the IBL contrast set that
     differ only in sensory noise (shared prior belief), with a softmax decision rule; and
     with observers that differ only in decision noise.
  B. Split-half reliability of w_r controlling all covariates, with logit sensitivity in
     place of raw accuracy (Fig 3D covariate).
  C. Midbrain (Cosmos MB): unit share and prior decoding per Beryl nucleus (descriptive).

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/step14/round4")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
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
    R["A_ideal_observer"] = sim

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
    B4 = {}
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
    R["B_all_models_logit_covariates"] = B4

    # C. midbrain nuclei
    from iblatlas.regions import BrainRegions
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

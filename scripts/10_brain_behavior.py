"""Step 05b: brain-wide prior encoding and its link to individual behaviour.

1. Replication: which regions encode the subjective prior? Fisher combination of
   the per-session pseudo-session p-values, Benjamini-Hochberg FDR (Beryl, Cosmos).
2. Between mice (wild type): does a mouse's behavioural prior weight / updating
   speed (all-session fits) relate to how strongly / how fast its brain encodes
   the prior? Neural z-scores are first residualised on log(#units) (more units ->
   better decoding). Spearman, plus partial versions controlling for lab.
   Pre-specified primary tests (level 'all'):
     H3a  prior weight (bayes w_b, action w_a)  vs  z_prior
     H3b  updating speed (action alpha_a)        vs  neural switch speed (early_frac)
3. Within sessions: the same relations with session-level behaviour fitted on the
   recorded session itself.
4. The original question: firing rate (pre-stimulus) vs updating speed, per region.

Example (Kaggle):
    python scripts/10_brain_behavior.py --neural-metrics results/neural_metrics.csv \
        --behavior results/step02 results/step03/winlose --meta results/step03/mouse_meta.csv --out results/step05
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from priorspeed.stats import read_all  # noqa: E402

BEHAV = {"w_b": ("bayes", "w_b", False), "w_a": ("action", "w_a", False),
         "alpha_a": ("action", "alpha_a", True), "h": ("bayes", "h", True),
         "w_r": ("win+lose", "w_r", False), "alpha_r": ("win+lose", "alpha_r", True)}
NEURAL = ["z_prior_res", "z_block_res", "early_frac", "switch_amp", "pre_rate_hz"]
PRIMARY = [("w_b", "z_prior_res"), ("w_a", "z_prior_res"), ("alpha_a", "early_frac")]


def bh(p):
    p = np.asarray(p, float)
    n = np.sum(np.isfinite(p))
    order = np.argsort(np.where(np.isfinite(p), p, np.inf))
    q = np.full(len(p), np.nan)
    prev = 1.0
    for rank, i in reversed(list(enumerate(order[:n], 1))):
        prev = min(prev, p[i] * n / rank)
        q[i] = prev
    return q


def spear(x, y):
    d = pd.concat([x, y], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 8:
        return {"n": len(d)}
    r, p = stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])
    return {"n": len(d), "rho": round(float(r), 3), "p": float("%.2g" % p)}


def partial_spear(x, y, lab):
    """Spearman after removing lab means from the ranks of x and y."""
    d = pd.concat([x.rename("x"), y.rename("y"), lab.rename("lab")], axis=1).dropna()
    if len(d) < 8:
        return {"n": len(d)}
    for c in ("x", "y"):
        d[c] = d[c].rank()
        d[c] = d[c] - d.groupby("lab")[c].transform("mean")
    r, p = stats.pearsonr(d.x, d.y)
    return {"n": len(d), "rho": round(float(r), 3), "p": float("%.2g" % p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neural-metrics", nargs="+", required=True)
    ap.add_argument("--behavior", nargs="+", required=True, help="dirs with model_fits/session_fits")
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", nargs="+", default=["wt"])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    M = pd.concat([pd.read_csv(f) for f in args.neural_metrics], ignore_index=True)
    meta = pd.read_csv(args.meta).set_index("subject")
    keep = set(meta[meta.group.isin(args.groups)].index)
    R = {"n_rows": len(M), "n_sessions": int(M.eid.nunique()), "n_mice": int(M.subject.nunique())}

    # residualise decoding z on log(n_units) within each level (more units -> higher z)
    for lv, g in M.groupby("level"):
        X = np.column_stack([np.ones(len(g)), np.log(g.n_units)])
        for z in ("z_prior", "z_block"):
            ok = np.isfinite(g[z])
            beta = np.linalg.lstsq(X[ok], g[z][ok], rcond=None)[0]
            M.loc[g.index, f"{z}_res"] = g[z] - X @ beta

    # ---------------------------------------------------------------- 1) replication
    rep = {}
    for lv in ("beryl", "cosmos", "all"):
        g = M[M.level == lv]
        comb = g.groupby("region").agg(n=("p_prior", "size"), z=("z_prior", "median"),
                                       chi=("p_prior", lambda p: -2 * np.log(p).sum()))
        comb = comb[comb.n >= 3]
        comb["p"] = stats.chi2.sf(comb.chi, 2 * comb.n)
        comb["q"] = bh(comb.p.to_numpy())
        comb.sort_values("p").to_csv(out / f"region_prior_encoding_{lv}.csv")
        rep[lv] = {"regions_tested": len(comb), "significant_q05": int((comb.q < 0.05).sum()),
                   "frac_sessions_p05": round(float((g.p_prior < 0.05).mean()), 3)}
        if lv == "cosmos":
            rep["cosmos_median_z"] = comb.z.round(2).to_dict()
        if lv == "beryl":
            rep["beryl_top15"] = comb.sort_values("p").head(15).z.round(2).to_dict()
    R["replication"] = rep

    # ---------------------------------------------------------------- behaviour tables
    F = read_all(args.behavior, "model_fits")
    F = F[F.subset == "all"].drop_duplicates(["subject", "model"])
    B = pd.DataFrame({k: F[F.model == m].set_index("subject")[c] for k, (m, c, _) in BEHAV.items()})
    for k, (_, _, lg) in BEHAV.items():
        if lg:
            B[k] = np.log10(B[k])
    B = B[B.index.isin(keep)]
    lab = meta.lab

    # ---------------------------------------------------------------- 2) between mice
    Ms = M[M.subject.isin(keep)]
    between, rows = {}, []
    for lv in ("all", "cosmos"):
        g = Ms[Ms.level == lv]
        N = g.groupby(["subject", "region"])[NEURAL].mean()
        for region, nr in N.groupby(level="region"):
            nr = nr.droplevel("region")
            for b in BEHAV:
                for n in NEURAL:
                    res = spear(B[b], nr[n])
                    if "rho" in res:
                        rows.append({"level": lv, "region": region, "behav": b, "neural": n, **res})
    T = pd.DataFrame(rows)
    T["q"] = np.nan
    for lv in T.level.unique():
        idx = T.level == lv
        T.loc[idx, "q"] = bh(T.loc[idx, "p"].to_numpy())
    T.sort_values("p").to_csv(out / "brain_behavior_between_mice.csv", index=False)
    Nall = Ms[Ms.level == "all"].groupby("subject")[NEURAL].mean()
    for b, n in PRIMARY:
        between[f"{b} vs {n}"] = {"spearman": spear(B[b], Nall[n]),
                                  "partial_lab": partial_spear(B[b], Nall[n], lab)}
    R["primary_between_mice_all_units"] = between
    R["top_between_mice_cosmos"] = T[T.level == "cosmos"].sort_values("p").head(10)[
        ["region", "behav", "neural", "n", "rho", "p", "q"]].to_dict(orient="records")

    # ---------------------------------------------------------------- 3) within session
    S = Ms[Ms.level == "all"].copy()
    S["log_alpha_a_session"] = np.log10(S.alpha_a_session)
    within = {"w_a_session vs z_prior_res": spear(S.w_a_session, S.z_prior_res),
              "log_alpha_a_session vs early_frac": spear(S.log_alpha_a_session, S.early_frac),
              "w_a_session vs z_prior_res | lab": partial_spear(S.w_a_session, S.z_prior_res, S.lab)}
    R["within_session_all_units"] = within

    # ---------------------------------------------------------------- 4) firing rate
    fr = T[(T.level == "cosmos") & (T.neural == "pre_rate_hz") & T.behav.isin(["alpha_a", "w_b"])]
    R["firing_rate_vs_behaviour_cosmos"] = fr.sort_values("p")[["region", "behav", "n", "rho", "p", "q"]] \
        .to_dict(orient="records")

    # ---------------------------------------------------------------- figure
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    c = pd.read_csv(out / "region_prior_encoding_beryl.csv").head(30)
    ax[0].barh(c.region[::-1], -np.log10(c.p[::-1]), color=np.where(c.q[::-1] < 0.05, "C0", "0.7"))
    ax[0].set(xlabel="-log10 p (Fisher over sessions)", title="regions encoding the subjective prior (top 30)")
    for i, (b, n) in enumerate([("w_b", "z_prior_res"), ("alpha_a", "early_frac")]):
        d = pd.concat([B[b], Nall[n]], axis=1).dropna()
        ax[i + 1].scatter(d.iloc[:, 0], d.iloc[:, 1], s=14, alpha=.6)
        r = between.get(f"{b} vs {n}", {}).get("spearman", {})
        ax[i + 1].set(xlabel=f"behaviour: {b}", ylabel=f"neural (all units): {n}",
                      title=f"mice: rho={r.get('rho')} p={r.get('p')} n={r.get('n')}")
    fig.tight_layout()
    fig.savefig(out / "brain_behavior.png", dpi=130)

    (out / "summary_brain_behavior.json").write_text(json.dumps(R, indent=2, default=str))
    txt = "\n".join(f"{k}: {v}" for k, v in R.items())
    (out / "summary_brain_behavior.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()

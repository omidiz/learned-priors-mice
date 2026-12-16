"""Step 13 summary: is the trial-by-trial coupling more than behavioural-model misspecification?
(round-2 review + our own concern: coupling rises monotonically with decoding quality.)

Uses neural_metrics.csv from the step-13 decoding run. Wild type, all-units level unless noted.
  A. coupling vs decoding quality, against the synthetic-decoder null (same correlation with
     the behavioural prior, same residual autocorrelation, alignment with choices destroyed)
  B. saturated behavioural base (true block, Bayes posteriors, stimulus/choice traces)
  C. cross-validated session selection (decodable in the 1st half, coupling in the 2nd)
  D. why the two decoding nulls differ (null R^2 mean/sd, autocorrelation, low-frequency power)
  E. strictest decoding test: session-permutation null after removing movements
  F. within-session reliability of the raw cross-validated R^2
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402


def mtest(g, col, alt="two-sided"):
    mm = g.groupby("subject")[col].mean().dropna()
    if len(mm) < 5:
        return {"mice": len(mm)}
    return {"mice": len(mm), "mean": round(float(mm.mean()), 3),
            "p": float("%.2g" % stats.ttest_1samp(mm, 0, alternative=alt).pvalue)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neural-metrics", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(args.meta).set_index("subject")
    M = pd.read_csv(args.neural_metrics)
    M = M[M.subject.isin(meta[meta.group == "wt"].index)]
    A = M[M.level == "all"].copy()
    dec = A.p_prior < 0.05
    R = {"n_sessions": int(len(A)), "n_mice": int(A.subject.nunique())}

    # A. synthetic-decoder null
    A["excess"] = A.wald_all - A.wald_all_synnull_mean
    q = pd.qcut(A.z_prior, 5, labels=False)
    tab = A.groupby(q).agg(z_prior=("z_prior", "mean"), wald=("wald_all", "mean"),
                           synthetic=("wald_all_synnull_mean", "mean"), excess=("excess", "mean"),
                           rho=("rho_decoder_prior", "mean"))
    tab.round(3).to_csv(out / "coupling_by_decoding_quintile.csv")
    R["A_by_decoding_quintile"] = tab.round(3).to_dict(orient="index")
    R["A_excess_over_synthetic_null"] = {
        "all_sessions": {"wald": mtest(A, "wald_all"), "z_vs_synthetic": mtest(A, "z_vs_synnull")},
        "prior_decodable": {"wald": mtest(A[dec], "wald_all"), "z_vs_synthetic": mtest(A[dec], "z_vs_synnull")}}
    # B. saturated base
    R["B_saturated_base"] = {
        "all_sessions": {"wald": mtest(A, "wald_all_sat"), "z_vs_synthetic": mtest(A, "z_sat_vs_synnull"),
                         "zero_contrast": mtest(A, "wald_zero_sat")},
        "prior_decodable": {"wald": mtest(A[dec], "wald_all_sat"), "z_vs_synthetic": mtest(A[dec], "z_sat_vs_synnull"),
                            "zero_contrast": mtest(A[dec], "wald_zero_sat")}}
    # C. cross-validated selection
    sel = A.z_prior_h1 > 1.645
    R["C_cv_selection"] = {"n_sessions_selected": int(sel.sum()),
                           "selected_wald_2nd_half": mtest(A[sel], "wald_all_h2"),
                           "selected_wald_sat_2nd_half": mtest(A[sel], "wald_all_sat_h2"),
                           "not_selected_wald_2nd_half": mtest(A[~sel], "wald_all_h2")}
    # D. null diagnostics
    D = {}
    for k in ("r2_pseudo_mean", "r2_perm_mean", "r2_pseudo_sd", "r2_perm_sd", "ac10_true", "ac10_pseudo",
              "ac10_perm", "ac50_true", "ac50_pseudo", "ac50_perm", "lf_true", "lf_pseudo", "lf_perm"):
        if k in A:
            D[k] = round(float(A[k].median()), 4)
    for a, b in (("r2_pseudo_mean", "r2_perm_mean"), ("r2_pseudo_sd", "r2_perm_sd"), ("lf_pseudo", "lf_perm"),
                 ("lf_true", "lf_pseudo"), ("lf_true", "lf_perm"), ("ac50_true", "ac50_pseudo")):
        if a in A and b in A:
            d = (A[a] - A[b]).dropna()
            D[f"{a}_minus_{b}_wilcoxon_p"] = float("%.2g" % stats.wilcoxon(d).pvalue) if len(d) > 10 else None
    R["D_null_diagnostics_medians"] = D
    # E. strictest decoding test
    R["E_decoding_perm_null_after_movement_removal"] = {
        "all_units": mtest(A, "z_prior_perm_moveres"),
        "cosmos": {r: mtest(g, "z_prior_perm_moveres") for r, g in M[M.level == "cosmos"].groupby("region")}}
    # F. raw R^2 reliability within session
    d = A[["r2_prior_h1", "r2_prior_h2", "n_units"]].dropna()
    X = np.column_stack([np.ones(len(d)), np.log(d.n_units)])
    res = {h: d[h] - X @ np.linalg.lstsq(X, d[h], rcond=None)[0] for h in ("r2_prior_h1", "r2_prior_h2")}
    r = stats.spearmanr(res["r2_prior_h1"], res["r2_prior_h2"])[0]
    R["F_within_session_raw_r2"] = {"n": len(d), "r": round(float(r), 3), "spearman_brown": round(float(2 * r / (1 + r)), 3)}
    # G. Cosmos coupling (decodable sessions) vs synthetic null
    C = M[M.level == "cosmos"]
    decs = set(A[dec].eid)
    R["G_cosmos_decodable_z_vs_synthetic"] = {r: mtest(g[g.eid.isin(decs)], "z_vs_synnull")
                                              for r, g in C.groupby("region")}

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].plot(tab.z_prior, tab.wald, "o-", label="neural decoder")
    ax[0].plot(tab.z_prior, tab.synthetic, "s--", label="synthetic decoder (misspecification only)")
    ax[0].axhline(0, color="k", lw=.6)
    ax[0].set(xlabel="prior decoding z (quintile mean)", ylabel="coupling Wald z", title="Coupling vs decoding quality")
    ax[0].legend(fontsize=7)
    labs = ["base", "base − synthetic", "saturated", "saturated − synthetic", "CV-selected, 2nd half"]
    cols = ["wald_all", "z_vs_synnull", "wald_all_sat", "z_sat_vs_synnull", None]
    for i, (lab, c) in enumerate(zip(labs, cols)):
        g = A[dec] if c else A[sel]
        mm = g.groupby("subject")[c or "wald_all_h2"].mean().dropna()
        ax[1].errorbar(i, mm.mean(), yerr=1.96 * mm.std() / np.sqrt(len(mm)), fmt="o", capsize=3)
    ax[1].axhline(0, color="k", lw=.6)
    ax[1].set_xticks(range(5), labs, rotation=25, ha="right", fontsize=7)
    ax[1].set(ylabel="per-mouse mean (±95% CI)", title="Prior-decodable / CV-selected sessions")
    keys = ["lf_true", "lf_pseudo", "lf_perm"]
    ax[2].bar(range(3), [A[k].median() for k in keys])
    ax[2].set_xticks(range(3), ["true prior", "model-simulated", "other sessions"])
    ax[2].set(ylabel="low-frequency power fraction (median)", title="Why the two nulls differ")
    fig.tight_layout()
    fig.savefig(out / "misspecification.png", dpi=130)
    (out / "summary_misspec.json").write_text(json.dumps(R, indent=2, default=str))
    txt = "\n".join(f"{k}: {v}" for k, v in R.items())
    (out / "summary_misspec.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()

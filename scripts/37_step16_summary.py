"""Step 16 summary: null calibration, matched-donor null and independent selection
(reads the output of 36_null_calibration.py and the step-15 cross-fitted coupling).
Wild-type mice; tests are one-sample t-tests on per-mouse means, as in step 15.

A. Calibration: empirical false-positive rates of each null for targets that are known
   to be unrelated to the neurons; how well the matched donors match the target.
B. Selection: fraction of sessions in which the prior is decodable under each null
   (whole session and first half), and the overlap between nulls.
C. Coupling (whole session, step 15 values) in sessions selected by each null.
D. Independent selection: decodable in the first half (z > 1.645) under each null,
   coupling on the second half with the synthetic-decoder null.
E. All sessions, second half and whole session (no selection).

Outputs (--out): summary_step16.{json,txt}
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

Z1 = 1.645


def mtest(g, col):
    if col not in g:
        return {"mice": 0}
    mm = g.groupby("subject")[col].mean().dropna()
    if len(mm) < 5:
        return {"mice": len(mm)}
    return {"mice": len(mm), "sessions": int(g[col].notna().sum()), "mean": round(float(mm.mean()), 3),
            "p": float("%.2g" % stats.ttest_1samp(mm, 0).pvalue)}


def desc(x):
    x = pd.Series(x).dropna()
    return {"n": len(x), "mean": round(float(x.mean()), 3), "median": round(float(x.median()), 3),
            "q25": round(float(x.quantile(0.25)), 3), "q75": round(float(x.quantile(0.75)), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nulls", required=True, help="null_calibration.csv (36_null_calibration.py)")
    ap.add_argument("--coupling", default="results/step15/coupling_crossfit/coupling_metrics.csv")
    ap.add_argument("--step13", default="results/step13/neural_metrics.csv")
    ap.add_argument("--meta", default="results/step03/mouse_meta.csv")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(args.meta).set_index("subject")
    wt = set(meta[meta.group == "wt"].index)
    N = pd.read_csv(args.nulls)
    N = N[N.subject.isin(wt)].copy()
    K = pd.read_csv(args.coupling)
    K = K[K.level == "all"].set_index("eid")
    kc = [c for c in K.columns if c.startswith(("wald_", "z_", "dP_")) and not c.startswith("wald_f")]
    N = N.join(K[kc].add_prefix("s15_"), on="eid")
    s13 = pd.read_csv(args.step13)
    s13 = s13[s13.level == "all"].set_index("eid")[["p_prior", "p_prior_perm"]].add_prefix("s13_")
    N = N.join(s13, on="eid")
    R = {"n_sessions": int(len(N)), "n_mice": int(N.subject.nunique()),
         "n_sessions_with_video": int(N.has_video.sum()), "median_donor_pool": float(N.n_donor_pool.median())}

    # A. calibration
    A = {}
    for tag in ("", "_h1"):
        lab = "whole_session" if tag == "" else "first_half"
        A[lab] = {k: {"session_mean": round(float(N[k + tag].mean()), 3),
                      "mouse_mean": round(float(N.groupby("subject")[k + tag].mean().mean()), 3),
                      "frac_sessions_above_0.10": round(float((N[k + tag].dropna() > 0.10).mean()), 3),
                      "n_sessions_valid": int(N[k + tag].notna().sum()),
                      "n_mice_valid": int(N.loc[N[k + tag].notna(), "subject"].nunique())}
                  for k in ("fpr_pseudo_on_donor", "fpr_perm_on_pseudo", "fpr_matched_on_donor")}
    A["fpr_pseudo_on_donor_vs_lf_true"] = dict(zip(("rho", "p"), map(lambda v: float("%.3g" % v),
                                                                       stats.spearmanr(N.lf_true, N.fpr_pseudo_on_donor,
                                                                                       nan_policy="omit"))))
    A["low_frequency_power"] = {"target": desc(N.lf_true), "pseudo": desc(N.lf_pseudo),
                                "random_donors": desc(N.lf_random), "matched_donors": desc(N.lf_matched)}
    A["matching_abs_error"] = {k: {"random": desc((N[f"{k}_random"] - N[f"{k}_true"]).abs())["median"],
                                   "matched": desc((N[f"{k}_matched"] - N[f"{k}_true"]).abs())["median"]}
                               for k in ("lf", "ac10", "ac50")}
    R["A_calibration"] = A

    # B. selection
    B = {}
    for tag in ("", "_h1"):
        lab = "whole_session" if tag == "" else "first_half"
        sel = {k: N[f"p_{k}{tag}"] <= 0.05 for k in ("pseudo", "perm", "matched")}
        # fractions over the sessions where every null could be tested (enough donor sessions);
        # sessions without donors have no permutation or matched-donor p value
        ok = N[[f"p_{k}{tag}" for k in ("pseudo", "perm", "matched")]].notna().all(axis=1)
        B[lab] = {f"frac_{k}": round(float(v[ok].mean()), 3) for k, v in sel.items()}
        B[lab]["n_sessions_valid"] = int(ok.sum())
        B[lab]["frac_pseudo_all_sessions"] = round(float(sel["pseudo"].mean()), 3)
        B[lab]["frac_pseudo_and_perm"] = round(float((sel["pseudo"] & sel["perm"])[ok].mean()), 3)
        B[lab]["frac_pseudo_and_matched"] = round(float((sel["pseudo"] & sel["matched"])[ok].mean()), 3)
        B[lab]["frac_all_three"] = round(float((sel["pseudo"] & sel["perm"] & sel["matched"])[ok].mean()), 3)
        B[lab]["mice_any_session_pseudo"] = int(N[sel["pseudo"]].subject.nunique())
        B[lab]["mice_any_session_matched"] = int(N[sel["matched"]].subject.nunique())
    B["agreement_with_step13"] = {
        "pseudo": round(float(((N.p_pseudo <= 0.05) == (N.s13_p_prior < 0.05)).mean()), 3),
        "perm": round(float(((N.p_perm <= 0.05) == (N.s13_p_prior_perm < 0.05)).mean()), 3)}
    R["B_selection"] = B

    # C. whole-session coupling (step 15 values) in sessions selected by each null
    vid = N.has_video
    cols = ["s15_z_base_vs_syn", "s15_z_sat_vs_syn", "s15_z_sat_vs_syn_moveres", "s15_wald_zero_sat_moveres",
            "s15_dP_sat"]
    C = {}
    for name, s in (("pseudo", N.p_pseudo <= 0.05), ("perm", N.p_perm <= 0.05), ("matched", N.p_matched <= 0.05),
                    ("pseudo_and_matched", (N.p_pseudo <= 0.05) & (N.p_matched <= 0.05))):
        C[name] = {"n_sessions": int((s & vid).sum()), **{c.replace("s15_", ""): mtest(N[s & vid], c) for c in cols}}
    R["C_coupling_by_selection_null"] = C

    # D. independent selection (first half) -> coupling on the second half
    D = {}
    h2 = ["wald_sat_h2", "z_sat_vs_syn_h2", "wald_sat_h2_moveres", "z_sat_vs_syn_h2_moveres",
          "z_base_vs_syn_h2", "z_base_vs_syn_h2_moveres", "dP_sat_h2", "dP_sat_h2_moveres"]
    for name, s in (("pseudo", N.z_pseudo_h1 > Z1), ("perm", N.z_perm_h1 > Z1), ("matched", N.z_matched_h1 > Z1),
                    ("pseudo_and_perm", (N.z_pseudo_h1 > Z1) & (N.z_perm_h1 > Z1))):
        D[name] = {"n_sessions": int((s & vid).sum()), **{c: mtest(N[s & vid], c) for c in h2}}
    R["D_first_half_selection_second_half_coupling"] = D

    # E. no selection
    R["E_all_sessions"] = {c: mtest(N[vid], c) for c in h2 + ["z_sat_vs_syn_full", "z_sat_vs_syn_full_moveres",
                                                               "s15_z_base_vs_syn", "s15_wald_base"]}

    (out / "summary_step16.json").write_text(json.dumps(R, indent=2, default=str))
    txt = "\n".join(f"{k}: {json.dumps(v, default=str)}" for k, v in R.items())
    (out / "summary_step16.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()

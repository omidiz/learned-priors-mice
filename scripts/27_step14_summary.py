"""Step 14 summary (review round 3, points 2 and 3). Wild type.

  A. coupling with the saturated base after regressing movements out of the neural activity,
     with the synthetic-decoder null: all units, prior-decodable and CV-selected sessions
     (decodability and selection taken from step 13)
  B. the same per Cosmos division (prior-decodable sessions), BH-FDR across divisions
  C. negative coupling in poorly decoded sessions: decoder-target correlation split into
     within-fold and between-fold parts; fold-level coupling vs fold-level decoder sign
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

FOLDS = range(5)


def mtest(g, col):
    mm = g.groupby("subject")[col].mean().dropna()
    if len(mm) < 5:
        return {"mice": len(mm)}
    return {"mice": len(mm), "mean": round(float(mm.mean()), 3),
            "p": float("%.2g" % stats.ttest_1samp(mm, 0).pvalue)}


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coupling", nargs="+", required=True)
    ap.add_argument("--step13", required=True, help="step-13 neural_metrics.csv")
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(args.meta).set_index("subject")
    wt = set(meta[meta.group == "wt"].index)
    K = pd.concat([pd.read_csv(f) for p in args.coupling for f in glob.glob(p)])
    K = K[K.subject.isin(wt)]
    S13 = pd.read_csv(args.step13)
    s13 = S13[S13.level == "all"].set_index("eid")[["p_prior", "z_prior", "z_prior_h1"]]
    K = K.join(s13, on="eid")
    A = K[K.level == "all"].copy()
    dec = A.p_prior < 0.05
    sel = A.z_prior_h1 > 1.645  # one-sided selection on the first half
    R = {"n_sessions": int(len(A)), "n_mice": int(A.subject.nunique()),
         "n_sessions_with_video": int(A.has_video.sum())}

    # A. all units
    cols = ["wald_base", "z_base_vs_syn", "wald_sat", "z_sat_vs_syn", "wald_zero_sat", "dP_sat"]
    vid = A.has_video
    R["A_all_units"] = {}
    for name, g in (("all_sessions", A[vid]), ("prior_decodable", A[dec & vid])):
        R["A_all_units"][name] = {c + s: mtest(g, c + s) for c in cols for s in ("", "_moveres")}
    R["A_all_units"]["cv_selected_2nd_half"] = {c: mtest(A[sel & vid], c) for c in ("wald_sat_h2", "wald_sat_h2_moveres")}
    R["A_all_units"]["cv_selected_2nd_half"]["n_sessions"] = int((sel & vid).sum())

    # B. Cosmos divisions, prior-decodable sessions
    C = K[(K.level == "cosmos") & K.eid.isin(set(A[dec].eid)) & K.has_video]
    B = {}
    for c in ("z_sat_vs_syn", "z_sat_vs_syn_moveres", "wald_zero_sat_moveres"):
        res = {r: mtest(g, c) for r, g in C.groupby("region")}
        res = {r: v for r, v in res.items() if v["mice"] >= 10}
        q = bh([v["p"] for v in res.values()])
        for (r, v), qq in zip(res.items(), q, strict=True):
            v["q_fdr"] = float("%.2g" % qq)
        B[c] = res
    R["B_cosmos_decodable"] = B

    # C. negative coupling: within- vs between-fold structure of the decoder
    A["quintile"] = pd.qcut(A.z_prior, 5, labels=False)
    Cq = A.groupby("quintile").agg(z_prior=("z_prior", "mean"), wald_base=("wald_base", "mean"),
                                   rho_overall=("rho_decoder_prior", "mean"), rho_within=("rho_within", "mean"),
                                   rho_between=("rho_between", "mean"),
                                   frac_rho_within_neg=("rho_within", lambda x: float((x < 0).mean())))
    Cq.round(3).to_csv(out / "negative_coupling_by_quintile.csv")
    R["C_by_decoding_quintile"] = Cq.round(3).to_dict(orient="index")
    d = A[["wald_base", "rho_within", "rho_between"]].dropna()
    X = np.column_stack([np.ones(len(d)), d.rho_within, d.rho_between])
    beta, *_ = np.linalg.lstsq(X, d.wald_base, rcond=None)
    res = d.wald_base - X @ beta
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * res.var(ddof=3))
    R["C_session_regression_wald_on_rho"] = {
        "n": len(d), "b_within": round(float(beta[1]), 3), "z_within": round(float(beta[1] / se[1]), 2),
        "b_between": round(float(beta[2]), 3), "z_between": round(float(beta[2] / se[2]), 2),
        "spearman_wald_rho_within": round(float(stats.spearmanr(d.wald_base, d.rho_within)[0]), 3),
        "spearman_wald_rho_between": round(float(stats.spearmanr(d.wald_base, d.rho_between)[0]), 3)}
    # fold level (all sessions, and the worst-decoded quintile)
    F = pd.concat([A[["eid", "subject", "quintile"]].assign(
        fold=k, r_test=A[f"r_test_f{k}"], r_train=A[f"r_train_f{k}"], cos_w=A[f"cos_w_f{k}"],
        wald=A[f"wald_f{k}"]) for k in FOLDS]).dropna(subset=["r_test", "wald"])
    F.to_csv(out / "fold_level.csv", index=False)
    fl = {}
    for name, g in (("all", F), ("worst_quintile", F[F.quintile == 0]), ("best_quintile", F[F.quintile == 4])):
        r, p = stats.spearmanr(g.r_test, g.wald)
        fl[name] = {"n_folds": len(g), "frac_r_test_neg": round(float((g.r_test < 0).mean()), 3),
                    "mean_r_train": round(float(g.r_train.mean()), 3), "mean_cos_w": round(float(g.cos_w.mean()), 3),
                    "spearman_r_test_vs_fold_wald": round(float(r), 3), "p": float("%.2g" % p),
                    "fold_wald_mean_r_test_neg": round(float(g.wald[g.r_test < 0].mean()), 3),
                    "fold_wald_mean_r_test_pos": round(float(g.wald[g.r_test >= 0].mean()), 3)}
    R["C_fold_level"] = fl
    (out / "summary_step14.json").write_text(json.dumps(R, indent=2, default=str))
    txt = "\n".join(f"{k}: {v}" for k, v in R.items())
    (out / "summary_step14.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()

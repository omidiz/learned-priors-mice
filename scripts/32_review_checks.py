"""Review checks (round 5): numbers requested by reviewers, from committed results only.

  A. prior users: cross-validated (best prior model beats the psychometric-only model on held-out
     sessions) and in-sample likelihood-ratio test (min over prior models, p < 0.001)
  B. win+lose loss-trace parameters (w_e, alpha_e): split-half reliability and recovery
  C. sensory sensitivity vs the prior weights of the other models (raw, partial, cross-split)
  D. coupling in sessions selected as prior-decodable under the permutation null (and under both)
  E. strictest decoding test (permutation null, movements removed) per Cosmos division with FDR q
  F. midbrain coupling under cross-validated session selection (second half)
  G. sample-flow counts from the download log; number of regions tested
  H. genotype classifier permutation p-values for every window

Also writes the LaTeX bodies of Supplementary Tables S2 (all 128 genotype tests) and S3
(sensitivity vs the prior weights of every model) into paper/tables/.

    python scripts/32_review_checks.py --out results/review
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("s26", ROOT / "scripts/26_sensitivity_logit.py")
s26 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s26)
spear, partial = s26.spear, s26.partial
sys.path.insert(0, str(ROOT / "src"))
from priorspeed.stats import split_half  # noqa: E402

LOG = ("alpha_s", "alpha_a", "alpha_r", "alpha_e", "h")


def mtest(g, col):
    mm = g.groupby("subject")[col].mean().dropna()
    if len(mm) < 3:
        return {"mice": int(len(mm))}
    return {"mice": int(len(mm)), "sessions": int(g[col].notna().sum()), "mean": round(float(mm.mean()), 3),
            "p": float("%.2g" % stats.ttest_1samp(mm, 0).pvalue)}


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


FEAT = {"action:w_a": "choice weight $w_a$", "action:alpha_a": r"choice rate $\alpha_a$",
        "bayes:w_b": "Bayes weight $w_b$", "bayes:h": "Bayes hazard $h$", "win+lose:w_r": "win weight $w_r$",
        "win+lose:alpha_r": r"win rate $\alpha_r$", "bias_shift_zero": r"bias shift at 0\%",
        "switch_tau": r"switch time constant $\tau$"}
WIN = {"first4": "1--4", "mid4": "5--8", "last4": "last 4", "rand4": "random 4"}
LINE = {"Fmr1": r"\textit{Fmr1}", "Cntnap2": r"\textit{Cntnap2}", "Shank3": r"\textit{Shank3B}",
        "all_mutants": "all mutants"}
MODEL = {"win+lose": r"\emph{win+lose}", "action": r"\emph{choice}", "stim": r"\emph{stim}",
         "bayes": r"\emph{Bayes}", "stim+action": r"\emph{stim+choice}", "bayes+action": r"\emph{Bayes+choice}"}


def _r(v):
    """two decimals, rounding halves away from zero (as in the text: -0.415 -> -0.42)"""
    from decimal import ROUND_HALF_UP, Decimal
    return str(Decimal(str(v)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _p(p):
    return f"{p:.3f}" if p >= 0.001 else "$<0.001$"


def write_tables(R, d):
    d.mkdir(parents=True, exist_ok=True)
    G = pd.read_csv(ROOT / "results/step10/genotype_effects.csv")
    G["w"] = G.window.map(list(WIN).index)
    G["l"] = G.line.map(list(LINE).index)
    G["f"] = G.feature.map(list(FEAT).index)
    rows = []
    for _, r in G.sort_values(["w", "l", "f"]).iterrows():
        n = r.n.strip("[]").replace(", ", "/")
        lo, hi = (float(x) for x in r.ci.strip("[]").split(","))
        rows.append(f"{WIN[r.window]} & {LINE[r.line]} & {FEAT[r.feature]} & {n} & {r.g:.2f} & "
                    f"[{lo:.2f}, {hi:.2f}] & {_p(r.p_perm)} & {r.q_fdr:.2f} \\\\")
    (d / "tableS2_genotype.tex").write_text("\n".join(rows) + "\n")
    rows = []
    for k, v in R["C_sensitivity_vs_other_weights"].items():
        m, w = k.split(":")
        sym = {"w_a": "$w_a$", "w_s": "$w_s$", "w_b": "$w_b$", "w_r": "$w_r$", "w_e": "$w_e$"}[w]
        rows.append(f"{MODEL[m]} & {sym} & {_r(v['raw']['rho'])} & {_p(v['raw']['p'])} & "
                    f"{_r(v['partial']['rho'])} & {_p(v['partial']['p'])} & {_r(v['cross_split_mean'])} \\\\")
    (d / "tableS3_sensitivity_weights.tex").write_text("\n".join(rows) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/review")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(ROOT / "results/step03/mouse_meta.csv").set_index("subject")
    wt = set(meta[meta.group == "wt"].index)
    R = {}

    # A. prior users
    CV = pd.concat([pd.read_csv(ROOT / "results/step02/model_cv.csv"),
                    pd.read_csv(ROOT / "results/step03/winlose/model_cv.csv")])
    CV = CV[CV.subject.isin(wt)]
    cv = CV.pivot_table(index="subject", columns="model", values="cv_nll").dropna()
    prior = cv.drop(columns="none")
    best = prior.min(axis=1)
    gain = (cv["none"] - best) / CV.groupby("subject").n_test.first().reindex(cv.index) * 1000
    lrt = json.load(open(ROOT / "results/step03/summary/summary_models_wt.json"))["prior_users"]
    R["A_prior_users"] = {
        "cv_n_mice": int(len(cv)), "cv_best_prior_beats_none": int((best < cv["none"]).sum()),
        "cv_gain_mnats_per_trial_median_min": [round(float(gain.median()), 1), round(float(gain.min()), 1)],
        "cv_winner_frac": cv.idxmin(axis=1).value_counts(normalize=True).round(3).to_dict(),
        "lrt_in_sample_p_lt_0.001": lrt}

    # B. win+lose loss trace
    F = pd.read_csv(ROOT / "results/step03/winlose/model_fits.csv")
    F = F[F.subject.isin(wt) & (F.model == "win+lose")]
    B = {}
    for c in ("w_r", "alpha_r", "w_e", "alpha_e"):
        h = F.pivot_table(index="subject", columns="subset", values=c)[["h1", "h2"]].dropna()
        if c in LOG:
            h = np.log10(h)
        B[f"reliability_{c}"] = split_half(h, "h1", "h2")
    # recovery from the corrected win+lose simulation (step 13; all fitted mice, as in Fig. 1D)
    REC = pd.read_csv(ROOT / "results/step13/winlose_recovery/recovery.csv")
    for sub in ("all", "first4"):
        g = REC[REC.subset == sub]
        B[f"recovery_{sub}"] = {"n": int(len(g)), **{c: round(float(stats.spearmanr(g[f"true_{c}"], g[c])[0]), 3)
                                                     for c in ("w_r", "alpha_r", "w_e", "alpha_e")}}
    R["B_winlose_loss_trace"] = B

    # C. sensitivity vs other prior weights
    L = pd.read_csv(ROOT / "results/step14/sensitivity_logit/sensitivity_logit_measures.csv")
    L = L[L.subject.isin(wt)]
    S = L.set_index(["subject", "subset"]).s_logit.unstack("subset")
    rev = pd.read_csv(ROOT / "results/step09/all/revision_fits.csv")
    pers = rev[(rev.kind == "unbiased") & (rev.subset == "all")].set_index("subject").w_a.rename("pers")
    lapse = L[L.subset == "all"].set_index("subject").lapse
    FA = pd.concat([pd.read_csv(ROOT / "results/step02/model_fits.csv"), F])
    FA = FA[FA.subject.isin(wt)]
    C = {}
    for model, w in (("win+lose", "w_r"), ("win+lose", "w_e"), ("action", "w_a"), ("stim", "w_s"),
                     ("bayes", "w_b"), ("stim+action", "w_s"), ("stim+action", "w_a"), ("bayes+action", "w_a"), ("bayes+action", "w_b")):
        W = FA[FA.model == model].pivot_table(index="subject", columns="subset", values=w)
        A = pd.concat([W["all"].rename("w"), S["all"].rename("s"), lapse, pers], axis=1).dropna(subset=["w", "s"])
        c1, c2 = spear(S["h1"], W["h2"]), spear(S["h2"], W["h1"])
        C[f"{model}:{w}"] = {"raw": spear(A.w, A.s), "partial": partial(A.w, A.s, [A.lapse, A.pers]),
                             "cross_split_mean": round((c1["rho"] + c2["rho"]) / 2, 3)}
    R["C_sensitivity_vs_other_weights"] = C

    # D-F. neural
    S13 = pd.read_csv(ROOT / "results/step13/neural_metrics.csv")
    S13 = S13[S13.subject.isin(wt)]
    a13 = S13[S13.level == "all"].set_index("eid")[["p_prior", "p_prior_perm", "z_prior_h1"]]
    # primary: fully cross-fitted decoder (step 15); previous decoder (step 14) kept for comparison
    COUP = {"": ROOT / "results/step15/coupling_crossfit/coupling_metrics.csv",
            "_previous_decoder": ROOT / "results/step14/coupling_metrics.csv"}
    KK = {}
    for tag, path in COUP.items():
        K = pd.read_csv(path)
        K = K[K.subject.isin(wt)].join(a13, on="eid")
        KK[tag] = K
        A = K[(K.level == "all") & K.has_video]
        sels = {"model_null": A.p_prior < 0.05, "permutation_null": A.p_prior_perm < 0.05,
                "both_nulls": (A.p_prior < 0.05) & (A.p_prior_perm < 0.05)}
        R["D_coupling_by_selection" + tag] = {
            k: {"sessions": int(s.sum()), "mice": int(A[s].subject.nunique()),
                **{c: mtest(A[s], c) for c in ("wald_base", "z_base_vs_syn", "z_sat_vs_syn",
                                                "z_sat_vs_syn_moveres", "wald_zero_sat_moveres")}}
            for k, s in sels.items()}

    E = {}
    Cm = S13[S13.level == "cosmos"]
    for col in ("z_prior", "z_prior_perm", "z_prior_moveres", "z_prior_perm_moveres"):
        res = {r: mtest(g, col) for r, g in Cm.groupby("region")}
        res = {r: v for r, v in res.items() if v["mice"] >= 5}
        for (r, v), q in zip(res.items(), bh([v["p"] for v in res.values()]), strict=True):
            v["q_fdr"] = float("%.2g" % q)
        E[col] = {"n_divisions_tested": len(res), "all_units": mtest(S13[S13.level == "all"], col), "divisions": res}
    Bm = S13[S13.level == "beryl"]
    nb = Bm.groupby("region").subject.nunique()
    E["beryl_regions_recorded"] = int(len(nb))
    E["beryl_regions_tested_ge5_mice"] = int((nb >= 5).sum())
    R["E_decoding_cosmos_fdr"] = E

    for tag, K in KK.items():
        A = K[(K.level == "all") & K.has_video]
        sel = set(A[A.z_prior_h1 > 1.645].eid)
        MB = K[(K.level == "cosmos") & (K.region == "MB") & K.eid.isin(sel) & K.has_video]
        R["F_midbrain_cv_selected_2nd_half" + tag] = {c: mtest(MB, c) for c in ("wald_sat_h2", "wald_sat_h2_moveres")}
        MBd = K[(K.level == "cosmos") & (K.region == "MB") & K.eid.isin(set(A[A.p_prior_perm < 0.05].eid))]
        R["F_midbrain_perm_decodable" + tag] = {c: mtest(MBd, c) for c in ("z_sat_vs_syn", "z_sat_vs_syn_moveres")}

    # G. sample flow
    log = pd.read_csv(ROOT / "results/step02/download_log_shard0.csv")
    err = log.error.fillna("")
    R["G_sample_flow"] = {"listed": int(len(log)), "status_counts": log.status.value_counts().to_dict(),
                          "failed_absent_404": int(err.str.contains("404").sum()),
                          "failed_no_trial_data": int(err.str.contains("ALFObjectNotFound").sum())}

    # H. genotype AUC
    g = json.load(open(ROOT / "results/step10/summary_genotype.json"))
    R["H_genotype_auc"] = {k: {"auc": v["auc"], "ci": v["ci"], "p_perm": round(v["p_perm"], 3), "n": v["n"]}
                           for k, v in g.items() if k.startswith("auc_")}

    write_tables(R, ROOT / "paper/tables")
    (out / "summary_review.json").write_text(json.dumps(R, indent=2, default=str))
    print(json.dumps(R, indent=1, default=str))


if __name__ == "__main__":
    main()

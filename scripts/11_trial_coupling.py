"""Step 06: does the brain's prior estimate predict choices beyond the behavioural model?

Reads neural_metrics.csv from 09_neural_prior.py (columns wald_z_low/high: Wald z of
the decoded subjective prior in a choice model that already contains psychometric
biases, the behavioural prior, slow drift, the previous trial's choice and
outcome, and CV-fold offsets; z_couple_*: same coefficient vs pseudo-session
decoders).

Tests:
  * all units, across sessions: mean Wald z > 0? (t-test, Wilcoxon), low vs high contrast
  * the same restricted to sessions where the prior is decodable (p_prior < 0.05)
  * per region (Beryl, Cosmos): Stouffer z over sessions, BH-FDR

Example:
    python scripts/11_trial_coupling.py --neural-metrics results/neural_metrics.csv --out results/step06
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


def bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = np.empty(len(p))
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, 1))):
        prev = min(prev, p[i] * len(p) / rank)
        q[i] = prev
    return q


def one_sample(z):
    z = pd.Series(z).dropna()
    if len(z) < 5:
        return {"n": len(z)}
    return {"n": len(z), "mean_z": round(float(z.mean()), 3),
            "t_p": float("%.2g" % stats.ttest_1samp(z, 0).pvalue),
            "wilcoxon_p": float("%.2g" % stats.wilcoxon(z).pvalue),
            "frac_z_gt_1.96": round(float((z > 1.96).mean()), 3),
            "frac_z_lt_-1.96": round(float((z < -1.96).mean()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neural-metrics", nargs="+", required=True)
    ap.add_argument("--meta", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    M = pd.concat([pd.read_csv(f) for f in args.neural_metrics], ignore_index=True)
    if args.meta:
        meta = pd.read_csv(args.meta).set_index("subject")
        M = M[M.subject.isin(meta[meta.group == "wt"].index)]
    R = {"n_sessions": int(M.eid.nunique()), "n_mice": int(M.subject.nunique())}

    A = M[M.level == "all"]
    R["all_units_low_contrast"] = one_sample(A.wald_z_low)
    R["all_units_high_contrast"] = one_sample(A.wald_z_high)
    d = (A.wald_z_low - A.wald_z_high).dropna()
    R["all_units_low_minus_high_wilcoxon_p"] = float("%.2g" % stats.wilcoxon(d).pvalue) if len(d) > 5 else None
    dec = A[A.p_prior < 0.05]
    R["all_units_prior_decodable_sessions_low"] = one_sample(dec.wald_z_low)
    R["all_units_prior_decodable_sessions_high"] = one_sample(dec.wald_z_high)
    R["all_units_pseudo_null_low"] = one_sample(A.z_couple_low)

    for lv in ("cosmos", "beryl"):
        g = M[M.level == lv]
        T = g.groupby("region").agg(n=("wald_z_low", "count"), mean_z_low=("wald_z_low", "mean"),
                                    stouffer_low=("wald_z_low", lambda z: z.sum() / np.sqrt(z.count())),
                                    stouffer_high=("wald_z_high", lambda z: z.sum() / np.sqrt(z.count())))
        T = T[T.n >= 5]
        T["p_low"] = 2 * stats.norm.sf(np.abs(T.stouffer_low))
        T["q_low"] = bh(T.p_low.to_numpy())
        T.sort_values("p_low").to_csv(out / f"coupling_by_region_{lv}.csv")
        R[f"{lv}_regions_tested"] = len(T)
        R[f"{lv}_regions_q05_positive"] = T[(T.q_low < 0.05) & (T.stouffer_low > 0)].index.tolist()
        R[f"{lv}_regions_q05_negative"] = T[(T.q_low < 0.05) & (T.stouffer_low < 0)].index.tolist()
        R[f"{lv}_top10"] = T.sort_values("p_low").head(10)[["n", "stouffer_low", "p_low", "q_low"]] \
            .round(4).to_dict(orient="index")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].hist([A.wald_z_low.dropna(), A.wald_z_high.dropna()], bins=30, label=["low contrast", "high contrast"])
    ax[0].axvline(0, color="k", lw=.7)
    ax[0].set(xlabel="Wald z of neural prior in choice model (all units)", ylabel="sessions",
              title="trial-by-trial coupling beyond the behavioural model")
    ax[0].legend()
    c = pd.read_csv(out / "coupling_by_region_cosmos.csv")
    ax[1].bar(c.region, c.stouffer_low)
    ax[1].axhline(0, color="k", lw=.7)
    ax[1].set(ylabel="Stouffer z (low contrast)", title="by brain division")
    fig.tight_layout()
    fig.savefig(out / "trial_coupling.png", dpi=130)

    (out / "summary_coupling.json").write_text(json.dumps(R, indent=2, default=str))
    txt = "\n".join(f"{k}: {v}" for k, v in R.items())
    (out / "summary_coupling.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()

"""Step 07 (phase 6): robustness checks.

A. Leave-one-lab-out split-half reliability of the key behavioural parameters (wild type).
B. Continuum vs discrete: dip test and Gaussian-mixture BIC against a parametric
   bootstrap from a unimodal (normal) fit; parameters stuck at grid bounds reported.
C. Power / reliability ceiling for between-mouse brain-behaviour correlations:
   observed rho <= true rho * sqrt(rel_behaviour * rel_neural).
D. Trial-by-trial coupling: 0% / 6.25% / higher contrasts, with and without trials
   with early movements (first movement < 80 ms after stimulus onset).

Example:
    python scripts/12_robustness.py --behavior results/step02 results/step03/winlose \
        --meta results/step03/mouse_meta.csv --neural-metrics results/neural_metrics.csv --out results/step07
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
from priorspeed.hybrid import A_GRID, H_GRID  # noqa: E402
from priorspeed.stats import read_all, split_half  # noqa: E402

PARAMS = {"w_b": ("bayes", "w_b", False), "w_a": ("action", "w_a", False), "w_r": ("win+lose", "w_r", False),
          "w_s": ("stim", "w_s", False), "alpha_a": ("action", "alpha_a", True),
          "alpha_r": ("win+lose", "alpha_r", True), "h": ("bayes", "h", True)}
RNG = np.random.default_rng(0)


def param_table(F, subset):
    out = {}
    for k, (m, c, lg) in PARAMS.items():
        x = F[(F.subset == subset) & (F.model == m)].set_index("subject")[c]
        out[k] = np.log10(x) if lg else x
    return pd.DataFrame(out)


def at_bound(k, v):
    if k == "h":
        return (v <= np.log10(H_GRID[0]) + 1e-6) | (v >= np.log10(H_GRID[-1]) - 1e-6)
    if k.startswith("alpha"):
        return (v <= np.log10(A_GRID[0]) + 0.01) | (v >= np.log10(0.95) - 0.01)
    return pd.Series(False, index=v.index)


def dbic(x):
    from sklearn.mixture import GaussianMixture
    x = np.asarray(x)[:, None]
    b = [GaussianMixture(k, n_init=3, random_state=0).fit(x).bic(x) for k in (1, 2)]
    return b[0] - b[1]  # > 0 favours two components


def fisher_power_rho(n, alpha=0.05, power=0.8):
    return float(np.tanh((stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) / np.sqrt(n - 3)))


def retest(df, col, n_boot=2000):
    d = df.sort_values("date").groupby("subject").head(2)
    d = d.assign(k=d.groupby("subject").cumcount()).pivot(index="subject", columns="k", values=col).dropna()
    if len(d) < 8:
        return {"n": len(d)}
    r = stats.spearmanr(d[0], d[1])[0]
    bs = [stats.spearmanr(*d.iloc[RNG.integers(0, len(d), len(d))].T.to_numpy())[0] for _ in range(n_boot)]
    return {"n": len(d), "r": round(float(r), 3), "ci": [round(float(x), 3) for x in np.nanpercentile(bs, [2.5, 97.5])]}


def one_sample(z):
    z = pd.Series(z).dropna()
    if len(z) < 5:
        return {"n": len(z)}
    return {"n": len(z), "mean_z": round(float(z.mean()), 3), "t_p": float("%.2g" % stats.ttest_1samp(z, 0).pvalue)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--behavior", nargs="+", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--neural-metrics", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(args.meta).set_index("subject")
    wt = set(meta[meta.group == "wt"].index)
    F = read_all(args.behavior, "model_fits").drop_duplicates(["subject", "subset", "model"])
    F = F[F.subject.isin(wt)]
    R = {}

    # ------------------------------------------------------------ A) leave-one-lab-out
    h1, h2 = param_table(F, "h1"), param_table(F, "h2")
    labs = meta.lab.reindex(h1.index)
    rows = []
    for k in PARAMS:
        d = pd.DataFrame({"h1": h1[k], "h2": h2[k], "lab": labs}).dropna()
        full = split_half(d, "h1", "h2")
        lolo = {lab: split_half(d[d.lab != lab], "h1", "h2").get("spearman_brown") for lab in sorted(d.lab.unique())}
        v = [x for x in lolo.values() if x is not None]
        rows.append({"param": k, "n": full.get("n"), "sb_full": full.get("spearman_brown"),
                     "sb_lolo_min": min(v), "sb_lolo_max": max(v),
                     "lab_with_largest_drop": min(lolo, key=lambda x: lolo[x] if lolo[x] is not None else 9)})
    A = pd.DataFrame(rows)
    A.to_csv(out / "reliability_leave_one_lab_out.csv", index=False)
    R["A_leave_one_lab_out"] = A.set_index("param").to_dict(orient="index")

    # ------------------------------------------------------------ B) continuum
    try:
        import diptest
    except ImportError:
        diptest = None
    allp = param_table(F, "all")
    cont, boots = {}, {}
    for k in PARAMS:
        v = allp[k].replace([np.inf, -np.inf], np.nan).dropna()
        b = at_bound(k, v)
        x = v[~b].to_numpy()
        res = {"n": len(v), "frac_at_bound": round(float(b.mean()), 3)}
        mu, sd = x.mean(), x.std()
        obs_dbic = dbic(x)
        null_dbic = np.array([dbic(RNG.normal(mu, sd, len(x))) for _ in range(min(args.n_boot, 300))])
        res["dBIC_1vs2"] = round(float(obs_dbic), 1)
        res["dBIC_boot_p"] = float((np.sum(null_dbic >= obs_dbic) + 1) / (len(null_dbic) + 1))
        if diptest is not None:
            d0 = diptest.dipstat(x)
            null = np.array([diptest.dipstat(RNG.normal(mu, sd, len(x))) for _ in range(args.n_boot)])
            res["dip"] = round(float(d0), 4)
            res["dip_boot_p"] = float((np.sum(null >= d0) + 1) / (args.n_boot + 1))
            boots[k] = (d0, null)
        cont[k] = res
    R["B_continuum_wt_excluding_bounds"] = cont

    # ------------------------------------------------------------ C) power / reliability ceiling
    M = pd.read_csv(args.neural_metrics)
    M = M[M.subject.isin(wt)]
    for lv, g in M.groupby("level"):
        X = np.column_stack([np.ones(len(g)), np.log(g.n_units)])
        ok = np.isfinite(g.z_prior)
        beta = np.linalg.lstsq(X[ok], g.z_prior[ok], rcond=None)[0]
        M.loc[g.index, "z_prior_res"] = g.z_prior - X @ beta
    Aall = M[M.level == "all"]
    rel_n = {c: retest(Aall, c) for c in ("z_prior_res", "pre_rate_hz", "switch_amp", "w_a_session")}
    bwm = set(Aall.subject)
    rel_b = {k: split_half(pd.DataFrame({"h1": h1[k], "h2": h2[k]}).loc[lambda d: d.index.isin(bwm)], "h1", "h2")
             for k in ("w_b", "w_a", "alpha_a")}
    n_mice = int(Aall.subject.nunique())
    rho_det = fisher_power_rho(n_mice)
    rn_hi = max(rel_n["z_prior_res"].get("ci", [0, 0])[1], 1e-6)
    ceil = {}
    for k, rb in rel_b.items():
        sb = rb.get("spearman_brown", np.nan)
        ceil[k] = {"rel_behaviour": sb,
                   "max_observable_rho_if_true_rho_1": round(float(np.sqrt(max(sb, 0) * rn_hi)), 3),
                   "true_rho_needed_for_80pct_power": round(float(rho_det / np.sqrt(max(sb, 1e-6) * rn_hi)), 2)}
    r1 = max(rel_n["z_prior_res"].get("r", 0), 1e-3)
    R["C_power"] = {"n_mice": n_mice, "detectable_observed_rho_80pct": round(rho_det, 3),
                    "neural_test_retest": rel_n, "behaviour_split_half_bwm": rel_b,
                    "ceiling_using_upper_CI_of_neural_retest": ceil,
                    "sessions_per_mouse_for_neural_rel_0.5_given_upper_CI":
                        round(float(0.5 * (1 - rn_hi) / (rn_hi * 0.5)), 1),
                    "sessions_per_mouse_for_neural_rel_0.5_given_point_estimate":
                        round(float(0.5 * (1 - r1) / (r1 * 0.5)), 1) if r1 > 0.001 else "infinite"}

    # ------------------------------------------------------------ D) coupling robustness
    D = {}
    for name, g in [("all_sessions", Aall), ("prior_decodable", Aall[Aall.p_prior < 0.05])]:
        sub = {}
        for c in ("wz_zero", "wz_low6", "wz_high", "wz_zero_noearly", "wz_low6_noearly", "wz_high_noearly"):
            if c in g:
                sub[c] = {"sessions": one_sample(g[c]), "mice": one_sample(g.groupby("subject")[c].mean())}
        if "wz_zero" in g:
            d = (g.wz_zero - g.wz_high).dropna()
            sub["zero_minus_high_wilcoxon_p"] = float("%.2g" % stats.wilcoxon(d).pvalue) if len(d) > 5 else None
            d = (g.wz_zero_noearly - g.wz_high_noearly).dropna()
            sub["zero_minus_high_noearly_wilcoxon_p"] = float("%.2g" % stats.wilcoxon(d).pvalue) if len(d) > 5 else None
        D[name] = sub
    D["median_frac_early_trials"] = round(float(Aall.frac_early.median()), 3) if "frac_early" in Aall else None
    R["D_coupling"] = D

    # ------------------------------------------------------------ figure
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    ax[0].errorbar(A.param, A.sb_full, yerr=[A.sb_full - A.sb_lolo_min, A.sb_lolo_max - A.sb_full], fmt="o", capsize=4)
    ax[0].set(ylabel="split-half reliability (Spearman-Brown)", title="leave-one-lab-out range", ylim=(0, 1))
    for k, (d0, null) in list(boots.items())[:4]:
        ax[1].hist(null, bins=40, histtype="step", density=True, label=f"{k} (obs {d0:.3f})")
        ax[1].axvline(d0, ls="--", lw=.8)
    ax[1].set(xlabel="dip statistic", title="observed dip vs unimodal bootstrap")
    ax[1].legend(fontsize=7)
    keys = ["wz_zero", "wz_low6", "wz_high"]
    g = Aall[Aall.p_prior < 0.05]
    for i, suf in enumerate(("", "_noearly")):
        m = [g[k + suf].mean() for k in keys if k + suf in g]
        se = [g[k + suf].std() / np.sqrt(g[k + suf].count()) for k in keys if k + suf in g]
        ax[2].errorbar(np.arange(len(m)) + i * .15, m, yerr=se, fmt="o", capsize=3,
                       label="all trials" if not suf else "no early movements")
    ax[2].set_xticks(range(3), ["0%", "6.25%", ">6.25%"])
    ax[2].axhline(0, color="k", lw=.6)
    ax[2].set(ylabel="mean Wald z (prior-decodable sessions)", title="coupling by contrast")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(out / "robustness.png", dpi=130)

    (out / "summary_robustness.json").write_text(json.dumps(R, indent=2, default=str))
    txt = "\n".join(f"{k}: {v}" for k, v in R.items())
    (out / "summary_robustness.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()

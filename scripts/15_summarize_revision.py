"""Step 09 summary (reviewer points 1, 3, 7, 8). Wild-type mice.

A. Noise ceiling: observed split-half reliability vs the ceiling expected if each
   parameter were perfectly stable (simulation); ratio = disattenuated reliability.
B. Unbiased trials: is block-prior weight a trait beyond plain choice perseveration?
C. Covariates: are prior weights explained by sensitivity, lapse, RT, disengagement,
   sex, age, amount of data?
D. Temporal stability: early vs late sessions, compared with odd vs even.
E. Continuous hazard rate h: distribution (dip test) and reliability.
F. Reliability of the identity of the best model (BIC per half).
G. Multivariate clustering vs a unimodal null with the same marginals and correlations (Gaussian copula).

    python scripts/15_summarize_revision.py --rev results/step09/all --rev-last4 results/step09/last4 \
        --fits results/step02 results/step03/winlose --fits-last4 results/step03/last4 \
        --meta results/step03/mouse_meta.csv --out results/step09/summary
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
from priorspeed.hybrid import N_EXTRA  # noqa: E402
from priorspeed.stats import read_all, residualize, split_half  # noqa: E402

PARAMS = {"action": ["alpha_a", "w_a"], "bayes": ["h", "w_b"], "win+lose": ["alpha_r", "w_r", "alpha_e", "w_e"],
          "bayes+action": ["h", "w_b", "alpha_a", "w_a"]}
LOG = {"alpha_a", "alpha_r", "alpha_e", "alpha_s", "h"}
RNG = np.random.default_rng(0)


def tr(c, v):
    return np.log10(v) if c in LOG else v


def halves(F, model, col, a="h1", b="h2"):
    p = F[F.model == model].pivot_table(index="subject", columns="subset", values=col)
    if a not in p or b not in p:
        return pd.DataFrame(columns=["h1", "h2"])
    return pd.DataFrame({"h1": tr(col, p[a]), "h2": tr(col, p[b])}).dropna()


def ceiling_table(rev, obs, keep):
    rev = rev[rev.subject.isin(keep)]
    rows = []
    for model, cols in PARAMS.items():
        for c in cols:
            o = halves(obs[obs.subject.isin(set(rev.subject))], model, c)
            ob = split_half(o, "h1", "h2")
            cs = []
            for rep, g in rev[(rev.kind == "ceiling")].groupby("rep"):
                cs.append(split_half(halves(g, model, c), "h1", "h2").get("spearman_brown", np.nan))
            ce = float(np.nanmean(cs))
            sb = ob.get("spearman_brown", np.nan)
            rows.append({"model": model, "param": c, "n": ob.get("n"), "observed_sb": sb,
                         "observed_ci": ob.get("ci"), "ceiling_sb": round(ce, 3),
                         "ratio_obs_over_ceiling": round(sb / ce, 3) if ce > 0 else np.nan})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev", required=True)
    ap.add_argument("--rev-last4", default=None)
    ap.add_argument("--fits", nargs="+", required=True)
    ap.add_argument("--fits-last4", default=None)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=200)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(args.meta).set_index("subject")
    wt = set(meta[meta.group == "wt"].index)
    REV = read_all([args.rev], "revision_fits")
    COV = read_all([args.rev], "revision_cov")
    F = read_all(args.fits, "model_fits").drop_duplicates(["subject", "subset", "model"])
    R = {}

    # ---------------------------------------------------------------- A. noise ceiling
    A = ceiling_table(REV, F, wt)
    A.to_csv(out / "noise_ceiling_all_sessions.csv", index=False)
    R["A_noise_ceiling_all_sessions"] = A.to_dict(orient="records")
    if args.rev_last4 and args.fits_last4:
        A4 = ceiling_table(read_all([args.rev_last4], "revision_fits"), read_all([args.fits_last4], "model_fits"), wt)
        A4.to_csv(out / "noise_ceiling_last4.csv", index=False)
        R["A_noise_ceiling_last4"] = A4.to_dict(orient="records")

    # ---------------------------------------------------------------- B. unbiased trials
    W = REV[REV.subject.isin(wt)]
    U = W[W.kind == "unbiased"].pivot_table(index="subject", columns="subset", values=["w_a", "alpha_a"])
    B = {"w_unbiased_split_half": split_half(pd.DataFrame({"h1": U[("w_a", "h1")], "h2": U[("w_a", "h2")]}), "h1", "h2")}
    block = {"w_a (action)": ("action", "w_a"), "w_r (win+lose)": ("win+lose", "w_r"),
             "w_b (bayes+action)": ("bayes+action", "w_b"), "w_b (bayes)": ("bayes", "w_b")}
    for lab, (m, c) in block.items():
        allv = F[(F.subset == "all") & (F.model == m)].set_index("subject")[c]
        d = pd.concat([allv, U[("w_a", "all")]], axis=1).dropna()
        d = d[d.index.isin(wt)]
        r = stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])
        h = halves(F[F.subject.isin(wt)], m, c).join(
            pd.DataFrame({"u1": U[("w_a", "h1")], "u2": U[("w_a", "h2")]}), how="inner").dropna()
        h["r1"] = residualize(h, "h1", ["u1"])
        h["r2"] = residualize(h, "h2", ["u2"])
        B[lab] = {"rho_with_unbiased_perseveration": round(float(r[0]), 3), "p": float("%.2g" % r[1]),
                  "split_half": split_half(h, "h1", "h2"),
                  "split_half_controlling_unbiased_perseveration": split_half(h, "r1", "r2")}
    R["B_unbiased_trials"] = B

    # ---------------------------------------------------------------- C. covariates
    cov = COV[COV.subject.isin(wt)].pivot_table(index="subject", columns="subset",
                                                values=["lapse", "sensitivity", "median_rt", "frac_disengaged",
                                                        "n_trials"])
    sexage = meta.reindex(cov.index)[["sex", "age_weeks_at_first_session"]]
    C = {}
    for lab, (m, c) in block.items():
        allv = F[(F.subset == "all") & (F.model == m)].set_index("subject")[c]
        corr = {}
        for k in ("lapse", "sensitivity", "median_rt", "frac_disengaged", "n_trials"):
            d = pd.concat([allv, cov[(k, "all")]], axis=1).dropna()
            r = stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])
            corr[k] = {"rho": round(float(r[0]), 3), "p": float("%.2g" % r[1])}
        d = pd.concat([allv, sexage.age_weeks_at_first_session], axis=1).dropna()
        corr["age"] = {"rho": round(float(stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0]), 3)}
        sx = pd.concat([allv, sexage.sex], axis=1).dropna()
        sx = sx[sx.sex.isin(["M", "F"])]
        corr["sex_M_vs_F_p"] = float("%.2g" % stats.mannwhitneyu(sx[sx.sex == "M"].iloc[:, 0],
                                                                  sx[sx.sex == "F"].iloc[:, 0]).pvalue)
        h = halves(F[F.subject.isin(wt)], m, c)
        for hh in ("h1", "h2"):
            for k in ("lapse", "sensitivity", "median_rt", "frac_disengaged"):
                h[f"{k}_{hh}"] = cov[(k, hh)].reindex(h.index)
            h[f"logn_{hh}"] = np.log(cov[("n_trials", hh)].reindex(h.index))
        h = h.join(sexage).dropna()
        h["sex"] = h.sex.astype(str)
        for hh in ("h1", "h2"):
            h[f"res_{hh}"] = residualize(h, hh, [f"lapse_{hh}", f"sensitivity_{hh}", f"median_rt_{hh}",
                                                 f"frac_disengaged_{hh}", f"logn_{hh}", "sex",
                                                 "age_weeks_at_first_session"])
        C[lab] = {"correlations": corr, "split_half": split_half(h, "h1", "h2"),
                  "split_half_controlling_all_covariates": split_half(h, "res_h1", "res_h2")}
    R["C_covariates"] = C

    # ---------------------------------------------------------------- D. early vs late
    D = {}
    for model, cols in PARAMS.items():
        for c in cols:
            el = halves(W[W.kind == "real"], model, c, "early", "late")
            oe = halves(F[F.subject.isin(set(el.index))], model, c)
            D[f"{model}:{c}"] = {"odd_even": split_half(oe, "h1", "h2").get("spearman_brown"),
                                 "early_late": split_half(el, "h1", "h2").get("spearman_brown"),
                                 "n": len(el)}
    R["D_early_vs_late"] = D

    # ---------------------------------------------------------------- E. continuous h
    Hc = W[(W.model == "bayes_cont")]
    hall = np.log10(Hc[Hc.subset == "all"].h.dropna().to_numpy())
    E = {"n": len(hall), "median_h": round(float(10 ** np.median(hall)), 4),
         "split_half_log_h": split_half(halves(Hc, "bayes_cont", "h"), "h1", "h2")}
    try:
        import diptest
        d0 = diptest.dipstat(hall)
        null = [diptest.dipstat(RNG.normal(hall.mean(), hall.std(), len(hall))) for _ in range(1000)]
        E["dip"], E["dip_boot_p"] = round(float(d0), 4), float((np.sum(np.array(null) >= d0) + 1) / 1001)
    except ImportError:
        pass
    R["E_continuous_h"] = E

    # ---------------------------------------------------------------- F. model identity reliability
    Fh = F[F.subset.isin(["h1", "h2"]) & F.subject.isin(wt) & F.model.isin(list(N_EXTRA))].copy()
    Fh["bic"] = 2 * Fh.nll + Fh.model.map(N_EXTRA) * np.log(Fh.n)
    win = Fh.loc[Fh.groupby(["subject", "subset"]).bic.idxmin()].pivot(index="subject", columns="subset",
                                                                          values="model").dropna()
    agree = float((win.h1 == win.h2).mean())
    pa, pb = win.h1.value_counts(normalize=True), win.h2.value_counts(normalize=True)
    chance = float(sum(pa.get(k, 0) * pb.get(k, 0) for k in set(pa.index) | set(pb.index)))
    conf = pd.crosstab(win.h1, win.h2)
    conf.to_csv(out / "model_identity_confusion.csv")
    R["F_model_identity"] = {"n": len(win), "agreement": round(agree, 3), "chance": round(chance, 3),
                             "kappa": round((agree - chance) / (1 - chance), 3),
                             "winner_frac_h1": pa.round(3).to_dict()}

    # ---------------------------------------------------------------- G. multivariate clustering
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    G = {}
    for set_name, models_ in [("winlose+bayesaction_8", ("win+lose", "bayes+action")), ("winlose_4", ("win+lose",))]:
        feats = {}
        for model in models_:
            x = F[(F.subset == "all") & (F.model == model) & F.subject.isin(wt)].set_index("subject")
            for c in PARAMS[model]:
                feats[f"{model}:{c}"] = tr(c, x[c])
        X = pd.DataFrame(feats).replace([np.inf, -np.inf], np.nan).dropna()
        Z = ((X - X.mean()) / X.std()).to_numpy()
        # null: unimodal dependence (Gaussian copula) with the observed (possibly skewed) marginals
        ns = stats.norm.ppf((stats.rankdata(Z, axis=0) - 0.5) / len(Z))
        Sc = np.corrcoef(ns.T)
        srt = np.sort(Z, axis=0)

        def null_sample():
            g = RNG.multivariate_normal(np.zeros(Z.shape[1]), Sc, len(Z))
            idx = np.clip((stats.norm.cdf(g) * len(Z)).astype(int), 0, len(Z) - 1)
            return np.take_along_axis(srt, idx, axis=0)

        def sil(z, k):
            lab = KMeans(k, n_init=10, random_state=0).fit_predict(z)
            return silhouette_score(z, lab)
        g = {"n_mice": len(Z), "features": list(X.columns)}
        for k in (2, 3, 4, 5):
            s0 = sil(Z, k)
            null = [sil(null_sample(), k) for _ in range(args.n_boot)]
            g[f"k{k}"] = {"silhouette": round(float(s0), 3), "null_mean": round(float(np.mean(null)), 3),
                          "p": float((np.sum(np.array(null) >= s0) + 1) / (args.n_boot + 1))}
        G[set_name] = g
    R["G_multivariate_clustering"] = G

    # ---------------------------------------------------------------- figure
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for i, (tab, lab) in enumerate([(A, "all sessions")] + ([(A4, "last 4 sessions")] if "A4" in dir() else [])):
        t = tab.assign(lbl=tab.model + ":" + tab.param)
        y = np.arange(len(t)) + i * 0.3
        ax[0].scatter(t.observed_sb, y, color=["#257de0", "#f47230"][i], s=22, label=f"observed ({lab})")
        ax[0].scatter(t.ceiling_sb, y, color=["#257de0", "#f47230"][i], s=40, marker="|", label=f"ceiling ({lab})")
        ax[0].hlines(y, t.observed_sb, t.ceiling_sb, color=["#257de0", "#f47230"][i], lw=0.8, alpha=0.5)
    ax[0].set_yticks(np.arange(len(A)) + 0.15, A.model + ":" + A.param, fontsize=7)
    ax[0].set(xlabel="split-half reliability (Spearman-Brown)", xlim=(0, 1.02),
              title="Observed reliability vs noise ceiling")
    ax[0].legend(fontsize=6, loc="lower left")
    allv = F[(F.subset == "all") & (F.model == "win+lose") & F.subject.isin(wt)].set_index("subject").w_r
    d = pd.concat([U[("w_a", "all")], allv], axis=1).dropna()
    ax[1].scatter(d.iloc[:, 0], d.iloc[:, 1], s=10, alpha=0.6, color="#257de0")
    ax[1].set(xlabel="perseveration weight, unbiased trials", ylabel="win weight, biased blocks (win+lose)",
              title=f"ρ = {stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0]:.2f}")
    keys = ["lapse", "sensitivity", "median_rt", "frac_disengaged", "n_trials"]
    M = pd.DataFrame({lab: [C[lab]["correlations"][k]["rho"] for k in keys] for lab in C}, index=keys)
    im = ax[2].imshow(M.to_numpy(), cmap="RdBu_r", vmin=-0.6, vmax=0.6)
    ax[2].set_xticks(range(len(M.columns)), M.columns, rotation=30, ha="right", fontsize=7)
    ax[2].set_yticks(range(len(keys)), keys)
    for i in range(len(keys)):
        for j in range(len(M.columns)):
            ax[2].text(j, i, f"{M.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax[2].set_title("prior weight vs covariates (Spearman ρ)")
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / "revision_behaviour.png", dpi=130)

    (out / "summary_revision.json").write_text(json.dumps(R, indent=2, default=str))
    lines = []
    for k, v in R.items():
        if isinstance(v, list):
            lines.append(f"{k}:")
            lines += [f"  {r}" for r in v]
        else:
            lines.append(f"{k}: {v}")
    (out / "summary_revision.txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

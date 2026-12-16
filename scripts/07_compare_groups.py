"""Step 03: autism-model lines vs controls, and the wild-type continuum.

1. Group comparison of fitted parameters (all-session fits):
   wt | asd_project_wt (same-lab C57BL/6J controls) | Fmr1 | Cntnap2 | Shank3.
   Mann-Whitney U vs the same-lab controls (the fair comparison) and vs wt.
2. "Autism-model axis": a cross-validated logistic classifier separating mutants
   from same-lab controls (same lab and rig, so not a lab effect). Its score is
   then applied to wild-type mice: is there a continuum of autism-model-like
   prior updating among normal mice, and is a mouse's score stable
   (split-half reliability of the score)?
3. Uni- vs multimodality of key parameters in wild-type mice (dip test if the
   `diptest` package is installed; Gaussian-mixture BIC always).

Example:
    python scripts/07_compare_groups.py --results results/step02 results/winlose \
        --meta results/mouse_meta.csv --out results/step03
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
from priorspeed.stats import read_all, split_half  # noqa: E402

FEATURES = {"stim+action": ["alpha_s", "w_s", "alpha_a", "w_a"],
            "bayes+action": ["h", "w_b", "alpha_a", "w_a"],
            "win+lose": ["alpha_r", "w_r", "alpha_e", "w_e"],
            "action": ["alpha_a", "w_a"], "bayes": ["h", "w_b"]}
LOG = ("alpha_s", "alpha_a", "alpha_r", "alpha_e", "h")
GROUPS = ["wt", "asd_project_wt", "Fmr1", "Cntnap2", "Shank3"]
CLF_MODELS = ("stim+action", "bayes+action")


def wide(F, subset):
    """One row per mouse, columns '<model>:<param>' (log10 for rates)."""
    out = {}
    for model, cols in FEATURES.items():
        x = F[(F.subset == subset) & (F.model == model)].set_index("subject")
        for c in cols:
            if c in x:
                out[f"{model}:{c}"] = np.log10(x[c]) if c in LOG else x[c]
    return pd.DataFrame(out)


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.mean(np.sign(a[:, None] - b[None, :])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sfx = args.suffix

    F = read_all(args.results, "model_fits").drop_duplicates(["subject", "subset", "model"])
    meta = pd.read_csv(args.meta).set_index("subject")
    grp = meta.group.where(meta.group != "asd_model", meta.asd_line)
    X = wide(F, "all").join(grp.rename("grp"), how="inner")
    X = X[X.grp.isin(GROUPS)]
    info = read_all(args.results, "mouse_info").drop_duplicates("subject").set_index("subject")
    R = {"n_per_group": X.grp.value_counts().to_dict(),
         "median_sessions_per_group": info.n_sessions_included.groupby(X.grp).median().to_dict()}

    # ------------------------------------------------------------ 1) group comparison
    feats = [c for c in X.columns if c != "grp"]
    rows = []
    ctrl, wt = X[X.grp == "asd_project_wt"], X[X.grp == "wt"]
    mut = X[X.grp.isin(["Fmr1", "Cntnap2", "Shank3"])]
    for f in feats:
        row = {"feature": f, **{g: round(float(X[X.grp == g][f].median()), 3) for g in GROUPS}}
        for name, a, b in [("mut_vs_ctrl", mut[f], ctrl[f]), ("mut_vs_wt", mut[f], wt[f]),
                           ("ctrl_vs_wt", ctrl[f], wt[f])]:
            a, b = a.dropna(), b.dropna()
            if len(a) > 3 and len(b) > 3:
                row[f"p_{name}"] = float("%.2g" % stats.mannwhitneyu(a, b)[1])
                row[f"cliff_{name}"] = round(cliffs_delta(a, b), 2)
        rows.append(row)
    G = pd.DataFrame(rows)
    G.to_csv(out / f"group_comparison{sfx}.csv", index=False)
    R["frac_negative_w_s_per_group"] = (X["stim+action:w_s"] < 0).groupby(X.grp).mean().round(2).to_dict()

    # ------------------------------------------------------------ 2) autism-model axis
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cf = [c for c in feats if c.split(":")[0] in CLF_MODELS]
    train = X[X.grp.isin(["asd_project_wt", "Fmr1", "Cntnap2", "Shank3"])].dropna(subset=cf)
    y = (train.grp != "asd_project_wt").astype(int).to_numpy()
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000))
    X["asd_score"] = np.nan
    auc = np.nan
    if len(train) >= 10 and 0 < y.sum() < len(y):
        score_cv = cross_val_predict(clf, train[cf], y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                                     method="decision_function")
        auc = roc_auc_score(y, score_cv)
        # permutation null for the AUC
        rng = np.random.default_rng(0)
        null = [roc_auc_score(rng.permutation(y), score_cv) for _ in range(2000)]
        R["asd_axis_cv_auc_mutants_vs_samelab_controls"] = round(float(auc), 3)
        R["asd_axis_auc_perm_p"] = float((np.sum(np.array(null) >= auc) + 1) / (len(null) + 1))
        clf.fit(train[cf], y)
        coefs = pd.Series(clf[-1].coef_[0], index=cf).round(2)
        R["asd_axis_coefficients_standardised"] = coefs.to_dict()

        ok = X[cf].notna().all(axis=1)
        X.loc[ok, "asd_score"] = clf.decision_function(X.loc[ok, cf])
        R["asd_score_median_per_group"] = X.groupby("grp").asd_score.median().round(2).to_dict()
        # reliability of the score in wild-type mice: score from odd vs even session fits
        sc = {}
        for h in ("h1", "h2"):
            Xh = wide(F, h)
            okh = Xh[cf].notna().all(axis=1)
            sc[h] = pd.Series(clf.decision_function(Xh.loc[okh, cf]), index=Xh.index[okh])
        S = pd.DataFrame(sc).join(X.grp)
        R["asd_score_split_half_wt"] = split_half(S[S.grp == "wt"], "h1", "h2")
        R["asd_score_split_half_all"] = split_half(S, "h1", "h2")
        thr = np.percentile(X.loc[X.grp.isin(["Fmr1", "Cntnap2", "Shank3"]), "asd_score"].dropna(), 25)
        R["frac_wt_above_mutant_25th_percentile"] = round(float((X[X.grp == "wt"].asd_score > thr).mean()), 3)

    # ------------------------------------------------------------ 3) modality in WT
    from sklearn.mixture import GaussianMixture
    mod = {}
    try:
        import diptest
    except ImportError:
        diptest = None
    for f in ["stim+action:alpha_s", "stim+action:w_s", "bayes+action:h", "action:alpha_a", "asd_score"]:
        v = X.loc[X.grp == "wt", f].dropna().to_numpy()
        if len(v) < 20:
            continue
        bic = [round(float(GaussianMixture(k, n_init=5, random_state=0).fit(v[:, None]).bic(v[:, None])), 1)
               for k in (1, 2, 3)]
        mod[f] = {"n": len(v), "gmm_bic_k123": bic}
        if diptest is not None:
            d, p = diptest.diptest(v)
            mod[f].update(dip=round(float(d), 4), dip_p=float("%.2g" % p))
    R["wt_modality"] = mod

    # ------------------------------------------------------------ figure
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for i, f in enumerate(["stim+action:w_s", "stim+action:alpha_s"]):
        data = [X[X.grp == g][f].dropna() for g in GROUPS]
        ax[i].boxplot(data, showfliers=False)
        for j, d in enumerate(data):
            ax[i].scatter(np.full(len(d), j + 1) + rng.uniform(-.15, .15, len(d)), d, s=6, alpha=.5)
        ax[i].set_xticks(range(1, len(GROUPS) + 1), GROUPS, rotation=20)
        ax[i].set_title(f)
    for g in GROUPS:
        v = X[X.grp == g].asd_score.dropna()
        if len(v):
            ax[2].hist(v, bins=25, histtype="step", density=True, label=f"{g} (n={len(v)})", lw=1.5)
    ax[2].set(xlabel="autism-model axis score", ylabel="density", title=f"CV AUC mutants vs controls = {auc:.2f}")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"groups{sfx}.png", dpi=130)

    X.to_csv(out / f"mouse_features{sfx}.csv")
    (out / f"summary_groups{sfx}.json").write_text(json.dumps(R, indent=2, default=str))
    txt = "\n".join(f"{k}: {v}" for k, v in R.items())
    txt += "\n\ngroup comparison (medians; p and Cliff's delta):\n" + G.to_string(index=False)
    (out / f"summary_groups{sfx}.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()

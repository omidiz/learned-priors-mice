"""Step 2 (models): summarise model comparison, reliability and recovery.

Questions answered:
  1. Which model explains choices best (cross-validated)? Do hybrids beat single kernels?
  2. Which mice use the prior at all (likelihood-ratio test vs no-prior model)?
  3. Which parameters are stable individual traits (split-half reliability)?
  4. Can the parameters and models be recovered from simulated data (all sessions
     vs only 4 sessions, the typical number for brain-wide-map mice)?

Writes summary.txt (short), summary.json and models.png into --out.

Example (Kaggle):
    python scripts/05_summarize_models.py --results /kaggle/working/results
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
from priorspeed.hybrid import MODELS, N_EXTRA  # noqa: E402
from priorspeed.stats import read_all, residualize, split_half  # noqa: E402

LOG_PARAMS = ("alpha_s", "alpha_a", "alpha_r", "alpha_e", "h")
MODEL_PARAMS = {"stim": ["alpha_s", "w_s"], "action": ["alpha_a", "w_a"], "bayes": ["h", "w_b"],
                "stim+action": ["alpha_s", "w_s", "alpha_a", "w_a"],
                "bayes+action": ["h", "w_b", "alpha_a", "w_a"],
                "win+lose": ["alpha_r", "w_r", "alpha_e", "w_e"]}
P_PRIOR_USER = 0.001


def tr(col, v):
    return np.log10(v) if col in LOG_PARAMS else v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", default=["results"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--meta", default=None, help="mouse_meta.csv from 06_subject_metadata.py")
    ap.add_argument("--groups", nargs="+", default=None, help="keep only these groups, e.g. wt")
    ap.add_argument("--suffix", default="", help="added to output file names")
    args = ap.parse_args()
    out = Path(args.out or args.results[0])
    out.mkdir(parents=True, exist_ok=True)

    F = read_all(args.results, "model_fits")
    CV = read_all(args.results, "model_cv")
    REC = read_all(args.results, "recovery")
    INFO = read_all(args.results, "mouse_info").drop_duplicates("subject")
    if args.groups:
        meta = pd.read_csv(args.meta)
        keep = set(meta[meta.group.isin(args.groups)].subject)
        F, CV, INFO = F[F.subject.isin(keep)], CV[CV.subject.isin(keep)], INFO[INFO.subject.isin(keep)]
        print(f"groups {args.groups}: {F.subject.nunique()} mice")
    sfx = args.suffix
    R = {"n_mice_fitted": int(F.subject.nunique()), "n_mice_cv": int(CV.subject.nunique()),
         "n_mice_halves": int(F[F.subset == "h1"].subject.nunique())}

    # ---------------------------------------------------------------- 1) CV model comparison
    cv = CV.pivot(index="subject", columns="model", values="cv_nll")
    ntest = CV.groupby("subject").n_test.first()
    best = cv.idxmin(axis=1)
    R["best_model_frac_mice"] = best.value_counts(normalize=True).round(3).to_dict()
    d_per_trial = cv.sub(cv["action"], axis=0).div(ntest, axis=0) * 1000  # milli-nats / trial
    R["cv_delta_vs_action_mnats_per_trial_median"] = d_per_trial.median().round(2).to_dict()
    R["cv_delta_vs_action_frac_mice_better"] = (d_per_trial < 0).mean().round(3).to_dict()
    R["cv_total_delta_vs_action_nats"] = cv.sub(cv["action"], axis=0).sum().round(1).to_dict()

    # ---------------------------------------------------------------- 2) prior users
    A = F[F.subset == "all"].pivot(index="subject", columns="model", values="nll")
    lr = {m: 2 * (A["none"] - A[m]) for m in MODELS if m != "none"}
    p_best = pd.DataFrame({m: stats.chi2.sf(lr[m], N_EXTRA[m]) for m in lr}, index=A.index).min(axis=1)
    users = p_best[p_best < P_PRIOR_USER].index
    R["prior_users"] = f"{len(users)}/{len(p_best)}"
    R["non_users"] = sorted(set(p_best.index) - set(users))

    # ---------------------------------------------------------------- 3) parameters + reliability
    W = F[F.subject.isin(users)]
    params, rel, corr = {}, {}, {}
    halves = W[W.subset.isin(["h1", "h2"])]
    info = INFO.set_index("subject")
    for model, cols in MODEL_PARAMS.items():
        allf = W[(W.subset == "all") & (W.model == model)].set_index("subject")
        params[model] = {c: [round(float(x), 3) for x in allf[c].quantile([.5, .25, .75])] for c in cols}
        h = halves[halves.model == model].pivot(index="subject", columns="subset", values=cols)
        for c in cols:
            if (c, "h1") not in h:
                continue
            d = pd.DataFrame({"h1": tr(c, h[(c, "h1")]), "h2": tr(c, h[(c, "h2")])})
            rel[f"{model}:{c}"] = split_half(d, "h1", "h2")
            d = d.join(info[["lab"]])
            for k in ("h1", "h2"):
                d[f"{k}_res"] = residualize(d, k, ["lab"])
            rel[f"{model}:{c} | lab"] = split_half(d, "h1_res", "h2_res")
        if len(cols) == 4:  # correlations between hybrid parameters across mice
            x = allf[cols].copy()
            for c in cols:
                x[c] = tr(c, x[c])
            corr[model] = x.corr(method="spearman").round(2).to_dict()
    R["params_median_IQR_prior_users"] = params
    R["param_correlations_spearman"] = corr

    # ---------------------------------------------------------------- 4) recovery
    rec_out, conf = {}, None
    if len(REC):
        allr = REC[REC.subset == "all"]
        cvr = allr.pivot_table(index=["subject", "gen"], columns="model", values="cv_nll")
        win = cvr.idxmin(axis=1).reset_index(name="winner")
        conf = pd.crosstab(win.gen, win.winner, normalize="index").round(2)
        R["model_recovery_confusion"] = conf.to_dict(orient="index")
        for sub in ("all", "first4"):
            g = REC[(REC.subset == sub) & (REC.model == REC.gen)]
            for model, cols in MODEL_PARAMS.items():
                gm = g[g.model == model]
                for c in cols:
                    d = gm[[f"true_{c}", c]].dropna()
                    if len(d) >= 8:
                        rec_out[f"{sub}:{model}:{c}"] = {
                            "n": len(d), "spearman": round(float(stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0]), 3)}
        R["parameter_recovery"] = rec_out

    # ---------------------------------------------------------------- figure
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    order = [m for m in MODELS if m != "action" and m in d_per_trial]
    ax[0, 0].boxplot([d_per_trial[m].dropna().clip(-80, 80) for m in order], showfliers=False)
    ax[0, 0].set_xticks(range(1, len(order) + 1), order, rotation=30)
    ax[0, 0].axhline(0, color="k", lw=.7)
    ax[0, 0].set(ylabel="CV NLL − action (milli-nats/trial)", title="<0: better than action kernel")
    for i, (model, a, b) in enumerate([("stim+action", "alpha_s", "alpha_a"), ("bayes+action", "h", "alpha_a")]):
        x = W[(W.subset == "all") & (W.model == model)]
        ax[0, i + 1].scatter(tr(a, x[a]), tr(b, x[b]), s=10, alpha=.6)
        ax[0, i + 1].set(xlabel=f"log10 {a}", ylabel=f"log10 {b}", title=f"{model}: mice (prior users)")
    for i, (model, c) in enumerate([("stim+action", "alpha_s"), ("stim+action", "alpha_a")]):
        h = halves[halves.model == model].pivot(index="subject", columns="subset", values=c)
        if "h1" in h:
            ax[1, i].scatter(tr(c, h.h1), tr(c, h.h2), s=10, alpha=.6)
            r = rel.get(f"{model}:{c}", {}).get("r")
            ax[1, i].set(xlabel="odd sessions", ylabel="even sessions", title=f"split-half {model} {c}: r={r}")
    if conf is not None:
        cols = [m for m in MODELS if m in conf.columns]
        im = ax[1, 2].imshow(conf.reindex(columns=cols, fill_value=0).to_numpy(), vmin=0, vmax=1, cmap="Blues")
        ax[1, 2].set_xticks(range(len(cols)), cols, rotation=30)
        ax[1, 2].set_yticks(range(len(conf.index)), conf.index)
        ax[1, 2].set(xlabel="best CV model", ylabel="generating model", title="model recovery")
        fig.colorbar(im, ax=ax[1, 2])
    fig.tight_layout()
    fig.savefig(out / f"models{sfx}.png", dpi=130)

    (out / f"summary_models{sfx}.json").write_text(json.dumps(R, indent=2, default=str))
    lines = [f"{k}: {v}" for k, v in R.items() if k not in ("parameter_recovery", "param_correlations_spearman")]
    lines += ["split-half reliability (prior users):"] + [f"  {k}: {v}" for k, v in rel.items()]
    lines += ["parameter recovery (spearman true vs fitted):"] + \
             [f"  {k}: {v}" for k, v in R.get("parameter_recovery", {}).items()]
    lines += ["parameter correlations across mice:"] + \
             [f"  {k}: {v}" for k, v in R["param_correlations_spearman"].items()]
    txt = "\n".join(lines)
    (out / f"summary_models{sfx}.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()

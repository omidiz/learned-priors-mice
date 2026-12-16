"""Step 3: merge fit outputs (all shards) and answer the pilot questions.

  * How fast do mice update their prior? (distribution of alpha / tau)
  * Which update rule fits better: stimulus kernel or action kernel?
  * Is updating speed a stable individual trait? (split-half reliability,
    Spearman-Brown, bootstrap CIs, ICC from session-level fits, and reliability
    after regressing out lab and performance)
  * Do model-based and model-free speed measures agree?
  * Preview of Q2: continuous vs discrete (Gaussian mixture BIC)

Writes summary.txt (short, to paste back into the chat), summary.json, figures.

Example (Kaggle):
    python scripts/03_summarize.py --results /kaggle/working/results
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
from priorspeed.stats import icc1, read_all, residualize, split_half  # noqa: E402

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", default=["results"],
                    help="directories with fit outputs (searched recursively)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or args.results[0])
    out.mkdir(parents=True, exist_ok=True)

    sess = read_all(args.results, "session_fits")
    subj = read_all(args.results, "subject_fits")
    curves = read_all(args.results, "switch_curves")
    good = subj[subj.n_sessions_included >= 1].copy()
    halves = subj[subj.h1_stimulus_alpha.notna()].copy() if "h1_stimulus_alpha" in subj else subj.iloc[:0]
    R = {"n_sessions_total": int(len(sess)), "n_sessions_included": int(sess.included.sum()),
         "n_mice": int(len(good)), "n_mice_with_halves": int(len(halves)),
         "n_bwm_mice": int(good.bwm_subject.sum())}

    # 1) speed of updating
    for k in ("stimulus", "action"):
        a = good[f"all_{k}_alpha"]
        R[f"{k}_alpha_median_IQR"] = [round(x, 3) for x in a.quantile([.5, .25, .75])]
        R[f"{k}_tau_trials_median"] = round(good[f"all_{k}_tau_trials"].median(), 2)
        R[f"{k}_alpha_at_bound_frac"] = round(good[f"all_{k}_alpha_at_bound"].astype(float).mean(), 3)
    R["tau_mf_median_IQR"] = [round(x, 2) for x in good.all_tau_mf.quantile([.5, .25, .75])]

    # 2) model comparison (same number of parameters -> compare NLL directly)
    d_nll = good.all_stimulus_nll - good.all_action_nll
    R["action_kernel_better_frac_mice"] = round((d_nll > 0).mean(), 3)
    R["delta_nll_stim_minus_action_median"] = round(float(d_nll.median()), 1)
    R["learned_prior_beats_true_block_frac"] = round(
        (good[["all_stimulus_nll", "all_action_nll"]].min(axis=1) < good.all_stimulus_nll_oracle).mean(), 3)

    # 3) reliability
    rel = {}
    for name, col in [("log10_alpha_stimulus", "{h}_stimulus_log10_alpha"),
                      ("log10_alpha_action", "{h}_action_log10_alpha"),
                      ("log_tau_mf", "{h}_tau_mf"),
                      ("w_prior_action", "{h}_action_w_prior"),
                      ("bias_shift_zero (reference)", "{h}_bias_shift_zero"),
                      ("acc_high_contrast (reference)", "{h}_acc_high_contrast")]:
        a, b = col.format(h="h1"), col.format(h="h2")
        if a in halves:
            h = halves.copy()
            if "tau_mf" in col:
                h[a], h[b] = np.log(h[a]), np.log(h[b])
            rel[name] = split_half(h, a, b)
    # reliability after removing lab and performance effects (computed within each half)
    for k in ("stimulus", "action"):
        h = halves.copy()
        for hh in ("h1", "h2"):
            h[f"{hh}_res"] = residualize(h, f"{hh}_{k}_log10_alpha",
                                         ["lab", f"{hh}_acc_high_contrast", f"{hh}_n_valid_trials"])
        rel[f"log10_alpha_{k} | lab+accuracy+n_trials"] = split_half(h, "h1_res", "h2_res")
    R["split_half_reliability"] = rel
    R["icc_session_level"] = {k: icc1(sess[sess.included], f"{k}_log10_alpha") for k in ("stimulus", "action")}
    R["lab_effect_kruskal_p"] = {k: float("%.2g" % stats.kruskal(*[g.dropna() for _, g in
                                 good.groupby("lab")[f"all_{k}_log10_alpha"] if g.notna().sum() > 2])[1])
                                 for k in ("stimulus", "action")}

    # identifiability check: are alpha and prior weight w traded off against each other?
    for k in ("stimulus", "action"):
        d = good[[f"all_{k}_log10_alpha", f"all_{k}_w_prior"]].dropna()
        R[f"spearman_log_alpha_vs_w_{k}"] = round(float(stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0]), 3)

    # 4) model-based vs model-free agreement
    for k in ("stimulus", "action"):
        d = good[[f"all_{k}_log10_alpha", "all_tau_mf"]].dropna()
        R[f"spearman_log_alpha_{k}_vs_tau_mf"] = round(float(stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0]), 3)

    # 5) continuous vs discrete preview (mice with >=4 sessions)
    try:
        from sklearn.mixture import GaussianMixture
        X = halves[["all_stimulus_log10_alpha", "all_action_log10_alpha"]].dropna().to_numpy()
        X = (X - X.mean(0)) / X.std(0)
        R["gmm_bic_k1_to_4"] = [round(float(GaussianMixture(k, n_init=10, random_state=0).fit(X).bic(X)), 1)
                                for k in range(1, 5)]
    except Exception as e:  # noqa: BLE001
        R["gmm_bic_k1_to_4"] = str(e)

    # ---- figures
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    for i, k in enumerate(("stimulus", "action")):
        ax[0, i].hist(good[f"all_{k}_log10_alpha"].dropna(), bins=30, color="C%d" % i)
        ax[0, i].set(xlabel="log10 alpha (per mouse, pooled)", ylabel="mice", title=f"{k} kernel")
        ax[1, i].scatter(halves[f"h1_{k}_log10_alpha"], halves[f"h2_{k}_log10_alpha"], s=12, alpha=.6)
        r = rel.get(f"log10_alpha_{k}", {}).get("r")
        ax[1, i].set(xlabel="odd sessions", ylabel="even sessions", title=f"split-half {k}: r={r}")
        lim = ax[1, i].get_xlim()
        ax[1, i].plot(lim, lim, "k--", lw=.8)
    ax[0, 2].hist(d_nll.clip(-500, 500), bins=30, color="C2")
    ax[0, 2].axvline(0, color="k")
    ax[0, 2].set(xlabel="NLL(stimulus) - NLL(action)  (>0: action better)", ylabel="mice")
    if len(curves):
        q = good.set_index("subject").all_action_log10_alpha.dropna()
        terc = pd.qcut(q, 3, labels=["slow", "mid", "fast"])
        c = curves.merge(terc.rename("group"), left_on="subject", right_index=True)
        for gname, g in c.groupby("group", observed=True):
            g = g.assign(k=g.p_new.fillna(0) * g.n)
            m = g.groupby("t")[["k", "n"]].sum()
            ax[1, 2].plot(m.index, m.k / m.n, label=gname)
        ax[1, 2].axhline(.5, color="k", lw=.5)
        ax[1, 2].set(xlabel="trials after block switch", ylabel="P(choice = new block side), low contrast",
                     title="mice split by action-kernel alpha")
        ax[1, 2].legend()
    fig.tight_layout()
    fig.savefig(out / "pilot_behavior.png", dpi=130)

    (out / "summary.json").write_text(json.dumps(R, indent=2, default=str))
    lines = [f"{k}: {v}" for k, v in R.items() if k != "split_half_reliability"]
    lines += ["split-half reliability:"] + [f"  {k}: {v}" for k, v in rel.items()]
    txt = "\n".join(lines)
    (out / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()

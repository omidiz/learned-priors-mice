"""Figures v4 (after the round-3 review). As v3 (scripts/24_figures_v3.py) except:

  Fig 3  sensory sensitivity in logit space (no mechanical coupling with the prior),
         raw / partial / cross-split correlations (step 14, Kaggle)
  Fig 5  coupling with the saturated base after removing movements from the neurons
         (synthetic null), Cosmos divisions under the same test, and the decomposition of
         the negative coupling in poorly decoded sessions (step 14)
  Fig S3 prior weight against logit sensitivity in mice and in ideal observers analysed with
         the mouse pipeline (scripts/29_round4_checks.py)

    python scripts/28_figures_v4.py --out figures
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("f24", HERE / "24_figures_v3.py")
f24 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(f24)
f13, f20 = f24.f13, f24.f20
plt, C, INK2, AXIS = f24.plt, f24.C, f24.INK2, f24.AXIS
panel, save, scatter_r, jload, bh, mouse_mean_test = (f24.panel, f24.save, f24.scatter_r, f24.jload, f24.bh,
                                                       f24.mouse_mean_test)


def fig3(root, out, wt, F):
    R9 = jload(root / "results/step09/summary/summary_revision.json")
    S13 = pd.read_csv(root / "results/step13/sensitivity/sensitivity_measures.csv").set_index("subject")
    L = pd.read_csv(root / "results/step14/sensitivity_logit/sensitivity_logit_measures.csv")
    L = L[L.subset == "all"].set_index("subject")
    R14 = jload(root / "results/step14/sensitivity_logit/summary_sensitivity_logit.json")
    R4 = jload(root / "results/step14/round4/summary_round4.json")["B_all_models_logit_covariates_and_perseveration"]
    fig, ax = f13.layout("AB;CD", (6.5, 5.6))
    scatter_r(ax[0], S13.perseveration, S13.w_r, color=C[0])
    ax[0].set(xlabel="perseveration weight\n(unbiased trials, no hidden block)", ylabel="prior weight $w_r$ (win+lose)",
              title="Not perseveration")
    panel(ax[0], "A")
    d = L[["s_logit"]].join(S13.w_r).dropna()
    scatter_r(ax[1], d.s_logit, d.w_r, color=C[1])
    ax[1].set(xlabel="sensory sensitivity, logit units\n(6.25–12.5%, lapse-corrected)", ylabel="prior weight $w_r$",
              title="Weaker senses, stronger prior")
    panel(ax[1], "B")
    keys = [("s_logit", "logit"), ("s_model", "model\ncoeffi-\ncients"), ("s_unbiased", "unbiased\ntrials\n(logit)"),
            ("slope_unbiased", "slope,\nunbiased"), ("balanced_acc", "balanced\naccuracy\n(prob.)")]
    conds = [("raw", "raw", C[1]), ("partial", "− lapse, perseveration", C[3]),
             ("cross", "cross-split (odd ↔ even)", C[0])]
    x = np.arange(len(keys))
    for i, (cond, lab, col) in enumerate(conds):
        v = []
        for k, _ in keys:
            e = R14[k]
            v.append(e["raw"]["rho"] if cond == "raw" else e["partial_lapse_perseveration"]["rho"]
                     if cond == "partial" else e["cross_split_mean_rho"])
        ax[2].bar(x + (i - 1) * 0.26, v, width=0.24, color=col, label=lab,
                  alpha=[1, 1, 1][i])
    ax[2].axvspan(len(keys) - 1.5, len(keys) - 0.5, color="#eeeeee", zorder=0)
    ax[2].text(len(keys) - 1, -0.57, "biased by\nthe prior", ha="center", fontsize=6, color=INK2)
    ax[2].axhline(0, color=AXIS, lw=0.8)
    ax[2].set_xticks(x, [b for _, b in keys], fontsize=6)
    ax[2].set(ylabel="Spearman ρ with prior weight $w_r$", title="Robust in logit space and across sessions",
              ylim=(-0.6, 0.05))
    ax[2].legend(fontsize=6, loc="lower left")
    ax[2].grid(axis="x", visible=False)
    panel(ax[2], "C")
    labs = [("w_r (win+lose)", "win w"), ("w_a (action)", "choice w"), ("w_b (bayes+action)", "Bayes+\nchoice w"),
            ("w_b (bayes)", "Bayes w")]
    x = np.arange(len(labs))
    vals = [[R9["B_unbiased_trials"][k]["split_half"]["spearman_brown"] for k, _ in labs],
            [R9["B_unbiased_trials"][k]["split_half_controlling_unbiased_perseveration"]["spearman_brown"] for k, _ in labs],
            [R4[k]["spearman_brown"] for k, _ in labs]]  # perseveration + all covariates, logit sensitivity
    for i, v in enumerate(vals):
        ax[3].bar(x + (i - 1) * 0.26, v, width=0.24, color=[C[0], C[2], C[1]][i],
                  label=["raw", "− perseveration", "− perseveration\n  and all covariates"][i])
    ax[3].set_xticks(x, [b for _, b in labs], fontsize=6.5)
    ax[3].set(ylabel="split-half reliability", ylim=(0, 1.2), title="A trait beyond these factors")
    ax[3].set_yticks([0, .2, .4, .6, .8, 1])
    ax[3].legend(fontsize=6, loc="upper center", ncol=3)
    ax[3].grid(axis="x", visible=False)
    panel(ax[3], "D")
    fig.tight_layout()
    save(fig, out, "fig3_trait_sensitivity")


def fig5(root, out, wt):
    S13 = pd.read_csv(root / "results/step13/neural_metrics.csv")
    s13 = S13[S13.level == "all"].set_index("eid")[["p_prior", "z_prior", "z_prior_h1"]]
    # primary analysis: fully cross-fitted decoder (step 15)
    CF = root / "results/step15/coupling_crossfit"
    K = pd.read_csv(CF / "coupling_metrics.csv")
    K = K[K.subject.isin(wt)].join(s13, on="eid")
    A = K[K.level == "all"].copy()
    dec, sel = A.p_prior < 0.05, A.z_prior_h1 > 1.645
    A["q"] = pd.qcut(A.z_prior, 5, labels=False)
    fig, ax = f13.layout("ABB;CCD", (6.5, 6.0))
    # A: coupling vs decoding quality, neural vs synthetic decoders (saturated model)
    tab = A.groupby("q")[["z_prior", "wald_sat", "syn_sat_mean"]].mean()
    ax[0].plot(tab.z_prior, tab.wald_sat, "o-", color=C[0], label="neural decoder")
    ax[0].plot(tab.z_prior, tab.syn_sat_mean, "s--", color=C[1], label="synthetic\n(misspecification)")
    ax[0].axhline(0, color=AXIS, lw=0.8)
    ax[0].set(xlabel="prior decoding z (quintile mean)", ylabel="coupling Wald z (session mean)",
              title="Not misspecification")
    ax[0].legend(fontsize=6, loc="upper left")
    panel(ax[0], "A")
    # B: decodable sessions, increasingly strict tests
    items = [("wald_base", A[dec], "behavioural\nbase"), ("z_base_vs_syn", A[dec], "base −\nsynthetic"),
             ("z_sat_vs_syn", A[dec], "saturated\n− synthetic"),
             ("z_sat_vs_syn_moveres", A[dec], "+ moves\nremoved"),
             ("wald_zero_sat_moveres", A[dec], "+ 0%\ncontrast"),
             ("wald_sat_h2_moveres", A[sel], "+ first-half\nselection")]
    for i, (c, g, lab) in enumerate(items):
        mm, p = mouse_mean_test(g, c)
        e = 1.96 * mm.std() / np.sqrt(len(mm))
        ax[1].errorbar(i, mm.mean(), yerr=e, fmt="o", color=C[0] if i < 3 else C[2], capsize=3)
        ax[1].text(i, mm.mean() + e + 0.05, f"{f24.fmt_p(p)}\nn={len(mm)}", ha="center", fontsize=5.8)
    ax[1].axhline(0, color=AXIS, lw=0.8)
    ax[1].axvline(2.5, color=AXIS, lw=0.6, ls=":")
    ax[1].set_xlim(-0.7, len(items) - 0.3)
    ax[1].set_xticks(range(len(items)), [b for _, _, b in items], fontsize=6)
    ax[1].axvspan(0.5, 3.5, color="#f1f1f1", zorder=0)  # columns on the synthetic-null scale
    for xx in (0.5, 3.5):  # solid separators between the two scales (Wald z | z_syn | Wald z)
        ax[1].axvline(xx, color=INK2, lw=0.9)
    for xx, lab in ((0, "Wald z"), (2, "$z_{syn}$ (vs synthetic null)"), (4.5, "Wald z")):
        ax[1].text(xx, 1.33, lab, ha="center", fontsize=6.5, color=INK2)
    ax[1].set(ylabel="coupling per mouse (±95% CI)", title="Prior-decodable sessions: stricter tests →",
              ylim=(-0.2, 1.42))
    panel(ax[1], "B")
    # C: Cosmos divisions under the strictest test
    decs = set(A[dec].eid)
    Cm = K[(K.level == "cosmos") & K.eid.isin(decs)]
    rows = []
    for r, g in Cm.groupby("region"):
        mm, p = mouse_mean_test(g, "z_sat_vs_syn_moveres")
        if len(mm) >= 10:
            rows.append((r, mm.mean(), 1.96 * mm.std() / np.sqrt(len(mm)), p, len(mm)))
    rows.sort(key=lambda t: -t[1])
    q = bh([t[3] for t in rows])
    for i, (r, m, e, p, n) in enumerate(rows):
        ax[2].bar(i, m, yerr=e, color=C[2] if q[i] < 0.05 else "#c2c2c2", capsize=2, width=0.6)
    ax[2].axhline(0, color=AXIS, lw=0.8)
    ax[2].set_xticks(range(len(rows)), [f"{t[0].replace('Isocortex', 'Iso-\ncortex')}\n({t[4]})" for t in rows], fontsize=6)
    npass = int(sum(qq < 0.05 for qq in q))
    ax[2].set(ylabel="saturated − synthetic (z),\nmovements removed",
              title="By division (green: FDR q < 0.05; n mice)" if npass else
              f"By division (none passes FDR, all q ≥ {min(q):.2f}; n mice)")
    ax[2].grid(axis="x", visible=False)
    panel(ax[2], "C")
    # D: why poorly decoded sessions show negative coupling
    g = A.groupby("q")[["rho_decoder_prior", "rho_within", "rho_between", "z_prior"]].mean()
    ax[3].plot(g.z_prior, g.rho_decoder_prior, "o-", color=INK2, label="overall")
    ax[3].plot(g.z_prior, g.rho_within, "s-", color=C[0], label="within folds")
    ax[3].plot(g.z_prior, g.rho_between, "^--", color=C[1], label="between fold means")
    ax[3].axhline(0, color=AXIS, lw=0.8)
    Fl = pd.read_csv(CF / "summary/fold_level.csv")
    w0 = Fl[Fl.quintile == 0]
    ax[3].text(0.03, 0.97, "worst quintile, fold coupling:\n"
               f"decoder sign − : {w0.wald[w0.r_test < 0].mean():+.2f}\n"
               f"decoder sign + : {w0.wald[w0.r_test >= 0].mean():+.2f}",
               transform=ax[3].transAxes, ha="left", va="top", fontsize=6, color=INK2)
    ax[3].set(xlabel="prior decoding z (quintile mean)", ylabel="decoder–prior correlation",
              title="Negative coupling:\nunstable decoders", ylim=(None, 1.05))
    ax[3].legend(fontsize=6, loc="upper left", bbox_to_anchor=(0, 0.83), handlelength=1.5, frameon=False)
    panel(ax[3], "D")
    fig.tight_layout()
    save(fig, out, "fig5_coupling_misspecification")


def figS3(root, out):
    """Prior weight against logit sensitivity: mice and ideal observers analysed with the same
    pipeline (scripts/29_round4_checks.py, sections A2 and A3)."""
    d = root / "results/step14/round4"
    M = pd.read_csv(d / "mouse_scaling_points.csv")
    P = pd.read_csv(d / "ideal_observer_points.csv")
    R = jload(d / "summary_round4.json")
    A2, A3 = R["A2_ideal_observer_mouse_pipeline"], R["A3_mouse_vs_ideal_slopes"]
    conds = [("sensory_noise_only_beta_0.5", "sensory noise, κ = 0.5", C[0]),
             ("sensory_noise_only_beta_1.0", "sensory noise, κ = 1", C[1]),
             ("sensory_noise_only_beta_2.0", "sensory noise, κ = 2", C[2]),
             ("sensory_noise_only_beta_inf", "sensory noise, κ = 50", C[6]),
             ("decision_noise_only_sigma_0.15", "decision noise only", C[7])]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.1))
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

    def logaxes(a, xt, yt):
        a.set(xscale="log", yscale="log")
        for axis, tk in ((a.xaxis, xt), (a.yaxis, yt)):
            axis.set_major_locator(FixedLocator(tk))
            axis.set_major_formatter(ScalarFormatter())
            axis.set_minor_formatter(NullFormatter())
    lx, ly = np.log(M.s_logit.to_numpy()), np.log(M.w_r.to_numpy())
    b, a = np.polyfit(lx, ly, 1)
    rng = np.random.default_rng(3)
    gx = np.linspace(lx.min(), lx.max(), 50)
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(lx), len(lx))
        bb, aa = np.polyfit(lx[i], ly[i], 1)
        bs.append(aa + bb * gx)
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    ax[0].scatter(np.exp(lx), np.exp(ly), s=7, color=INK2, alpha=0.5, lw=0)
    ax[0].fill_between(np.exp(gx), np.exp(lo), np.exp(hi), color=C[0], alpha=0.25, lw=0)
    ax[0].plot(np.exp(gx), np.exp(a + b * gx), color=C[0], lw=1.5)
    logaxes(ax[0], [0.1, 0.3, 1, 3], [0.5, 1, 2])
    ax[0].set(xlabel="logit sensitivity", ylabel="prior weight $w_r$", title=f"Mice (n = {len(M)})")
    ax[0].text(0.97, 0.94, f"slope {b:.2f}", transform=ax[0].transAxes, ha="right", fontsize=7, color=C[0])
    panel(ax[0], "A")
    for key, lab, col in conds:
        q = P[P.condition == key].groupby("kappa" if key.startswith("decision") else "sigma")[["s_logit", "w_r"]].mean()
        ax[1].plot(q.s_logit, q.w_r, "o-", color=col, ms=3, lw=1.2, label=lab)
    ax[1].plot(np.exp(gx), np.exp(a + b * gx), "--", color=INK2, lw=1, label="mice (fit)")
    logaxes(ax[1], [0.1, 0.3, 1, 3], [0.5, 1, 2])
    ax[1].set(xlabel="logit sensitivity", ylabel="prior weight $w_r$", title="Ideal observers")
    fig.legend(*ax[1].get_legend_handles_labels(), loc="lower center", ncol=6, fontsize=6, frameon=False,
               handlelength=1.5, columnspacing=1.0)
    panel(ax[1], "B")
    labs = ["mice"] + [lab.replace("sensory noise, ", "") for _, lab, _ in conds]
    y = np.arange(len(labs))[::-1]
    ci = A3["mouse_bootstrap_ci"]
    ax[2].axvspan(ci[0], ci[1], color=INK2, alpha=0.12, lw=0)
    ax[2].errorbar(A3["mouse_slope"], y[0], xerr=[[A3["mouse_slope"] - ci[0]], [ci[1] - A3["mouse_slope"]]],
                   fmt="o", color=INK2, ms=4, capsize=2)
    ax[2].plot(R["A_mice"]["cross_split_corrected"], y[0], "D", mfc="white", mec=INK2, ms=4)
    xmax = 0.12
    for k, (key, _, col) in enumerate(conds, start=1):
        v = A2[key]["slope_w_r"]
        if v["mean"] > xmax:  # off-scale: decision noise only
            ax[2].annotate(f"{v['mean']:+.2f}", xy=(xmax, y[k]), xytext=(xmax - 0.07, y[k]), color=col,
                           fontsize=6.5, va="center", arrowprops=dict(arrowstyle="->", color=col, lw=1))
            continue
        ax[2].errorbar(v["mean"], y[k], xerr=[[v["mean"] - v["range"][0]], [v["range"][1] - v["mean"]]],
                       fmt="o", color=col, ms=4, capsize=2)
    ax[2].axvline(0, color=AXIS, lw=0.8)
    ax[2].set_yticks(y, labs, fontsize=6.5)
    ax[2].set_xlim(-0.2, xmax)
    ax[2].set_ylim(-0.6, len(labs) - 0.4)
    ax[2].set(xlabel="log–log slope of $w_r$ on sensitivity", title="Slopes")
    ax[2].grid(axis="y", visible=False)
    panel(ax[2], "C")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, out, "figS3_ideal_observer")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures")
    ap.add_argument("--only", default="", help="build a single figure: fig5 or figS3")
    args = ap.parse_args()
    root, out = HERE.parent, Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.only == "figS3":
        figS3(root, out)
        return
    if args.only == "fig5":
        fig5(root, out, f13.load(root)[1])
        return
    meta, wt, F, CV, REC = f13.load(root)
    f24.fig1(root, out, meta, wt, F, CV, REC)
    f20.fig2(root, out, wt, F)
    fig3(root, out, wt, F)
    f24.fig4(root, out, wt)
    fig5(root, out, wt)
    f24.fig6(root, out, wt, F)
    R13 = pd.read_csv(root / "results/step13/winlose_recovery/recovery.csv")
    f13.supp(root, out, pd.concat([REC[REC.gen != "win+lose"], R13], ignore_index=True))
    f24.figS2(root, out, meta)
    figS3(root, out)
    print("saved:", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()

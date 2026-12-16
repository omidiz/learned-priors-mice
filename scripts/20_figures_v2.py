"""Revised figures (after the internal review): Figs 1-7 + S1, from results/ only.

Changes from 13_figures.py: winning-model parameters as primary measures, noise
ceiling, perseveration/sensitivity controls (new Fig 3), experience-matched genotype
comparison with CIs (Fig 4), two nulls and movement-residualised decoding (Fig 5),
coupling with stronger base model and movement controls (Fig 6), decomposition of
neural reliability (Fig 7). Win+lose recovery is omitted from S1 (simulation bug,
fixed later; see results_log).

    python scripts/20_figures_v2.py --out figures_v2
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("fig13", HERE / "13_figures.py")
f13 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f13)
plt, C, INK, INK2, AXIS, SEQ = f13.plt, f13.C, f13.INK, f13.INK2, f13.AXIS, f13.SEQ
panel, save, scatter_r, identity = f13.panel, f13.save, f13.scatter_r, f13.identity
sys.path.insert(0, str(HERE.parent / "src"))
from priorspeed.stats import read_all  # noqa: E402

LAB = {"w_r": "win weight (win+lose)", "alpha_r": "win rate α (win+lose)", "w_a": "choice weight",
       "alpha_a": "choice rate α", "w_b": "Bayes weight", "h": "Bayes hazard h"}


def jload(p):
    return json.loads(Path(p).read_text())


def halves(F, model, col, log=False):
    p = F[F.model == model].pivot_table(index="subject", columns="subset", values=col)[["h1", "h2"]].dropna()
    return np.log10(p) if log else p


# ---------------------------------------------------------------- Fig 2: traits + noise ceiling
def fig2(root, out, wt, F):
    W = F[F.subject.isin(wt)]
    fig, ax = plt.subplots(1, 4, figsize=(11.5, 2.9), gridspec_kw={"width_ratios": [1, 1, 1.35, 1]})
    for i, (col, lg) in enumerate((("w_r", False), ("alpha_r", True))):
        p = halves(W, "win+lose", col, lg)
        d = scatter_r(ax[i], p.h1, p.h2, color=C[i])
        identity(ax[i], d)
        ax[i].set(xlabel="odd sessions", ylabel="even sessions",
                  title=LAB[col].split(" (")[0] + (" (log10)" if lg else ""))
        panel(ax[i], "AB"[i])
    nc = pd.read_csv(root / "results/step09/summary/noise_ceiling_all_sessions.csv")
    keep = [("win+lose", "w_r"), ("action", "w_a"), ("bayes", "w_b"), ("win+lose", "alpha_r"),
            ("action", "alpha_a"), ("bayes", "h")]
    nc = nc.set_index(["model", "param"]).loc[keep].reset_index()
    y = np.arange(len(nc))[::-1]
    ax[2].hlines(y, nc.observed_sb, nc.ceiling_sb, color=AXIS, lw=2)
    ax[2].scatter(nc.observed_sb, y, color=C[0], s=24, zorder=3, label="observed")
    ax[2].scatter(nc.ceiling_sb, y, color=INK, marker="|", s=120, zorder=3, label="noise ceiling (stable trait)")
    for yy, r in zip(y, nc.ratio_obs_over_ceiling):
        ax[2].text(1.0, yy, f"{r:.2f}", va="center", fontsize=6, color=INK2)
    ax[2].text(1.0, len(nc) - 0.45, "obs/ceil", fontsize=6, color=INK2)
    ax[2].set_ylim(-0.6, len(nc) + 0.55)
    ax[2].set_yticks(y, [LAB[p] for _, p in keep], fontsize=7)
    ax[2].axhline(2.5, color=AXIS, lw=0.6)
    ax[2].set(xlabel="split-half reliability (Spearman–Brown)", xlim=(0.3, 1.08),
              title="Speeds are harder to measure")
    ax[2].legend(loc="upper left", fontsize=6)
    panel(ax[2], "C")
    rob = jload(root / "results/step07/summary_robustness.json")["B_continuum_wt_excluding_bounds"]
    a = W[(W.subset == "all") & (W.model == "win+lose")]
    bins = np.linspace(-4, 4, 33)
    for j, (col, lg) in enumerate((("w_r", False), ("alpha_r", True))):
        v = np.log10(a[col]) if lg else a[col]
        z = (v - v.mean()) / v.std()
        ax[3].hist(z, bins=bins, color=C[j], alpha=0.55, label=f"{LAB[col].split(' (')[0]} (dip p = {rob[col]['dip_boot_p']:.2f})")
    ax[3].set_ylim(0, ax[3].get_ylim()[1] * 1.35)  # room for the legend above the bars
    ax[3].set(xlabel="parameter (z across mice)", ylabel="mice", title="A continuum")
    ax[3].legend(loc="upper left", fontsize=6)
    panel(ax[3], "D")
    fig.tight_layout()
    save(fig, out, "fig2_traits_ceiling")


# ---------------------------------------------------------------- Fig 3: what the trait is (and is not)
def fig3(root, out, wt, F):
    R = jload(root / "results/step09/summary/summary_revision.json")
    REV = read_all([root / "results/step09/all"], "revision_fits")
    COV = read_all([root / "results/step09/all"], "revision_cov")
    W = F[(F.subset == "all") & F.subject.isin(wt)]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.0), gridspec_kw={"width_ratios": [1, 1, 1.3]})
    unb = REV[(REV.kind == "unbiased") & (REV.subset == "all")].set_index("subject").w_a
    wb = W[W.model == "bayes"].set_index("subject").w_b
    scatter_r(ax[0], unb.reindex(wb.index), wb, color=C[0])
    ax[0].set(xlabel="perseveration weight\n(unbiased trials, no hidden block)", ylabel="Bayes prior weight",
              title="Not perseveration")
    panel(ax[0], "A")
    sens = COV[COV.subset == "all"].set_index("subject").sensitivity
    wr = W[W.model == "win+lose"].set_index("subject").w_r
    scatter_r(ax[1], sens.reindex(wr.index), wr, color=C[1])
    ax[1].set(xlabel="sensory sensitivity\n(accuracy at 6.25–12.5% contrast)", ylabel="prior weight (win+lose, w_r)",
              title="Weaker senses, stronger prior")
    panel(ax[1], "B")
    labs = [("w_b (bayes)", "Bayes w"), ("w_r (win+lose)", "win w"), ("w_b (bayes+action)", "Bayes+choice w"),
            ("w_a (action)", "choice w")]
    x = np.arange(len(labs))
    vals = [[R["B_unbiased_trials"][k]["split_half"]["spearman_brown"] for k, _ in labs],
            [R["B_unbiased_trials"][k]["split_half_controlling_unbiased_perseveration"]["spearman_brown"] for k, _ in labs],
            [R["C_covariates"][k]["split_half_controlling_all_covariates"]["spearman_brown"] for k, _ in labs]]
    names = ["raw", "− perseveration", "− sensitivity, lapse, RT,\n  engagement, sex, age, n"]
    for i, v in enumerate(vals):
        ax[2].bar(x + (i - 1) * 0.26, v, width=0.24, color=[C[0], C[2], C[1]][i], label=names[i])
    ax[2].set_xticks(x, [b for _, b in labs], fontsize=7)
    ax[2].set(ylabel="split-half reliability", ylim=(0, 1.25), title="A trait beyond these factors")
    ax[2].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax[2].legend(fontsize=6, loc="upper center", ncol=3)
    ax[2].grid(axis="x", visible=False)
    panel(ax[2], "C")
    fig.tight_layout()
    save(fig, out, "fig3_trait_controls")


# ---------------------------------------------------------------- Fig 4: genotype, experience-matched
def fig4(root, out, meta):
    E = pd.read_csv(root / "results/step10/genotype_effects.csv")
    S = jload(root / "results/step10/summary_genotype.json")
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.0), gridspec_kw={"width_ratios": [1, 1.6, 0.9]})
    D = pd.read_csv(root / "results/step10/genotype_windows.csv")
    order = ["asd_project_wt", "Fmr1", "Cntnap2", "Shank3"]
    for i, g in enumerate(order):
        v = D[(D.group == g) & (D.window == "first4")].experience_mean
        ax[0].scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-.2, .2, len(v)), v, s=6,
                      color=C[i + 1 if i else 1], alpha=.7, lw=0)
        ax[0].plot([i - .3, i + .3], [v.median()] * 2, color=INK, lw=2)  # median, as in the text
    ax[0].set_xticks(range(4), ["controls", "Fmr1", "Cntnap2", "Shank3B"], rotation=20)
    ax[0].set(ylabel="prior sessions (experience)", title="First 4 biased sessions:\nexperience matched")
    panel(ax[0], "A")
    feats = [("bias_shift_zero", "bias shift at 0%"), ("action:alpha_a", "choice α"), ("action:w_a", "choice w"),
             ("win+lose:w_r", "win w"), ("bayes:w_b", "Bayes w")]
    lines = ["Fmr1", "Cntnap2", "Shank3"]
    e = E[E.window == "first4"]
    for j, ln in enumerate(lines):
        for k, (f, _) in enumerate(feats):
            r = e[(e.line == ln) & (e.feature == f)]
            if r.empty or pd.isna(r.g.iloc[0]):
                continue
            ci = json.loads(r.ci.iloc[0]) if isinstance(r.ci.iloc[0], str) else r.ci.iloc[0]
            yy = k + (j - 1) * 0.22
            ax[1].plot(ci, [yy, yy], color=C[j + 2], lw=1.2)
            ax[1].scatter(r.g, yy, color=C[j + 2], s=16, label=(ln.replace("Shank3", "Shank3B")) if k == 0 else None, zorder=3)
    ax[1].axvline(0, color=AXIS, lw=0.8)
    ax[1].set_yticks(range(len(feats)), [b for _, b in feats])
    ax[1].set(xlabel="Hedges' g vs same-lab controls (95% CI)", title="No effect survives FDR (128 tests)")
    ax[1].legend(fontsize=6, loc="lower right")
    panel(ax[1], "B")
    wins = ["first4", "mid4", "rand4", "last4"]
    au = [S[f"auc_{w}"] for w in wins]
    ax[2].errorbar(range(4), [a["auc"] for a in au], yerr=[[a["auc"] - a["ci"][0] for a in au],
                                                           [a["ci"][1] - a["auc"] for a in au]],
                   fmt="o", color=C[0], capsize=3)
    ax[2].axhline(0.5, color=INK2, ls="--", lw=0.8)
    ax[2].set_xticks(range(4), ["1–4", "5–8", "random", "last 4"], fontsize=7)
    ax[2].set(ylabel="CV AUC, mutants vs controls", ylim=(0.2, 0.9), title="Classifier")
    panel(ax[2], "C")
    fig.tight_layout()
    save(fig, out, "fig4_genotype_matched")


# ---------------------------------------------------------------- Fig 5: brain-wide encoding, two nulls, movement
def fig5(root, out, wt):
    M = pd.read_csv(root / "results/step12/neural_metrics.csv")
    M = M[M.subject.isin(wt)]
    A = M[M.level == "all"]
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.2), gridspec_kw={"width_ratios": [1, 1.5, 1.2]})
    mm = A.groupby("subject")[["z_prior", "z_prior_perm", "z_prior_moveres"]].mean()
    lab = ["model-simulated\nnull", "session-\npermutation null", "model null,\nmovements removed"]
    for i, c in enumerate(mm.columns):
        v = mm[c].dropna()
        ax[0].scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-.2, .2, len(v)), v.clip(-3, 8), s=5,
                      color=C[i], alpha=.5, lw=0)
        p = stats.ttest_1samp(v, 0, alternative="greater").pvalue
        ax[0].errorbar(i, v.mean(), yerr=1.96 * v.std() / np.sqrt(len(v)), fmt="o", color=INK, capsize=3)
        ax[0].text(i, 8.3, f"p={p:.0e}", ha="center", fontsize=6)
    ax[0].axhline(0, color=AXIS, lw=0.8)
    ax[0].set_xticks(range(3), lab, fontsize=6)
    ax[0].set(ylabel="prior decoding z (per mouse)", title="All units", ylim=(-3, 9))
    panel(ax[0], "A")
    R = pd.read_csv(root / "results/step12/summary_neural/regions_mouse_level_cosmos.csv").set_index("region")
    Cm = M[M.level == "cosmos"].groupby(["region", "subject"]).z_prior_moveres.mean().groupby("region").mean()
    reg = R.sort_values("mean_z_model_null", ascending=False).index
    x = np.arange(len(reg))
    for i, (vals, sig, nm) in enumerate([(R.loc[reg, "mean_z_model_null"], R.loc[reg, "q_model_null"] < .05, lab[0]),
                                         (R.loc[reg, "mean_z_perm_null"], R.loc[reg, "q_perm_null"] < .05, lab[1]),
                                         (Cm.reindex(reg), None, lab[2])]):
        ax[1].bar(x + (i - 1) * 0.27, vals, width=0.25, color=C[i], label=nm.replace("\n", " "))
        if sig is not None:
            for xx, s_, v in zip(x, sig, vals):
                if s_:
                    ax[1].text(xx + (i - 1) * 0.27, v + 0.03, "*", ha="center", fontsize=8)
    ax[1].set_xticks(x, reg, rotation=40, ha="right", fontsize=7)
    ax[1].set(ylabel="mean z per mouse", title="Brain divisions (* FDR q < 0.05)")
    ax[1].legend(fontsize=6)
    ax[1].grid(axis="x", visible=False)
    panel(ax[1], "B")
    B = pd.read_csv(root / "results/step12/summary_neural/regions_mouse_level_beryl.csv")
    ns = [(B.q_model_null < .05).sum(), (B.q_perm_null < .05).sum()]
    ax[2].bar([0, 1], ns, color=[C[0], C[1]], width=0.6)
    for i, v in enumerate(ns):
        ax[2].text(i, v + 0.4, str(v), ha="center", fontsize=8)
    ax[2].set_xticks([0, 1], ["model null", "permutation null"])
    ax[2].set(ylabel=f"significant regions of {len(B)}", title="Regional maps depend on the null")
    ax[2].grid(axis="x", visible=False)
    panel(ax[2], "C")
    fig.tight_layout()
    save(fig, out, "fig5_encoding_nulls_movement")


# ---------------------------------------------------------------- Fig 6: coupling with controls
def fig6(root, out, wt):
    M = pd.read_csv(root / "results/step12/neural_metrics.csv")
    M = M[M.subject.isin(wt)]
    A = M[M.level == "all"]
    D = A[A.p_prior < 0.05]
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.0))
    cats = ["wz_zero", "wz_low6", "wz_high"]
    for i, (sfx, nm) in enumerate((("", "behavioural base (lags 1–3, win/lose, fold-wise α)"),
                                   ("_move", "+ movements in choice model"),
                                   ("_moveres", "+ movements removed from neurons"))):
        mm = D.groupby("subject")[[c + sfx for c in cats]].mean()
        ax[0].errorbar(np.arange(3) + (i - 1) * 0.17, mm.mean(), yerr=1.96 * mm.std() / np.sqrt(len(mm)), fmt="o",
                       color=C[i], capsize=3, ms=4, label=nm)
    ax[0].axhline(0, color=AXIS, lw=0.8)
    ax[0].set_xticks(range(3), ["0%", "6.25%", ">6.25%"])
    ax[0].set(ylabel="Wald z per mouse (±95% CI)", title=f"Prior-decodable sessions ({D.subject.nunique()} mice)")
    ax[0].legend(fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, frameon=False)
    panel(ax[0], "A")
    for i, (sfx, nm) in enumerate((("", "base"), ("_moveres", "movements removed"))):
        dp = D.groupby("subject")[["dP_zero" + sfx, "dP_low6" + sfx, "dP_high" + sfx]].mean() * 100
        ax[1].errorbar(np.arange(3) + (i - .5) * 0.2, dp.mean(), yerr=1.96 * dp.std() / np.sqrt(len(dp)), fmt="o",
                       color=[C[0], C[2]][i], capsize=3, label=nm)
    ax[1].axhline(0, color=AXIS, lw=0.8)
    ax[1].set_xticks(range(3), ["0%", "6.25%", ">6.25%"])
    ax[1].set(ylabel="Δ P(choice) per SD of neural prior (%)", title="Effect size")
    ax[1].legend(fontsize=6)
    panel(ax[1], "B")
    g = jload(root / "results/step12/summary_neural/summary_neural_revision.json")["3_coupling_strong_base"][
        "by_region_group_beryl"]
    ks = ["motor", "sensory", "associative"]
    ax[2].bar(range(3), [g[k]["mean"] for k in ks], color=[C[0], C[1], C[2]], width=0.6)
    ax[2].axhline(0, color=AXIS, lw=0.8)
    names = ["motor / striatal", "sensory", "associative /\nhippocampal"]
    ax[2].set_xticks(range(3), [f"{n}\np = {g[k]['p']:.2g}" for n, k in zip(names, ks)], fontsize=7)
    ax[2].set(ylabel="Wald z per mouse", title="Not driven by motor regions")
    ax[2].grid(axis="x", visible=False)
    panel(ax[2], "C")
    fig.tight_layout()
    save(fig, out, "fig6_coupling_controls")


# ---------------------------------------------------------------- Fig 7: reliability decomposition
def fig7(root, out, wt, F):
    R = jload(root / "results/step12/summary_neural/summary_neural_revision.json")["1_reliability"]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.0))
    keys = [("a_within_session_all_units", "same session,\nsame neurons"),
            ("b_between_sessions_same_beryl_region_resid", "other session,\nsame region"),
            ("b_between_sessions_same_cosmos_region_resid", "other session,\nsame division"),
            ("c_between_sessions_all_units", "other session,\nall units")]
    r = [R[k]["r"] for k, _ in keys]
    lo = [R[k]["r"] - R[k]["ci"][0] for k, _ in keys]
    hi = [R[k]["ci"][1] - R[k]["r"] for k, _ in keys]
    ax[0].bar(range(4), r, yerr=[lo, hi], color=C[1], capsize=3, width=0.6)
    ax[0].axhline(0, color=AXIS, lw=0.8)
    ax[0].set_xticks(range(4), [b for _, b in keys], fontsize=6)
    ax[0].set(ylabel="Spearman ρ (95% CI)", title="Neural prior encoding: reliability", ylim=(-0.25, 0.75))
    panel(ax[0], "A")
    M = pd.read_csv(root / "results/step12/neural_metrics.csv")
    bwm = set(M.subject) & wt
    p = halves(F[F.subject.isin(bwm)], "bayes", "w_b")
    d = scatter_r(ax[1], p.h1, p.h2, color=C[0])
    identity(ax[1], d)
    ax[1].set(xlabel="prior weight, odd sessions", ylabel="even sessions", title="Behaviour (same mice)")
    panel(ax[1], "B")
    rb = 2 * stats.spearmanr(p.h1, p.h2)[0] / (1 + stats.spearmanr(p.h1, p.h2)[0])
    rn = np.linspace(0, 1, 101)
    for i, rt in enumerate([1.0, 0.5, 0.3]):
        ax[2].plot(rn, rt * np.sqrt(rb * rn), color=SEQ[6 - 2 * i], label=f"true ρ = {rt}")
    ws = R["a_within_session_all_units"]["spearman_brown"]
    ax[2].axvline(ws, color=C[1], lw=1, ls="--")
    ax[2].text(ws + 0.02, 0.9, "within-session\nreliability\n(upper bound)", fontsize=6, color=INK2)
    ax[2].axhline(0.23, color=INK2, ls=":", lw=0.8)
    ax[2].text(0.98, 0.25, "detectable (n=145, 80% power)", ha="right", fontsize=6, color=INK2)
    ax[2].set(xlabel="neural reliability", ylabel="max. observable between-mouse ρ", xlim=(0, 1), ylim=(0, 1),
              title="Why individual links are untestable")
    ax[2].legend(fontsize=6, loc="center right")
    panel(ax[2], "C")
    fig.tight_layout()
    save(fig, out, "fig7_reliability_decomposition")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures_v2")
    args = ap.parse_args()
    root, out = HERE.parent, Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta, wt, F, CV, REC = f13.load(root)
    f13.fig1(root, out, meta, wt, F, CV, REC)
    fig2(root, out, wt, F)
    fig3(root, out, wt, F)
    fig4(root, out, meta)
    fig5(root, out, wt)
    fig6(root, out, wt)
    fig7(root, out, wt, F)
    f13.supp(root, out, REC[REC.gen != "win+lose"])
    print("saved:", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()

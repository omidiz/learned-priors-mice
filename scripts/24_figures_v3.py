"""Figures v3 (after the round-2 review). Main: Figs 1-6; supplementary: S1 (recovery), S2 (genotype).

Consistency rules: the primary behavioural model is win+lose everywhere in the main
figures; all tests are two-sided mouse-level t-tests unless stated; FDR (BH) within a test.

    python scripts/24_figures_v3.py --out figures_v3
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


f13 = _load("fig13", "13_figures.py")
f20 = _load("fig20", "20_figures_v2.py")
plt, C, INK, INK2, AXIS, SEQ = f13.plt, f13.C, f13.INK, f13.INK2, f13.AXIS, f13.SEQ
panel, save, scatter_r, identity = f13.panel, f13.save, f13.scatter_r, f13.identity


def jload(p):
    return json.loads(Path(p).read_text())


def bh(p):
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    order = np.argsort(p[ok])
    qq = np.empty(ok.sum())
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, 1))):
        prev = min(prev, p[ok][i] * ok.sum() / rank)
        qq[i] = prev
    q[ok] = qq
    return q


def fmt_p(p):
    """p-values for figure labels, as in the text: scientific below 0.001, one significant
    digit below 0.01, otherwise two significant digits."""
    if not np.isfinite(p):
        return "p = n/a"
    if p < 0.001:
        m, e = f"{p:.0e}".split("e")
        return f"p = {m}×10$^{{{int(e)}}}$"
    return f"p = {p:.1g}" if p < 0.01 else f"p = {p:.2g}"


def mouse_mean_test(g, col):
    mm = g.groupby("subject")[col].mean().dropna()
    if len(mm) < 5:
        return mm, np.nan
    return mm, stats.ttest_1samp(mm, 0).pvalue


# ---------------------------------------------------------------- Fig 1 (panel D: win+lose recovery, fixed code)
def fig1(root, out, meta, wt, F, CV, REC):
    R13 = pd.read_csv(root / "results/step13/winlose_recovery/recovery.csv")
    g = R13[(R13.subset == "all") & (R13.model == "win+lose")]
    fig, ax = plt.subplots(1, 4, figsize=(11, 2.8), gridspec_kw={"width_ratios": [1.1, 1.4, 1, 1]})
    _fig1_abc(root, ax, wt, F, CV)
    for col, lab, color, lg in [("alpha_r", "win rate α", C[0], True), ("w_r", "win weight", C[1], False)]:
        d = g[[f"true_{col}", col]].dropna()
        tx = np.log10(d.iloc[:, 0]) if lg else d.iloc[:, 0]
        fx = np.log10(d.iloc[:, 1]) if lg else d.iloc[:, 1]
        rho = stats.spearmanr(tx, fx)[0]
        ax[3].scatter((tx - tx.mean()) / tx.std(), (fx - tx.mean()) / tx.std(), s=7, color=color, alpha=0.6,
                      lw=0.2, edgecolors="white", label=f"{lab} (ρ = {rho:.2f})")
    ax[3].plot([-3, 3], [-3, 3], color=AXIS, lw=0.8, ls="--", zorder=0)
    ax[3].set(xlabel="true (z)", ylabel="recovered (z)", title="win+lose is recoverable", xlim=(-3.5, 3.5),
              ylim=(-3.5, 3.5))
    ax[3].legend(loc="lower right", fontsize=6)
    panel(ax[3], "D")
    fig.tight_layout()
    save(fig, out, "fig1_models")


def _fig1_abc(root, ax, wt, F, CV):
    sc = pd.read_csv(root / "results/step02/switch_curves.csv")
    sc = sc[sc.subject.isin(wt)]
    g = sc.groupby("t").apply(lambda x: pd.Series({"m": np.average(x.p_new.fillna(0), weights=x.n),
                                                   "se": x.p_new.std() / np.sqrt(x.p_new.count())}),
                              include_groups=False)
    ax[0].fill_between(g.index, g.m - g.se, g.m + g.se, color=C[0], alpha=0.2, lw=0)
    ax[0].plot(g.index, g.m, color=C[0])
    ax[0].axhline(0.5, color=AXIS, lw=0.8)
    ax[0].set(xlabel="trials after uncued block switch", ylabel="P(choice = new block side)\nlow-contrast trials",
              title="Mice track the hidden block")
    panel(ax[0], "A")
    cv = CV[CV.subject.isin(wt)].pivot(index="subject", columns="model", values="cv_nll")
    ntest = CV[CV.subject.isin(wt)].groupby("subject").n_test.first()
    d = cv.sub(cv["action"], axis=0).div(ntest, axis=0) * 1000
    order = ["stim", "bayes", "action", "bayes+action", "stim+action", "win+lose"]
    for i, m in enumerate(order):
        v = d[m].dropna().clip(-40, 60)
        ax[1].scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-.18, .18, len(v)), v,
                      s=4, color=C[0] if "+" in m else INK2, alpha=0.35, lw=0)
        ax[1].plot([i - .28, i + .28], [d[m].median()] * 2, color=INK, lw=2)
    ax[1].axhline(0, color=AXIS, lw=0.8)
    ax[1].set_xticks(range(len(order)), [f13.MODEL_LABEL[m] for m in order], rotation=30, ha="right")
    ax[1].set(ylabel="CV NLL − choice model\n(milli-nats / trial)", title="Hybrid models predict best",
              ylim=(-45, 68))
    ax[1].text(0.5, 64, "values > 60 shown at 60", fontsize=6, color=INK2, ha="center")
    panel(ax[1], "B")
    best = cv.idxmin(axis=1).value_counts(normalize=True).reindex(order).fillna(0)
    ax[2].barh([f13.MODEL_LABEL[m] for m in order], best.values * 100, color=C[0], height=0.6)
    for i, v in enumerate(best.values * 100):
        ax[2].text(v + 1, i, f"{v:.0f}%", va="center", fontsize=7, color=INK2)
    ax[2].set(xlabel="% of mice (best CV model)", title="No single winner", xlim=(0, 50))
    ax[2].grid(axis="y", visible=False)
    panel(ax[2], "C")


# ---------------------------------------------------------------- Fig 3: trait controls (win+lose throughout)
def fig3(root, out, wt, F):
    R9 = jload(root / "results/step09/summary/summary_revision.json")
    S = pd.read_csv(root / "results/step13/sensitivity/sensitivity_measures.csv").set_index("subject")
    R13 = jload(root / "results/step13/sensitivity/summary_sensitivity.json")
    fig, ax = plt.subplots(1, 4, figsize=(12.5, 3.0), gridspec_kw={"width_ratios": [1, 1, 1.25, 1.15]})
    scatter_r(ax[0], S.perseveration, S.w_r, color=C[0])
    ax[0].set(xlabel="perseveration weight\n(unbiased trials, no hidden block)", ylabel="prior weight w_r (win+lose)",
              title="Not perseveration")
    panel(ax[0], "A")
    scatter_r(ax[1], S.balanced_acc, S.w_r, color=C[1])
    ax[1].set(xlabel="sensory sensitivity\n(balanced accuracy, 6.25–12.5%)", ylabel="prior weight w_r",
              title="Weaker senses, stronger prior")
    panel(ax[1], "B")
    keys = [("acc_mid", "accuracy"), ("balanced_acc", "balanced\naccuracy"), ("slope", "psychometric\nslope"),
            ("slope_unbiased", "slope,\nunbiased trials")]
    x = np.arange(len(keys))
    for i, (cond, lab) in enumerate((("raw", "raw"), ("partial_lapse_perseveration", "− lapse, perseveration"))):
        v = [R13[k][cond]["rho"] for k, _ in keys]
        ax[2].bar(x + (i - .5) * 0.36, v, width=0.34, color=[C[1], C[3]][i], label=lab)
    ax[2].axhline(0, color=AXIS, lw=0.8)
    ax[2].set_xticks(x, [b for _, b in keys], fontsize=6.5)
    ax[2].set(ylabel="Spearman ρ with prior weight w_r", title="Robust to the sensitivity measure", ylim=(-0.6, 0.05))
    ax[2].legend(fontsize=6, loc="lower left")
    ax[2].grid(axis="x", visible=False)
    panel(ax[2], "C")
    labs = [("w_r (win+lose)", "win w"), ("w_a (action)", "choice w"), ("w_b (bayes+action)", "Bayes+choice w"),
            ("w_b (bayes)", "Bayes w")]
    x = np.arange(len(labs))
    vals = [[R9["B_unbiased_trials"][k]["split_half"]["spearman_brown"] for k, _ in labs],
            [R9["B_unbiased_trials"][k]["split_half_controlling_unbiased_perseveration"]["spearman_brown"] for k, _ in labs],
            [R9["C_covariates"][k]["split_half_controlling_all_covariates"]["spearman_brown"] for k, _ in labs]]
    for i, v in enumerate(vals):
        ax[3].bar(x + (i - 1) * 0.26, v, width=0.24, color=[C[0], C[2], C[1]][i],
                  label=["raw", "− perseveration", "− all covariates"][i])
    ax[3].set_xticks(x, [b for _, b in labs], fontsize=6.5)
    ax[3].set(ylabel="split-half reliability", ylim=(0, 1.2), title="A trait beyond these factors")
    ax[3].set_yticks([0, .2, .4, .6, .8, 1])
    ax[3].legend(fontsize=6, loc="upper center", ncol=3)
    ax[3].grid(axis="x", visible=False)
    panel(ax[3], "D")
    fig.tight_layout()
    save(fig, out, "fig3_trait_sensitivity")


# ---------------------------------------------------------------- Fig 4: encoding, four tests, null calibration
TESTS = [("z_prior", "model null"), ("z_prior_perm", "permutation null"),
         ("z_prior_moveres", "model null,\nmovements removed"), ("z_prior_perm_moveres", "permutation null,\nmovements removed")]


def fig4(root, out, wt):
    M = pd.read_csv(root / "results/step13/neural_metrics.csv")
    M = M[M.subject.isin(wt)]
    A = M[M.level == "all"]
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.3), gridspec_kw={"width_ratios": [1.15, 1.6, 0.9]})
    for i, (c, lab) in enumerate(TESTS):
        mm, p = mouse_mean_test(A, c)
        ax[0].scatter(np.full(len(mm), i) + np.random.default_rng(i).uniform(-.2, .2, len(mm)), mm.clip(-3, 6),
                      s=4, color=C[i], alpha=.45, lw=0)
        ax[0].errorbar(i, mm.mean(), yerr=1.96 * mm.std() / np.sqrt(len(mm)), fmt="o", color=INK, capsize=3)
        ax[0].text(i, 6.3, fmt_p(p), ha="center", fontsize=7)
    ax[0].axhline(0, color=AXIS, lw=0.8)
    ax[0].set_xticks(range(4), [b.replace("movements removed", "movements\nremoved") for _, b in TESTS], fontsize=6.5)
    ax[0].set(ylabel="prior decoding z (per mouse)", title="All units", ylim=(-3, 7))
    panel(ax[0], "A")
    Cm = M[M.level == "cosmos"]
    regions = Cm.groupby("region").z_prior.mean().sort_values(ascending=False).index
    x = np.arange(len(regions))
    for i, (c, lab) in enumerate(TESTS):
        means, ps = [], []
        for r in regions:
            mm, p = mouse_mean_test(Cm[Cm.region == r], c)
            means.append(mm.mean())
            ps.append(p)
        q = bh(ps)
        ax[1].bar(x + (i - 1.5) * 0.2, means, width=0.19, color=C[i], label=lab.replace("\n", " "))
        for xx, qq, v in zip(x, q, means):
            if qq < 0.05:
                ax[1].text(xx + (i - 1.5) * 0.2, v + 0.03, "*", ha="center", fontsize=7)
    ax[1].axhline(0, color=AXIS, lw=0.8)
    ax[1].set_xticks(x, regions, rotation=40, ha="right", fontsize=7)
    ax[1].set(ylabel="mean z per mouse", title="Brain divisions (* FDR q < 0.05 within test)")
    ax[1].legend(fontsize=6.5, ncol=2)
    ax[1].grid(axis="x", visible=False)
    panel(ax[1], "B")
    keys = [("lf_true", "true\nprior"), ("lf_pseudo", "model-\nsimulated"), ("lf_perm", "other\nsessions")]
    v = [A[k].dropna() for k, _ in keys]
    ax[2].boxplot(v, showfliers=False, widths=0.5)
    ax[2].set_xticks(range(1, 4), [b for _, b in keys], fontsize=7)
    p1 = stats.wilcoxon(A.lf_true - A.lf_pseudo, nan_policy="omit").pvalue
    p2 = stats.wilcoxon(A.lf_true - A.lf_perm, nan_policy="omit").pvalue
    ax[2].set(ylabel="slow (>100 trials) power fraction", title="Null calibration")
    ax[2].text(0.5, 0.97, f"true vs model: {fmt_p(p1)}\ntrue vs other: {fmt_p(p2)}", transform=ax[2].transAxes,
               ha="center", va="top", fontsize=6)
    panel(ax[2], "C")
    fig.tight_layout()
    save(fig, out, "fig4_encoding_four_tests")


# ---------------------------------------------------------------- Fig 5: coupling vs misspecification
def fig5(root, out, wt):
    M = pd.read_csv(root / "results/step13/neural_metrics.csv")
    M = M[M.subject.isin(wt)]
    A = M[M.level == "all"]
    dec = A.p_prior < 0.05
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.2), gridspec_kw={"width_ratios": [1.1, 1.3, 1.3]})
    tab = pd.read_csv(root / "results/step13/summary/coupling_by_decoding_quintile.csv")
    if "z_prior.1" in tab:  # first column is the quintile index (also named z_prior)
        tab = tab.drop(columns="z_prior").rename(columns={"z_prior.1": "z_prior"})
    ax[0].plot(tab.z_prior, tab.wald, "o-", color=C[0], label="neural decoder")
    ax[0].plot(tab.z_prior, tab.synthetic, "s--", color=C[1], label="synthetic decoder\n(misspecification only)")
    ax[0].axhline(0, color=AXIS, lw=0.8)
    ax[0].set(xlabel="prior decoding z (quintile mean)", ylabel="coupling Wald z (session mean)",
              title="Not explained by model misspecification")
    ax[0].legend(fontsize=6)
    panel(ax[0], "A")
    sel = A.z_prior_h1 > 1.645
    items = [("wald_all", A[dec], "behavioural base"), ("z_vs_synnull", A[dec], "base minus\nsynthetic null"),
             ("wald_all_sat", A[dec], "saturated base"), ("wald_zero_sat", A[dec], "saturated, 0% only"),
             ("wald_all_h2", A[sel], "CV-selected,\n2nd half")]
    for i, (c, g, lab) in enumerate(items):
        mm, p = mouse_mean_test(g, c)
        ax[1].errorbar(i, mm.mean(), yerr=1.96 * mm.std() / np.sqrt(len(mm)), fmt="o", color=C[0], capsize=3)
        ax[1].text(i, mm.mean() + 1.96 * mm.std() / np.sqrt(len(mm)) + 0.05, f"p={p:.0e}\nn={len(mm)}",
                   ha="center", fontsize=5.5)
    ax[1].axhline(0, color=AXIS, lw=0.8)
    ax[1].set_xticks(range(len(items)), [b for _, _, b in items], fontsize=6, rotation=20)
    ax[1].set(ylabel="Wald z per mouse (±95% CI)", title="Prior-decodable sessions", ylim=(-0.2, 1.25))
    panel(ax[1], "B")
    decs = set(A[dec].eid)
    Cm = M[(M.level == "cosmos") & M.eid.isin(decs)]
    rows = []
    for r, g in Cm.groupby("region"):
        mm, p = mouse_mean_test(g, "z_vs_synnull")
        if len(mm) >= 10:
            rows.append((r, mm.mean(), 1.96 * mm.std() / np.sqrt(len(mm)), p, len(mm)))
    rows.sort(key=lambda t: -t[1])
    q = bh([t[3] for t in rows])
    for i, (r, m, e, p, n) in enumerate(rows):
        ax[2].bar(i, m, yerr=e, color=C[2] if q[i] < 0.05 else "#c2c2c2", capsize=2, width=0.6)
    ax[2].axhline(0, color=AXIS, lw=0.8)
    ax[2].set_xticks(range(len(rows)), [f"{t[0]}\n({t[4]})" for t in rows], fontsize=6)
    ax[2].set(ylabel="coupling − synthetic null (z)", title="By division (green: FDR q < 0.05; n mice)")
    ax[2].grid(axis="x", visible=False)
    panel(ax[2], "C")
    fig.tight_layout()
    save(fig, out, "fig5_coupling_misspecification")


# ---------------------------------------------------------------- Fig 6: reliability decomposition (win+lose)
def fig6(root, out, wt, F):
    R = jload(root / "results/step12/summary_neural/summary_neural_revision.json")["1_reliability"]
    r13 = jload(root / "results/step13/summary/summary_misspec.json")["F_within_session_raw_r2"]
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.0))
    keys = [("a_within_session_all_units", "same session,\nsame neurons (z)"),
            ("b_between_sessions_same_beryl_region_resid", "other session,\nsame region"),
            ("b_between_sessions_same_cosmos_region_resid", "other session,\nsame division"),
            ("c_between_sessions_all_units", "other session,\nall units")]
    r = [r13["r"]] + [R[k]["r"] for k, _ in keys]
    # 95% CI of the raw-R^2 split-half correlation (Fisher z; Spearman SE ~ 1.03/sqrt(n-3))
    zr, se = np.arctanh(r13["r"]), 1.03 / np.sqrt(r13["n"] - 3)
    lo = [r13["r"] - np.tanh(zr - 1.96 * se)] + [R[k]["r"] - R[k]["ci"][0] for k, _ in keys]
    hi = [np.tanh(zr + 1.96 * se) - r13["r"]] + [R[k]["ci"][1] - R[k]["r"] for k, _ in keys]
    labs = ["same session\n(raw R²)", "same session\n(z)", "other session,\nsame region",
            "other session,\nsame division", "other session,\nall units"]
    ax[0].bar(range(5), r, yerr=[lo, hi], color=[C[3]] + [C[1]] * 4, capsize=3, width=0.6)
    ax[0].axhline(0, color=AXIS, lw=0.8)
    ax[0].set_xticks(range(5), labs, fontsize=6)
    ax[0].set(ylabel="Spearman ρ (95% CI)", title="Neural prior encoding: reliability", ylim=(-0.25, 0.75))
    panel(ax[0], "A")
    M = pd.read_csv(root / "results/step13/neural_metrics.csv")
    bwm = set(M.subject) & wt
    p = f20.halves(F[F.subject.isin(bwm)], "win+lose", "w_r")
    d = scatter_r(ax[1], p.h1, p.h2, color=C[0])
    identity(ax[1], d)
    ax[1].set(xlabel="prior weight $w_r$, odd sessions", ylabel="even sessions", title="Behaviour (same mice)")
    panel(ax[1], "B")
    rr = stats.spearmanr(p.h1, p.h2)[0]
    rb = 2 * rr / (1 + rr)
    rn = np.linspace(0, 1, 101)
    for i, rt in enumerate([1.0, 0.5, 0.3]):
        ax[2].plot(rn, rt * np.sqrt(rb * rn), color=SEQ[6 - 2 * i], label=f"true ρ = {rt}")
    for v, lab in ((R["a_within_session_all_units"]["spearman_brown"], "z"), (r13["spearman_brown"], "raw R²")):
        ax[2].axvline(v, color=C[1], lw=1, ls="--")
        ax[2].text(v + 0.01, 0.93 if lab == "z" else 0.80, f"within-session\n({lab}, S-B)", fontsize=5.5, color=INK2)
    ax[2].axhline(0.23, color=INK2, ls=":", lw=0.8)
    ax[2].text(0.98, 0.25, "detectable (n=145, 80% power)", ha="right", fontsize=6, color=INK2)
    ax[2].set(xlabel="neural reliability (Spearman–Brown, full session)", ylabel="max. observable ρ",
              xlim=(0, 1), ylim=(0, 1), title="Why individual links are untestable")
    ax[2].legend(fontsize=6, loc="center right")
    panel(ax[2], "C")
    fig.tight_layout()
    save(fig, out, "fig6_reliability_decomposition")


# ---------------------------------------------------------------- S2: genotype (targeted Noel test highlighted)
def figS2(root, out, meta):
    f20.fig4(root, out, meta)
    src = out / "fig4_genotype_matched.png"
    for ext in ("png", "pdf"):
        f = out / f"fig4_genotype_matched.{ext}"
        if f.exists():
            f.rename(out / f"figS2_genotype.{ext}")
    return src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures_v3")
    args = ap.parse_args()
    root, out = HERE.parent, Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta, wt, F, CV, REC = f13.load(root)
    fig1(root, out, meta, wt, F, CV, REC)
    f20.fig2(root, out, wt, F)
    fig3(root, out, wt, F)
    fig4(root, out, wt)
    fig5(root, out, wt)
    fig6(root, out, wt, F)
    R13 = pd.read_csv(root / "results/step13/winlose_recovery/recovery.csv")
    f13.supp(root, out, pd.concat([REC[REC.gen != "win+lose"], R13], ignore_index=True))
    figS2(root, out, meta)
    print("saved:", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()

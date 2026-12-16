"""Step 08: publication figures (Figs 1-6 + supplementary) from the result files in the repo.

Everything is read from results/ (no downloads), so this runs anywhere in seconds.
Outputs PNG (300 dpi) and PDF to --out.

    python scripts/13_figures.py --out figures_v1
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

# ---------------------------------------------------------------- style
# categorical slots (validated: CVD-separated; lighter slots always carry text labels)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "lines.linewidth": 1.5, "legend.frameon": False, "figure.dpi": 100, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
MODEL_LABEL = {"none": "no prior", "stim": "stim", "action": "choice", "bayes": "Bayes",
               "stim+action": "stim+choice", "bayes+action": "Bayes+choice", "win+lose": "win+lose"}
PARAM_LABEL = {"w_a": "$w_a$", "alpha_a": r"$\alpha_a$", "w_b": "$w_b$", "h": "$h$", "w_r": "$w_r$",
               "alpha_r": r"$\alpha_r$", "w_s": "$w_s$", "alpha_s": r"$\alpha_s$"}
GROUP_LABEL = {"wt": "wild type", "asd_project_wt": "same-lab\ncontrols", "Fmr1": "Fmr1",
               "Cntnap2": "Cntnap2", "Shank3": "Shank3B"}
GROUPS = list(GROUP_LABEL)


def panel(ax, letter):
    ax.text(-0.16, 1.06, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")


def layout(mosaic, size):
    """Figure drawn at print width (6.5 in = text width), panels from a mosaic such as "AB;CD".

    Axes are returned in alphabetical order of their labels, so ax[0] is panel A."""
    fig, axd = plt.subplot_mosaic(mosaic, figsize=size)
    return fig, [axd[k] for k in sorted(axd)]


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def scatter_r(ax, x, y, color=C[0], label_r=True, s=10):
    d = pd.concat([x, y], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    ax.scatter(d.iloc[:, 0], d.iloc[:, 1], s=s, color=color, alpha=0.65, linewidths=0.4, edgecolors="white")
    if label_r and len(d) > 3:
        r, p = stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])
        ax.text(0.03, 0.97, f"ρ = {r:.2f}\nn = {len(d)}", transform=ax.transAxes, va="top", fontsize=7, color=INK)
    return d


def identity(ax, d):
    lo, hi = np.nanmin(d.to_numpy()), np.nanmax(d.to_numpy())
    ax.plot([lo, hi], [lo, hi], color=AXIS, lw=0.8, ls="--", zorder=0)


# ---------------------------------------------------------------- data
def load(root):
    meta = pd.read_csv(root / "results/step03/mouse_meta.csv").set_index("subject")
    wt = set(meta[meta.group == "wt"].index)
    F = read_all([root / "results/step02", root / "results/step03/winlose"], "model_fits") \
        .drop_duplicates(["subject", "subset", "model"])
    CV = read_all([root / "results/step02", root / "results/step03/winlose"], "model_cv") \
        .drop_duplicates(["subject", "model"])
    REC = read_all([root / "results/step02", root / "results/step03/winlose"], "recovery")
    return meta, wt, F, CV, REC


def pivot_param(F, model, col, subsets=("h1", "h2")):
    return F[(F.model == model) & F.subset.isin(subsets)].pivot(index="subject", columns="subset", values=col)


# ---------------------------------------------------------------- Fig 1: models
def fig1(root, out, meta, wt, F, CV, REC):
    fig, ax = plt.subplots(1, 4, figsize=(11, 2.8), gridspec_kw={"width_ratios": [1.1, 1.4, 1, 1]})
    # A: behaviour around block switches (wild type)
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
    # B: cross-validated model comparison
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
    ax[1].set_xticks(range(len(order)), [MODEL_LABEL[m] for m in order], rotation=30, ha="right")
    ax[1].set(ylabel="CV NLL − choice model\n(milli-nats / trial; lower = better)",
              title="Hybrid models predict best", ylim=(-45, 68))
    ax[1].text(0.5, 64, "values > 60 shown at 60", fontsize=6, color=INK2, ha="center")
    panel(ax[1], "B")
    # C: best model per mouse
    best = cv.idxmin(axis=1).value_counts(normalize=True).reindex(order).fillna(0)
    ax[2].barh([MODEL_LABEL[m] for m in order], best.values * 100, color=C[0], height=0.6)
    for i, v in enumerate(best.values * 100):
        ax[2].text(v + 1, i, f"{v:.0f}%", va="center", fontsize=7, color=INK2)
    ax[2].set(xlabel="% of mice (best CV model)", title="No single winner", xlim=(0, 50))
    ax[2].grid(axis="y", visible=False)
    panel(ax[2], "C")
    # D: parameter recovery
    r = REC[(REC.subset == "all") & (REC.model == REC.gen)]
    for col, gen, lab, color, lg in [("alpha_a", "action", "choice α", C[0], True),
                                     ("w_b", "bayes", "Bayes weight", C[1], False)]:
        x = r[r.model == gen][[f"true_{col}", col]].dropna()
        tx = np.log10(x.iloc[:, 0]) if lg else x.iloc[:, 0]
        fx = np.log10(x.iloc[:, 1]) if lg else x.iloc[:, 1]
        z = lambda v: (v - tx.mean()) / tx.std()  # noqa: E731
        rho = stats.spearmanr(tx, fx)[0]
        ax[3].scatter(z(tx), z(fx), s=9, color=color, alpha=0.7, lw=0.3, edgecolors="white",
                      label=f"{lab} (ρ = {rho:.2f})")
    ax[3].plot([-3, 3], [-3, 3], color=AXIS, lw=0.8, ls="--", zorder=0)
    ax[3].set(xlabel="true (z)", ylabel="recovered (z)", title="Parameters are recoverable")
    ax[3].legend(loc="lower right")
    panel(ax[3], "D")
    fig.tight_layout()
    save(fig, out, "fig1_models")


# ---------------------------------------------------------------- Fig 2: stable traits, continuum
def fig2(root, out, meta, wt, F):
    fig, ax = plt.subplots(1, 4, figsize=(11, 2.8))
    W = F[F.subject.isin(wt)]
    for i, (model, col, lab, lg) in enumerate([("bayes", "w_b", "prior weight (Bayes w)", False),
                                               ("action", "alpha_a", "updating speed (log10 choice α)", True)]):
        p = pivot_param(W, model, col).dropna()
        if lg:
            p = np.log10(p)
        d = scatter_r(ax[i], p.h1, p.h2, color=C[i])
        identity(ax[i], d)
        ax[i].set(xlabel="odd sessions", ylabel="even sessions", title=lab)
        panel(ax[i], "AB"[i])
    # C: reliability summary, all sessions vs last 4, leave-one-lab-out range
    L = pd.read_csv(root / "results/step07/reliability_leave_one_lab_out.csv").set_index("param")
    F4 = read_all([root / "results/step03/last4"], "model_fits")
    F4 = F4[F4.subject.isin(wt)]
    key4 = {"w_b": ("bayes", "w_b", False), "w_r": ("win+lose", "w_r", False), "w_a": ("action", "w_a", False),
            "w_s": ("stim", "w_s", False), "alpha_a": ("action", "alpha_a", True),
            "alpha_r": ("win+lose", "alpha_r", True), "h": ("bayes", "h", True)}
    order = ["w_b", "w_r", "w_a", "w_s", "alpha_a", "alpha_r", "h"]
    labels = ["Bayes w", "win w", "choice w", "stim w", "choice α", "win α", "Bayes h"]
    y = np.arange(len(order))[::-1]
    L = L.reindex(order)
    ax[2].hlines(y, L.sb_lolo_min, L.sb_lolo_max, color=C[0], lw=3, alpha=0.35)
    ax[2].scatter(L.sb_full, y, color=C[0], s=22, zorder=3, label="all sessions (bar: leave-one-lab-out)")
    v4 = []
    for k in order:
        m, c, lg = key4[k]
        p4 = pivot_param(F4, m, c).dropna()
        if lg:
            p4 = np.log10(p4)
        v4.append(split_half(p4, "h1", "h2").get("spearman_brown", np.nan))
    ax[2].scatter(v4, y, color=C[1], s=18, marker="D", zorder=3, label="last 4 sessions only (2 vs 2)")
    ax[2].axvspan(-0.1, 0.5, color=GRID, alpha=0.5, lw=0, zorder=0)
    ax[2].set_yticks(y, labels)
    ax[2].axhline(2.5, color=AXIS, lw=0.6)
    ax[2].text(0.02, 5.6, "how much", fontsize=7, color=INK2)
    ax[2].text(0.02, 1.6, "how fast", fontsize=7, color=INK2)
    ax[2].set(xlabel="split-half reliability (Spearman–Brown)", xlim=(0, 1), title="Weights are stabler than speeds")
    ax[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=6, ncol=1)
    panel(ax[2], "C")
    # D: continuum
    rob = json.loads((root / "results/step07/summary_robustness.json").read_text())["B_continuum_wt_excluding_bounds"]
    a = W[(W.subset == "all") & (W.model == "action")].alpha_a.dropna()
    b = W[(W.subset == "all") & (W.model == "bayes")].w_b.dropna()
    za, zb = (np.log10(a) - np.log10(a).mean()) / np.log10(a).std(), (b - b.mean()) / b.std()
    bins = np.linspace(-4, 4, 33)
    ax[3].hist(zb, bins=bins, color=C[0], alpha=0.55, label=f"Bayes w (dip p = {rob['w_b']['dip_boot_p']:.2f})")
    ax[3].hist(za, bins=bins, color=C[1], alpha=0.55, label=f"choice α (dip p = {rob['alpha_a']['dip_boot_p']:.2f})")
    ax[3].set(xlabel="parameter (z-scored across mice)", ylabel="mice", title="A continuum, not types")
    ax[3].legend(loc="upper left", fontsize=6)
    panel(ax[3], "D")
    fig.tight_layout()
    save(fig, out, "fig2_traits")


# ---------------------------------------------------------------- Fig 3: training amount vs genotype
def fig3(root, out, meta):
    fig, ax = plt.subplots(1, 4, figsize=(11, 2.8), gridspec_kw={"width_ratios": [1, 1.2, 1.2, 0.7]})
    info = read_all([root / "results/step02"], "mouse_info").drop_duplicates("subject").set_index("subject")
    grp = meta.group.where(meta.group != "asd_model", meta.asd_line)
    n = info.n_sessions_included.groupby(grp).apply(list)
    for i, g in enumerate(GROUPS):
        v = np.array(n.get(g, []))
        ax[0].scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-.2, .2, len(v)), v, s=5,
                      color=C[i], alpha=0.6, lw=0)
        ax[0].plot([i - .3, i + .3], [np.median(v)] * 2, color=INK, lw=2)
    ax[0].set_xticks(range(len(GROUPS)), [GROUP_LABEL[g] for g in GROUPS], rotation=30, ha="right")
    ax[0].set(ylabel="good sessions per mouse", title="Unequal training", yscale="log")
    panel(ax[0], "A")
    for j, (sfx, title) in enumerate([("", "All sessions"), ("_last4", "Last 4 sessions (matched)")]):
        X = pd.read_csv(root / f"results/step03/summary/mouse_features{sfx}.csv", index_col=0)
        f = "stim+action:w_s"
        for i, g in enumerate(GROUPS):
            v = X[X.grp == g][f].dropna()
            ax[1 + j].scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-.2, .2, len(v)), v, s=5,
                              color=C[i], alpha=0.6, lw=0)
            ax[1 + j].plot([i - .3, i + .3], [v.median()] * 2, color=INK, lw=2)
        ax[1 + j].axhline(0, color=AXIS, lw=0.8)
        ax[1 + j].set_xticks(range(len(GROUPS)), [GROUP_LABEL[g] for g in GROUPS], rotation=30, ha="right")
        ax[1 + j].set(ylabel="stimulus-history weight\n(stim + choice model)", title=title, ylim=(-4, 3))
        panel(ax[1 + j], "BC"[j])
    aucs = [json.loads((root / f"results/step03/summary/summary_groups{s}.json").read_text())
            ["asd_axis_cv_auc_mutants_vs_samelab_controls"] for s in ("", "_last4")]
    ax[3].bar([0, 1], aucs, color=[C[0], C[1]], width=0.6)
    for i, v in enumerate(aucs):
        ax[3].text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=7)
    ax[3].axhline(0.5, color=INK2, lw=0.8, ls="--")
    ax[3].text(1.45, 0.51, "chance", fontsize=6, color=INK2, ha="right")
    ax[3].set_xticks([0, 1], ["all\nsessions", "matched"])
    ax[3].set(ylabel="CV AUC: mutants vs\nsame-lab controls", ylim=(0, 1), title="Genotype effect")
    ax[3].grid(axis="x", visible=False)
    panel(ax[3], "D")
    fig.tight_layout()
    save(fig, out, "fig3_genotype_vs_training")


# ---------------------------------------------------------------- Fig 4: brain-wide prior encoding
def fig4(root, out):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1, 1, 1.6]})
    M = pd.read_csv(root / "results/step07/neural_metrics.csv")
    A = M[M.level == "all"]
    ax[0].hist(A.z_prior.clip(-4, 6), bins=40, color=C[0], density=True, alpha=0.75, label="sessions (all units)")
    xs = np.linspace(-4, 4, 200)
    ax[0].plot(xs, stats.norm.pdf(xs), color=INK2, lw=1, ls="--", label="null N(0,1)")
    ax[0].text(5.9, 0.12, "z > 6\nat 6", fontsize=6, color=INK2, ha="right")
    ax[0].set(xlabel="prior decoding z vs pseudo-sessions", ylabel="density",
              title=f"{(A.p_prior < .05).mean() * 100:.0f}% of sessions p < 0.05")
    ax[0].legend(loc="upper right")
    panel(ax[0], "A")
    c = pd.read_csv(root / "results/step06/region_prior_encoding_cosmos.csv").sort_values("p")
    lp = -np.log10(c.p.clip(lower=1e-30))
    ax[1].barh(c.region[::-1], lp[::-1], color=C[0], height=0.6)
    ax[1].axvline(-np.log10(0.05), color=INK2, lw=0.8, ls="--")
    ax[1].set(xlabel="−log10 p (Fisher over sessions)", title="All 10 brain divisions")
    ax[1].grid(axis="y", visible=False)
    panel(ax[1], "B")
    b = pd.read_csv(root / "results/step06/region_prior_encoding_beryl.csv").sort_values("p").head(40)
    sig = b.q < 0.05
    ax[2].bar(range(len(b)), -np.log10(b.p), color=np.where(sig, C[0], "#c2c2c2"), width=0.7)
    ax[2].set_xticks(range(len(b)), b.region, rotation=90, fontsize=6)
    ax[2].set(ylabel="−log10 p", title=f"Top 40 of {len(pd.read_csv(root / 'results/step06/region_prior_encoding_beryl.csv'))}"
              f" regions ({int(sig.sum())} in blue: FDR q < 0.05)")
    ax[2].grid(axis="x", visible=False)
    panel(ax[2], "C")
    fig.tight_layout()
    save(fig, out, "fig4_brainwide_prior")


# ---------------------------------------------------------------- Fig 5: trial-by-trial coupling
def fig5(root, out, wt):
    fig, ax = plt.subplots(1, 3, figsize=(11, 2.9))
    M = pd.read_csv(root / "results/step07/neural_metrics.csv")
    A = M[(M.level == "all") & M.subject.isin(wt)]
    z = A.wald_z_low.dropna()
    ax[0].hist(z.clip(-4, 5), bins=40, color=C[0], density=True, alpha=0.75, label=f"sessions (mean z = {z.mean():.2f})")
    xs = np.linspace(-4, 4, 200)
    ax[0].plot(xs, stats.norm.pdf(xs), color=INK2, lw=1, ls="--", label="null N(0,1)")
    ax[0].set(xlabel="Wald z: neural prior → choice\n(beyond behavioural model)", ylabel="density",
              title=f"Coupling (t-test p = {stats.ttest_1samp(z, 0).pvalue:.0e})")
    ax[0].legend(loc="upper right")
    panel(ax[0], "A")
    D = A[A.p_prior < 0.05]
    cats = ["wz_zero", "wz_low6", "wz_high"]
    for i, (sfx, lab) in enumerate([("", "all trials"), ("_noearly", "no early movements")]):
        mm = D.groupby("subject")[[c + sfx for c in cats]].mean()
        m, se = mm.mean(), mm.std() / np.sqrt(len(mm))
        ax[1].errorbar(np.arange(3) + (i - .5) * .2, m, yerr=1.96 * se, fmt="o", color=C[i], capsize=3, ms=5,
                       label=lab)
    ax[1].axhline(0, color=AXIS, lw=0.8)
    ax[1].set_xticks(range(3), ["0%", "6.25%", ">6.25%"])
    ax[1].set(xlabel="stimulus contrast", ylabel="mean Wald z (per mouse, ±95% CI)",
              title=f"Prior-decodable sessions ({D.subject.nunique()} mice)")
    ax[1].legend(loc="lower left")
    panel(ax[1], "B")
    q = pd.qcut(A.z_prior, 5, labels=False)
    g = A.groupby(q).agg(x=("z_prior", "median"), m=("wald_z_low", "mean"),
                         se=("wald_z_low", lambda v: v.std() / np.sqrt(v.count())))
    ax[2].errorbar(g.x, g.m, yerr=1.96 * g.se, fmt="o-", color=C[0], capsize=3, ms=5)
    ax[2].axhline(0, color=AXIS, lw=0.8)
    rho = stats.spearmanr(A.z_prior, A.wald_z_low, nan_policy="omit")[0]
    ax[2].set(xlabel="prior decoding strength (z, quintile median)", ylabel="mean coupling z (±95% CI)",
              title=f"Stronger encoding, stronger coupling (ρ = {rho:.2f})")
    panel(ax[2], "C")
    fig.tight_layout()
    save(fig, out, "fig5_trial_coupling")


# ---------------------------------------------------------------- Fig 6: reliability ceiling
def fig6(root, out, wt, F):
    fig, ax = plt.subplots(1, 4, figsize=(11, 2.8))
    M = pd.read_csv(root / "results/step07/neural_metrics.csv")
    M = M[M.subject.isin(wt)]
    A = M[M.level == "all"].copy()
    X = np.column_stack([np.ones(len(A)), np.log(A.n_units)])
    ok = np.isfinite(A.z_prior)
    beta = np.linalg.lstsq(X[ok], A.z_prior[ok], rcond=None)[0]
    A["zr"] = A.z_prior - X @ beta
    d = A.sort_values("date").groupby("subject").head(2)
    d = d.assign(k=d.groupby("subject").cumcount()).pivot(index="subject", columns="k", values="zr").dropna()
    scatter_r(ax[0], d[0], d[1], color=C[1])
    ax[0].set(xlabel="neural prior encoding, session 1", ylabel="session 2", title="Neural measure: not a trait")
    panel(ax[0], "A")
    bwm = set(A.subject)
    p = pivot_param(F[F.subject.isin(bwm)], "bayes", "w_b").dropna()
    dd = scatter_r(ax[1], p.h1, p.h2, color=C[0])
    identity(ax[1], dd)
    ax[1].set(xlabel="prior weight, odd sessions", ylabel="even sessions", title="Behaviour: a trait (same mice)")
    panel(ax[1], "B")
    beh = F[(F.subset == "all") & (F.model == "bayes")].set_index("subject").w_b
    mz = A.groupby("subject").zr.mean()
    scatter_r(ax[2], beh.reindex(mz.index), mz.clip(upper=5), color=INK2)
    ax[2].set(xlabel="behavioural prior weight (Bayes w)", ylabel="mean neural prior encoding (z, resid.)",
              title="Between mice: no detectable link", ylim=(-4, 5.5))
    if (mz > 5).any():
        ax[2].text(0.98, 0.03, f"{int((mz > 5).sum())} mouse > 5 shown at 5", transform=ax[2].transAxes,
                   ha="right", va="bottom", fontsize=6, color=INK2)
    panel(ax[2], "C")
    rob = json.loads((root / "results/step07/summary_robustness.json").read_text())["C_power"]
    rb = rob["behaviour_split_half_bwm"]["w_b"]["spearman_brown"]
    rn = np.linspace(0, 1, 101)
    for i, rt in enumerate([1.0, 0.5, 0.3]):
        ax[3].plot(rn, rt * np.sqrt(rb * rn), color=SEQ[6 - 2 * i], label=f"true ρ = {rt}")
    ax[3].axhline(rob["detectable_observed_rho_80pct"], color=INK2, ls="--", lw=0.8)
    ax[3].text(0.98, rob["detectable_observed_rho_80pct"] + 0.02, "detectable (80% power)", ha="right",
               fontsize=6, color=INK2)
    ci = rob["neural_test_retest"]["z_prior_res"]["ci"]
    ax[3].axvspan(max(ci[0], 0), ci[1], color=C[1], alpha=0.2, lw=0)
    ax[3].text(ci[1] + 0.02, 0.85, "measured\nneural\nreliability", fontsize=6, color=INK2)
    ax[3].set(xlabel="neural test–retest reliability", ylabel="max. observable ρ", xlim=(0, 1), ylim=(0, 1),
              title="Reliability ceiling")
    ax[3].legend(loc="center right", fontsize=6)
    panel(ax[3], "D")
    fig.tight_layout()
    save(fig, out, "fig6_reliability_ceiling")


# ---------------------------------------------------------------- supplementary
def supp(root, out, REC):
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 3.0))
    allr = REC[REC.subset == "all"]
    cvr = allr.pivot_table(index=["subject", "gen"], columns="model", values="cv_nll")
    win = cvr.idxmin(axis=1).reset_index(name="winner")
    order = ["stim", "action", "bayes", "stim+action", "bayes+action", "win+lose"]
    conf = pd.crosstab(win.gen, win.winner, normalize="index").reindex(index=order, columns=order).fillna(0)
    im = ax[0].imshow(conf.to_numpy(), cmap=matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#ffffff"] + SEQ),
                      vmin=0, vmax=1)
    for i in range(len(order)):
        for j in range(len(order)):
            v = conf.iloc[i, j]
            if v > 0.005:
                ax[0].text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6, color="white" if v > .5 else INK)
    ax[0].set_xticks(range(len(order)), [MODEL_LABEL[m] for m in order], rotation=40, ha="right")
    ax[0].set_yticks(range(len(order)), [MODEL_LABEL[m] for m in order])
    ax[0].set(xlabel="best model (CV) on simulated data", ylabel="generating model", title="Model recovery")
    ax[0].grid(False)
    fig.colorbar(im, ax=ax[0], fraction=0.046)
    rows = []
    for sub in ("all", "first4"):
        g = REC[(REC.subset == sub) & (REC.model == REC.gen)]
        for m, cols in [("action", ["alpha_a", "w_a"]), ("bayes", ["h", "w_b"]), ("win+lose", ["alpha_r", "w_r"]),
                        ("stim+action", ["alpha_s", "w_s"])]:
            for c in cols:
                dd = g[g.model == m][[f"true_{c}", c]].dropna()
                if len(dd) > 8:
                    rows.append({"sub": sub, "p": f"{MODEL_LABEL[m]}: {PARAM_LABEL[c]}", "rho": stats.spearmanr(dd.iloc[:, 0], dd.iloc[:, 1])[0]})
    T = pd.DataFrame(rows).pivot(index="p", columns="sub", values="rho")
    y = np.arange(len(T))
    ax[1].scatter(T["all"], y, color=C[0], s=20, label="all sessions")
    ax[1].scatter(T["first4"], y, color=C[1], s=18, marker="D", label="4 sessions")
    ax[1].set_yticks(y, T.index)
    ax[1].set(xlabel="Spearman ρ (true vs recovered)", xlim=(0, 1), title="Parameter recovery")
    ax[1].legend(loc="lower left")
    fig.tight_layout()
    save(fig, out, "figS1_recovery")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--out", default="figures_v1")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta, wt, F, CV, REC = load(root)
    fig1(root, out, meta, wt, F, CV, REC)
    fig2(root, out, meta, wt, F)
    fig3(root, out, meta)
    fig4(root, out)
    fig5(root, out, wt)
    fig6(root, out, wt, F)
    supp(root, out, REC)
    print("saved:", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()

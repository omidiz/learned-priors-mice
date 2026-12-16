"""Step 11 (revision, neural): reviewer points 2, 4, 6 and the pseudoreplication note.

Reads neural_metrics.csv from 09_neural_prior.py (new version: 200 pseudo-sessions,
session-permutation null, fold-wise behavioural prior, lag-3 + win/lose base model,
within-session split halves). Wild-type mice.

1. Reliability of neural prior encoding, decomposed:
   a. within session (first vs second half of the same recording, same neurons)
   b. between sessions, same Cosmos division / same Beryl region, after removing
      region means, log(#units) and #trials
   c. between sessions, all units (as before, for reference)
2. Which regions encode the prior: mouse-level one-sided tests (mean z over each
   mouse's sessions), BH-FDR; both nulls (model-simulated pseudo-sessions and
   model-free session permutation).
3. Trial-by-trial coupling with the stronger base model: session- and mouse-level,
   by contrast, with and without early movements, effect size in dP(choice) per SD;
   by functional region group (motor / sensory / associative).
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

MOTOR = {"MOp", "MOs", "CP", "ACB", "GPe", "GPi", "SNr", "STN", "SCm", "MRN", "VAL", "VM", "ZI", "PRNr",
         "PRNc", "GRN", "IRN", "PARN", "APN"}
SENSORY = {"VISp", "VISa", "VISam", "VISl", "VISpm", "VISrl", "VISli", "VISpor", "LGd", "LGv", "LP",
           "SSp-bfd", "SSp-ll", "SSp-ul", "SSp-tr", "SSp-n", "SSp-m", "SSs", "AUDp", "AUDd", "AUDv", "MG",
           "VPM", "VPL", "PO", "SCs", "SCsg", "SCop"}
ASSOC = {"CA1", "CA2", "CA3", "DG", "SUB", "ProS", "POST", "PRE", "PL", "ILA", "ACAd", "ACAv", "ORBl", "ORBm",
         "ORBvl", "RSPagl", "RSPd", "RSPv", "TEa", "BLA", "LA", "MD", "CL", "LD"}
RNG = np.random.default_rng(0)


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


def rel(x, y):
    d = pd.concat([x, y], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 8:
        return {"n": len(d)}
    r = stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0]
    bs = [stats.spearmanr(*d.iloc[RNG.integers(0, len(d), len(d))].T.to_numpy())[0] for _ in range(1000)]
    return {"n": len(d), "r": round(float(r), 3), "ci": [round(float(v), 3) for v in np.nanpercentile(bs, [2.5, 97.5])],
            "spearman_brown": round(float(2 * r / (1 + r)), 3) if r > -1 else None}


def residual(df, col, by_region=True):
    X = [np.ones(len(df)), np.log(df.n_units), df.n_trials]
    if by_region:
        X += list(pd.get_dummies(df.region, drop_first=True, dtype=float).T.to_numpy())
    X = np.column_stack(X)
    ok = np.isfinite(df[col].to_numpy())
    beta = np.linalg.lstsq(X[ok], df[col].to_numpy()[ok], rcond=None)[0]
    return df[col] - X @ beta


def between_sessions(df, col):
    """Spearman between a mouse's first two sessions (same region if region-level)."""
    d = df.sort_values("date").groupby(["subject", "region"]).head(2)
    d = d.assign(k=d.groupby(["subject", "region"]).cumcount())
    p = d.pivot_table(index=["subject", "region"], columns="k", values=col).dropna()
    return rel(p[0], p[1])


def mouse_test(z):
    z = pd.Series(z).dropna()
    if len(z) < 5:
        return np.nan, np.nan, len(z)
    return float(z.mean()), float(stats.ttest_1samp(z, 0, alternative="greater").pvalue), len(z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neural-metrics", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(args.meta).set_index("subject")
    M = pd.read_csv(args.neural_metrics)
    M = M[M.subject.isin(meta[meta.group == "wt"].index)].copy()
    R = {"n_sessions": int(M.eid.nunique()), "n_mice": int(M.subject.nunique())}

    # ------------------------------------------------------------ 1. reliability decomposition
    A = M[M.level == "all"].copy()
    C = M[M.level == "cosmos"].copy()
    B = M[M.level == "beryl"].copy()
    rel_out = {"a_within_session_all_units": rel(A.z_prior_h1, A.z_prior_h2),
               "a_within_session_cosmos_pooled": rel(residual(C.assign(z=C.z_prior_h1), "z"),
                                                     residual(C.assign(z=C.z_prior_h2), "z"))}
    for lv, df in (("cosmos", C), ("beryl", B)):
        df = df.assign(z_res=residual(df, "z_prior"))
        rel_out[f"b_between_sessions_same_{lv}_region_resid"] = between_sessions(df, "z_res")
    A = A.assign(z_res=residual(A, "z_prior", by_region=False))
    d = A.sort_values("date").groupby("subject").head(2)
    d = d.assign(k=d.groupby("subject").cumcount()).pivot(index="subject", columns="k", values="z_res").dropna()
    rel_out["c_between_sessions_all_units"] = rel(d[0], d[1])
    R["1_reliability"] = rel_out

    # ------------------------------------------------------------ 2. regions, mouse level, two nulls
    reg = {}
    for lv, df in (("cosmos", C), ("beryl", B)):
        rows = []
        for r, g in df.groupby("region"):
            mz = g.groupby("subject")[["z_prior", "z_prior_perm"]].mean()
            m1, p1, n = mouse_test(mz.z_prior)
            m2, p2, _ = mouse_test(mz.z_prior_perm)
            rows.append({"region": r, "n_mice": n, "mean_z_model_null": m1, "p_model_null": p1,
                         "mean_z_perm_null": m2, "p_perm_null": p2})
        T = pd.DataFrame(rows)
        T = T[T.n_mice >= 5]
        T["q_model_null"], T["q_perm_null"] = bh(T.p_model_null), bh(T.p_perm_null)
        T.sort_values("p_model_null").to_csv(out / f"regions_mouse_level_{lv}.csv", index=False)
        reg[lv] = {"tested": len(T), "q05_model_null": int((T.q_model_null < 0.05).sum()),
                   "q05_perm_null": int((T.q_perm_null < 0.05).sum()),
                   "q05_both": int(((T.q_model_null < 0.05) & (T.q_perm_null < 0.05)).sum())}
        if lv == "beryl":
            reg[lv]["top15"] = T.sort_values("p_model_null").head(15)[
                ["region", "n_mice", "mean_z_model_null", "q_model_null", "q_perm_null"]].round(4).to_dict(orient="records")
    mz = A.groupby("subject")[["z_prior", "z_prior_perm"]].mean()
    reg["all_units_mouse_level"] = {"model_null": mouse_test(mz.z_prior), "perm_null": mouse_test(mz.z_prior_perm)}
    R["2_regions_mouse_level"] = reg

    # ------------------------------------------------------------ 3. coupling with strong base model
    cp = {}
    keys = ["wald_z_low", "wald_z_high", "wz_zero", "wz_low6", "wz_high", "wz_zero_noearly", "wz_low6_noearly",
            "wz_high_noearly", "dP_zero", "dP_low6", "dP_high", "z_couple_low"]
    for name, g in (("all_sessions", A), ("prior_decodable", A[A.p_prior < 0.05])):
        sub = {}
        for k in keys:
            if k not in g:
                continue
            s = g[k].dropna()
            mm = g.groupby("subject")[k].mean().dropna()
            sub[k] = {"sessions_mean": round(float(s.mean()), 4), "sessions_p": float("%.2g" % stats.ttest_1samp(s, 0).pvalue),
                      "mice_n": len(mm), "mice_mean": round(float(mm.mean()), 4),
                      "mice_p": float("%.2g" % stats.ttest_1samp(mm, 0).pvalue)}
        cp[name] = sub
    groups = {}
    for gname, regs in (("motor", MOTOR), ("sensory", SENSORY), ("associative", ASSOC)):
        g = B[B.region.isin(regs)]
        mm = g.groupby("subject").wald_z_low.mean().dropna()
        groups[gname] = {"rows": len(g), "mice": len(mm), "mean": round(float(mm.mean()), 3),
                         "p": float("%.2g" % stats.ttest_1samp(mm, 0).pvalue) if len(mm) > 4 else None}
    gm = {k: B[B.region.isin(v)].groupby("subject").wald_z_low.mean() for k, v in
          (("motor", MOTOR), ("sensory", SENSORY), ("associative", ASSOC))}
    groups["motor_vs_sensory_p"] = float("%.2g" % stats.mannwhitneyu(gm["motor"].dropna(), gm["sensory"].dropna()).pvalue)
    groups["motor_vs_associative_p"] = float("%.2g" % stats.mannwhitneyu(gm["motor"].dropna(),
                                                                          gm["associative"].dropna()).pvalue)
    cp["by_region_group_beryl"] = groups
    R["3_coupling_strong_base"] = cp

    # ------------------------------------------------------------ figure
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    labs = ["within session\n(all units)", "same Cosmos\n(between sess.)", "same Beryl\n(between sess.)",
            "all units\n(between sess.)"]
    vals = [rel_out["a_within_session_all_units"], rel_out["b_between_sessions_same_cosmos_region_resid"],
            rel_out["b_between_sessions_same_beryl_region_resid"], rel_out["c_between_sessions_all_units"]]
    m = [v.get("r", np.nan) for v in vals]
    e = [[v.get("r", 0) - v.get("ci", [0, 0])[0] for v in vals], [v.get("ci", [0, 0])[1] - v.get("r", 0) for v in vals]]
    ax[0].bar(range(4), m, yerr=e, color="#257de0", capsize=4)
    ax[0].set_xticks(range(4), labs, fontsize=7)
    ax[0].axhline(0, color="k", lw=.6)
    ax[0].set(ylabel="Spearman r (95% CI)", title="Reliability of neural prior encoding")
    cats = ["wz_zero", "wz_low6", "wz_high"]
    for i, (nm, g) in enumerate((("all sessions", A), ("prior-decodable", A[A.p_prior < .05]))):
        mm = g.groupby("subject")[cats].mean()
        ax[1].errorbar(np.arange(3) + i * .15, mm.mean(), yerr=1.96 * mm.std() / np.sqrt(len(mm)), fmt="o",
                       capsize=3, label=nm)
    ax[1].axhline(0, color="k", lw=.6)
    ax[1].set_xticks(range(3), ["0%", "6.25%", ">6.25%"])
    ax[1].set(ylabel="mean Wald z per mouse (±95% CI)", title="Coupling, strong base model")
    ax[1].legend(fontsize=7)
    ax[2].bar(range(3), [groups[k]["mean"] for k in ("motor", "sensory", "associative")], color="#f47230")
    ax[2].set_xticks(range(3), ["motor/striatal", "sensory", "associative"])
    ax[2].axhline(0, color="k", lw=.6)
    ax[2].set(ylabel="mean Wald z per mouse", title="Coupling by region group (Beryl)")
    fig.tight_layout()
    fig.savefig(out / "neural_revision.png", dpi=130)

    (out / "summary_neural_revision.json").write_text(json.dumps(R, indent=2, default=str))
    txt = "\n".join(f"{k}: {v}" for k, v in R.items())
    (out / "summary_neural_revision.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()

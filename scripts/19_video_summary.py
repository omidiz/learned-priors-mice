"""Step 12 summary: does the prior signal / its coupling with choice survive movement controls?

Conditions (all units; Cosmos for decoding):
  base     coupling with the strong behavioural base model (step 11)
  move     + pre-stimulus movements (whisker motion energy L/R, pupil, wheel, licks)
           in the choice model
  moveres  movement-related variance regressed out of the neural activity before
           decoding, and movements in the choice model
Session- and mouse-level tests, all sessions and prior-decodable sessions (wild type).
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

COND = {"base": "", "move": "_move", "moveres": "_moveres"}
CATS = ["wz_zero", "wz_low6", "wz_high"]


def test(df, col):
    s = df[col].dropna()
    mm = df.groupby("subject")[col].mean().dropna()
    if len(mm) < 5:
        return {"n": len(mm)}
    return {"sessions_mean": round(float(s.mean()), 3), "sessions_p": float("%.2g" % stats.ttest_1samp(s, 0).pvalue),
            "mice": len(mm), "mice_mean": round(float(mm.mean()), 3),
            "mice_p": float("%.2g" % stats.ttest_1samp(mm, 0).pvalue)}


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
    M = M[M.subject.isin(meta[meta.group == "wt"].index)]
    A = M[M.level == "all"]
    R = {"n_sessions_with_video": int(A.wz_zero_move.notna().sum()), "n_mice": int(A.subject.nunique()),
         "movement_r2_of_neural_activity_median": round(float(A.move_r2_neural.median()), 3)}
    for name, g in (("all_sessions", A), ("prior_decodable", A[A.p_prior < 0.05])):
        sub = {}
        for cond, sfx in COND.items():
            for c in CATS + ["dP_zero", "dP_low6"]:
                col = c + sfx if not c.startswith("dP_") else c + sfx
                if col in g:
                    sub[f"{c}{sfx}"] = test(g, col)
            if f"wald_z_low{sfx}" in g:
                sub[f"wald_z_low{sfx}"] = test(g, f"wald_z_low{sfx}")
        sub["z_prior"] = test(g, "z_prior")
        sub["z_prior_moveres"] = test(g, "z_prior_moveres")
        R[name] = sub
    C = M[M.level == "cosmos"]
    R["cosmos_prior_decoding_mouse_level"] = {
        r: {"z_prior": test(g, "z_prior").get("mice_mean"), "p": test(g, "z_prior").get("mice_p"),
            "z_prior_moveres": test(g, "z_prior_moveres").get("mice_mean"),
            "p_moveres": test(g, "z_prior_moveres").get("mice_p")} for r, g in C.groupby("region")}

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    D = A[A.p_prior < 0.05]
    for i, (cond, sfx) in enumerate(COND.items()):
        mm = D.groupby("subject")[[c + sfx for c in CATS]].mean()
        ax[0].errorbar(np.arange(3) + (i - 1) * 0.15, mm.mean(), yerr=1.96 * mm.std() / np.sqrt(len(mm)), fmt="o",
                       capsize=3, label={"base": "behavioural base", "move": "+ movements in choice model",
                                         "moveres": "+ movements removed from neurons"}[cond])
    ax[0].axhline(0, color="k", lw=.6)
    ax[0].set_xticks(range(3), ["0%", "6.25%", ">6.25%"])
    ax[0].set(ylabel="mean Wald z per mouse (±95% CI)", title=f"Coupling, prior-decodable sessions ({D.subject.nunique()} mice)")
    ax[0].legend(fontsize=7)
    d = A[["z_prior", "z_prior_moveres"]].dropna()
    ax[1].scatter(d.z_prior, d.z_prior_moveres, s=8, alpha=.5)
    lim = [min(d.min()), max(d.max())]
    ax[1].plot(lim, lim, "k--", lw=.6)
    ax[1].set(xlabel="prior decoding z", ylabel="after removing movement variance",
              title=f"Decoding (r = {stats.spearmanr(d.z_prior, d.z_prior_moveres)[0]:.2f})")
    fig.tight_layout()
    fig.savefig(out / "video_control.png", dpi=130)
    (out / "summary_video.json").write_text(json.dumps(R, indent=2, default=str))
    txt = "\n".join(f"{k}: {v}" for k, v in R.items())
    (out / "summary_video.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()

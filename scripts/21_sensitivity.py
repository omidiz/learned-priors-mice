"""Step 13: is the prior-weight / sensory-sensitivity relation robust to how sensitivity is
measured, and to lapses and perseveration? (round-2 review, point 3). Wild-type mice.

Sensitivity measures per mouse (good sessions, biased blocks):
  acc_mid         accuracy at 6.25-12.5% contrast (as before)
  balanced_acc    mean of accuracy on block-congruent and block-incongruent trials at
                  6.25-12.5% (removes the benefit of using the prior)
  slope           psychometric slope: logistic regression of choice on signed contrast
                  (|c| <= 0.25) with block side as covariate
  slope_unbiased  the same slope on the unbiased first ~90 trials only (no prior to use)
Partial Spearman of the win+lose prior weight with each, controlling lapse and
unbiased-trial perseveration (rank residuals).
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from priorspeed import hybrid, models  # noqa: E402


def slope_fit(s, sel):
    d = s[sel & (s.signed_contrast.abs() <= 0.25)]
    if len(d) < 80:
        return np.nan
    X = np.column_stack([np.ones(len(d)), d.signed_contrast, 2 * (d.pLeft - 0.5)])
    _, w = hybrid.logreg(X, d.choice_left.astype(float).to_numpy(), lam=0.1)
    return float(w[1])


def mouse_measures(sess):
    S = pd.concat(sess, ignore_index=True)
    a = S.signed_contrast.abs()
    mid = (a >= 0.0625) & (a <= 0.125)
    blk = S.pLeft != 0.5
    congr = blk & (S.stim_left == (S.pLeft > 0.5))
    return {"acc_mid": S.correct[mid & blk].mean(),
            "balanced_acc": 0.5 * (S.correct[mid & congr].mean() + S.correct[mid & blk & ~congr].mean()),
            "slope": slope_fit(S, blk.to_numpy()), "slope_unbiased": slope_fit(S, (~blk).to_numpy()),
            "lapse": 1 - S.correct[a == 1].mean(), "n_trials": len(S)}


def partial(x, y, covs):
    d = pd.concat([x.rename("x"), y.rename("y")] + [c.rename(f"c{i}") for i, c in enumerate(covs)], axis=1).dropna()
    R = d.rank()
    C = np.column_stack([np.ones(len(R))] + [R[f"c{i}"] for i in range(len(covs))])
    rx = R.x - C @ np.linalg.lstsq(C, R.x, rcond=None)[0]
    ry = R.y - C @ np.linalg.lstsq(C, R.y, rcond=None)[0]
    r, p = stats.pearsonr(rx, ry)
    return {"n": len(d), "rho": round(float(r), 3), "p": float("%.2g" % p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", nargs="+", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--fits", nargs="+", required=True, help="dirs with model_fits (win+lose)")
    ap.add_argument("--revision", required=True, help="results/step09/all (unbiased perseveration)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(args.meta).set_index("subject")
    wt = set(meta[meta.group == "wt"].index)
    T = pd.concat([pd.read_parquet(f) for f in sorted({f for p in args.trials for f in glob.glob(p)})])
    T = T[T.subject.isin(wt)].drop_duplicates(["eid", "trial"])
    rows = []
    for subj, g in T.groupby("subject"):
        sess = []
        for _, raw in g.groupby("eid"):
            s = models.prepare_session(raw)
            d = models.session_descriptives(s)
            if d["n_valid_trials"] >= 300 and d["acc_high_contrast"] >= 0.8 and (s.pLeft != 0.5).sum() > 100:
                sess.append(s)
        if len(sess) >= 2:
            rows.append({"subject": subj, **mouse_measures(sess)})
    M = pd.DataFrame(rows).set_index("subject")
    F = pd.concat([pd.read_csv(f) for d in args.fits for f in glob.glob(f"{d}/model_fits*.csv")])
    wr = F[(F.subset == "all") & (F.model == "win+lose")].drop_duplicates("subject").set_index("subject").w_r
    rev = pd.read_csv(Path(args.revision) / "revision_fits.csv")
    pers = rev[(rev.kind == "unbiased") & (rev.subset == "all")].set_index("subject").w_a
    M = M.join(wr.rename("w_r")).join(pers.rename("perseveration"))
    M.to_csv(out / "sensitivity_measures.csv")
    R = {"n_mice": int(M.w_r.notna().sum())}
    for k in ("acc_mid", "balanced_acc", "slope", "slope_unbiased"):
        d = M[["w_r", k]].dropna()
        r, p = stats.spearmanr(d.w_r, d[k])
        R[k] = {"raw": {"n": len(d), "rho": round(float(r), 3), "p": float("%.2g" % p)},
                "partial_lapse": partial(M.w_r, M[k], [M.lapse]),
                "partial_lapse_perseveration": partial(M.w_r, M[k], [M.lapse, M.perseveration]),
                "partial_lapse_perseveration_ntrials": partial(M.w_r, M[k], [M.lapse, M.perseveration,
                                                                              np.log(M.n_trials)])}
    R["sensitivity_measures_intercorrelation"] = M[["acc_mid", "balanced_acc", "slope", "slope_unbiased"]] \
        .corr(method="spearman").round(2).to_dict()
    (out / "summary_sensitivity.json").write_text(json.dumps(R, indent=2, default=str))
    txt = "\n".join(f"{k}: {v}" for k, v in R.items())
    (out / "summary_sensitivity.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()

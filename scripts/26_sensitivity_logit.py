"""Step 14 (review round 3, point 1): prior weight vs sensory sensitivity without the
mechanical coupling of balanced accuracy.

Balanced accuracy averages P(correct) over block-congruent and -incongruent trials in
probability space; because the sigmoid is concave above 0, a larger prior shift b lowers
[sigma(s+b) + sigma(s-b)]/2 even at fixed sensitivity s. Here sensitivity is measured in
logit / probit space, where +b and -b cancel:

  s_logit       mean over 6.25 and 12.5% of [logit P(c|congruent) + logit P(c|incongruent)]/2,
                after correcting P for the symmetric lapse rate (from 100% contrast)
  s_probit      the same with the probit (d'-like)
  s_model       sensitivity from the win+lose model itself: half the difference of the
                contrast-level coefficients at +-6.25/12.5% (logit units, prior in the model)
  s_unbiased    the same contrast coefficients fitted on the unbiased first ~90 trials
                (no prior to use at all)
  slope_unbiased, balanced_acc   as in step 13 (for comparison)

For each measure: Spearman with the win+lose prior weight (all sessions), partial
(lapse, unbiased-trial perseveration), and CROSS-SPLIT (measure on odd sessions vs
weight on even sessions and vice versa; removes shared estimation error), odd/even
reliability, and the cross-split correlation corrected for both half reliabilities.
Wild-type mice, the same session QC and odd/even split as the model fits.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from priorspeed.parallel import pmap  # noqa: E402  (sets thread env first)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from priorspeed import hybrid, models  # noqa: E402

MID = (0.0625, 0.125)


def _logit(p):
    return np.log(p / (1 - p))


def measures(S: pd.DataFrame, m: hybrid.Mouse, rows: np.ndarray, alphas) -> dict:
    """All sensitivity measures on the trials in `rows` (boolean over the concatenated mouse)."""
    a = np.abs(m.sc)
    blk = m.pL != 0.5
    congr = blk & (m.stim.astype(bool) == (m.pL > 0.5))
    hi = rows & (a == 1)
    lapse = float(np.clip(2 * (1 - m.correct[hi].mean()), 0, 0.3)) if hi.sum() > 20 else np.nan
    out = {"lapse": lapse}
    lo = 0.0 if not np.isfinite(lapse) else lapse
    sl, sp, ba = [], [], []
    for c in MID:
        sel = rows & (a == c)
        pc, pi = m.correct[sel & congr], m.correct[sel & blk & ~congr]
        if len(pc) < 20 or len(pi) < 10:
            continue
        P = np.array([pc.mean(), pi.mean()])
        ba.append(P.mean())
        P = np.clip((P - lo / 2) / (1 - lo), 0.02, 0.98)
        sl.append(_logit(P).mean())
        sp.append(stats.norm.ppf(P).mean())
    out.update({"balanced_acc": np.mean(ba) if ba else np.nan, "s_logit": np.mean(sl) if sl else np.nan,
                "s_probit": np.mean(sp) if sp else np.nan})
    # stimulus side coding: +1 where the stimulus is on the left
    side = np.sign(np.nanmean(np.where(m.stim == 1, m.sc, -m.sc)))

    def level_sens(r, extra=None):
        lv = np.unique(m.sc[r])
        X = (m.sc[r][:, None] == lv[None, :]).astype(float)
        if extra is not None:
            X = np.column_stack([X, extra[r]])
        _, w = hybrid.logreg(X, m.cho[r])
        coef = dict(zip(lv, w[:len(lv)]))
        v = [side * (coef[c] - coef[-c]) / 2 for c in MID if c in coef and -c in coef]
        return (float(np.mean(v)) if v else np.nan), w
    R = np.column_stack([m.delta("r", alphas[0]), m.delta("e", alphas[1])])
    fr = rows & blk
    out["s_model"], w = level_sens(fr, R) if fr.sum() > 200 else (np.nan, None)
    out["w_r_refit"] = float(w[-2]) if w is not None else np.nan
    ub = rows & ~blk
    out["s_unbiased"] = level_sens(ub)[0] if ub.sum() > 150 else np.nan
    # psychometric slope on the unbiased trials (as in step 13)
    d = ub & (a <= 0.25)
    if d.sum() >= 80:
        X = np.column_stack([np.ones(d.sum()), m.sc[d]])
        out["slope_unbiased"] = float(hybrid.logreg(X, m.cho[d], lam=0.1)[1][1])
    else:
        out["slope_unbiased"] = np.nan
    return out


def job(item):
    subj, sessions, alph = item
    prep = []
    for raw in sessions:
        s = models.prepare_session(raw)
        d = models.session_descriptives(s)
        if d["n_valid_trials"] >= 300 and d["acc_high_contrast"] >= 0.8 and (s.pLeft != 0.5).sum() > 100:
            prep.append(s)
    if len(prep) < 2 or subj not in alph:
        return []
    m = hybrid.Mouse(prep)
    S = pd.concat(prep, ignore_index=True)
    rows = []
    subsets = {"all": np.ones(len(m.sc), bool)}
    if m.n_sess >= 4:
        subsets.update({"h1": m.sid % 2 == 0, "h2": m.sid % 2 == 1})
    for name, r in subsets.items():
        a = alph[subj].get(name, alph[subj]["all"])
        rows.append({"subject": subj, "subset": name, "n_sessions": m.n_sess, **measures(S, m, r, a)})
    return rows


def spear(x, y):
    d = pd.concat([x, y], axis=1).dropna()
    if len(d) < 10:
        return {"n": len(d)}
    r, p = stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])
    return {"n": len(d), "rho": round(float(r), 3), "p": float("%.2g" % p)}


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
    ap.add_argument("--trials", nargs="+", default=[])
    ap.add_argument("--measures", default=None,
                    help="existing sensitivity_logit_measures.csv: skip the per-mouse step, recompute the summary")
    ap.add_argument("--meta", required=True)
    ap.add_argument("--fits", required=True, help="dir with model_fits.csv (win+lose, all/h1/h2)")
    ap.add_argument("--revision", required=True, help="results/step09/all (unbiased perseveration)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(args.meta).set_index("subject")
    wt = set(meta[meta.group == "wt"].index)
    F = pd.read_csv(Path(args.fits) / "model_fits.csv")
    F = F[F.model == "win+lose"]
    alph = {}
    for _, r in F.iterrows():
        alph.setdefault(r.subject, {})[r.subset] = (r.alpha_r, r.alpha_e)
    W = F.pivot_table(index="subject", columns="subset", values="w_r")
    if args.measures:
        D = pd.read_csv(args.measures)
    else:
        T = pd.concat([pd.read_parquet(f) for f in sorted({f for p in args.trials for f in glob.glob(p)})])
        T = T[T.subject.isin(wt)].drop_duplicates(["eid", "trial"])
        order = T.groupby("eid")[["subject", "date", "number"]].first().sort_values(["subject", "date", "number"])
        by_eid = dict(tuple(T.groupby("eid")))
        items = [(s, [by_eid[e] for e in g.index], alph) for s, g in order.groupby("subject", sort=True)]
        res = pmap(job, items, desc="sensitivity (logit)")
        D = pd.DataFrame([r for x in res for r in x])
        D.to_csv(out / "sensitivity_logit_measures.csv", index=False)

    rev = pd.read_csv(Path(args.revision) / "revision_fits.csv")
    pers = rev[(rev.kind == "unbiased") & (rev.subset == "all")].set_index("subject").w_a.rename("pers")
    A = D[D.subset == "all"].set_index("subject").join(W["all"].rename("w_r")).join(pers)
    H1 = D[D.subset == "h1"].set_index("subject")
    H2 = D[D.subset == "h2"].set_index("subject")
    R = {"n_mice": int(A.w_r.notna().sum()), "n_mice_halves": int(len(H1))}
    meas = ["s_logit", "s_probit", "s_model", "s_unbiased", "slope_unbiased", "balanced_acc"]
    # half-to-half reliability of w_r in the wild-type mice with sensitivity halves (the cross-split sample)
    Wh = W.loc[W.index.isin(H1.index), ["h1", "h2"]].dropna()
    rel_w_all = stats.spearmanr(Wh.h1, Wh.h2)[0]
    R["reliability_w_r_half"] = round(float(rel_w_all), 3)
    for k in meas:
        e = {"raw": spear(A.w_r, A[k]),
             "partial_lapse_perseveration": partial(A.w_r, A[k], [A.lapse, A.pers])}
        c1 = spear(H1[k], W["h2"])
        c2 = spear(H2[k], W["h1"])
        e["cross_split"] = {"sens_odd_vs_w_even": c1, "sens_even_vs_w_odd": c2}
        hh = pd.concat([H1[k].rename("a"), H2[k].rename("b")], axis=1).dropna()
        rel = float(stats.spearmanr(hh.a, hh.b)[0]) if len(hh) > 10 else np.nan
        # reliabilities for the correction on exactly the mice of the cross-split correlations
        cc = pd.concat([H1[k].rename("a"), H2[k].rename("b"), W.h1.rename("w1"), W.h2.rename("w2")], axis=1).dropna()
        rel_c = float(stats.spearmanr(cc.a, cc.b)[0]) if len(cc) > 10 else np.nan
        rel_w = float(stats.spearmanr(cc.w1, cc.w2)[0]) if len(cc) > 10 else np.nan
        e["reliability_half"] = round(rel, 3)
        e["reliability_spearman_brown"] = round(2 * rel / (1 + rel), 3) if np.isfinite(rel) else None
        if "rho" in c1 and "rho" in c2 and rel > 0 and rel_w > 0:
            rc = (c1["rho"] + c2["rho"]) / 2
            e["cross_split_mean_rho"] = round(rc, 3)
            e["cross_split_disattenuated"] = round(rc / np.sqrt(rel_c * rel_w), 3)
            e["n_cross_split"] = int(len(cc))
        R[k] = e
    # the mechanical artefact itself: balanced accuracy vs s_logit residual relation with w_r
    d = A[["balanced_acc", "s_logit", "w_r"]].dropna()
    R["balanced_acc_given_s_logit_vs_w_r"] = partial(d.w_r, d.balanced_acc, [d.s_logit])
    R["intercorrelation"] = A[meas].corr(method="spearman").round(2).to_dict()
    (out / "summary_sensitivity_logit.json").write_text(json.dumps(R, indent=2, default=str))
    txt = "\n".join(f"{k}: {v}" for k, v in R.items())
    (out / "summary_sensitivity_logit.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()

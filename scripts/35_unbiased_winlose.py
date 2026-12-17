"""Step 16 (supervisor review, point 1): is the win+lose prior weight specific to the
hidden blocks, or a general reliance on recent outcomes that is present without them?

Per mouse with >= 2 good sessions (the session QC of the model fits):
  - win+lose fitted with the likelihood on the unbiased first ~90 trials of each
    session only (p = 0.5, no hidden block); the choice traces are the same as in
    the main fit (updated on every trial, reset at session start). Also on odd and
    even sessions (>= 4 sessions) for the reliability of the unbiased estimate.
  - win+lose fitted on the first 90 biased trials of each session (trials just after
    the unbiased period): a control with about the same number of trials, so a
    difference between the unbiased and biased weights is not a trial-count effect.
  - win-stay / lose-shift on low-contrast trials (|c| <= 6.25%) and on 0% trials,
    separately for unbiased and biased trials (previous trial in the same session).
The biased-trial fit over all trials is read from results/step03/winlose.

Summary (wild-type mice; sensitivity from results/step14/sensitivity_logit):
  paired comparison unbiased vs biased parameters; correlation of the unbiased and
  biased w_r; reliability of the unbiased w_r; relation of the unbiased w_r to
  sensitivity (raw, cross-split odd/even); partial relation of the biased w_r to
  sensitivity controlling for the unbiased w_r; win-stay / lose-shift indices.

Outputs (--out): unbiased_winlose_fits.csv, wsls.csv, summary_unbiased_winlose.{json,txt}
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

N_MATCH = 90  # biased trials per session in the trial-count control
KEYS = ["alpha_r", "w_r", "alpha_e", "w_e"]


def wsls(m: hybrid.Mouse, sel: np.ndarray) -> dict:
    """Win-stay and lose-shift on the trials in `sel` (previous trial in the same session)."""
    prev = np.r_[False, m.sid[1:] == m.sid[:-1]]
    s = sel & prev
    idx = np.where(s)[0]
    stay = m.cho[idx] == m.cho[idx - 1]
    win = m.correct[idx - 1]
    return {"n": int(len(idx)),
            "win_stay": float(stay[win].mean()) if win.sum() >= 10 else np.nan,
            "lose_shift": float(1 - stay[~win].mean()) if (~win).sum() >= 10 else np.nan}


def job(item):
    subj, sessions = item
    prep = []
    for raw in sessions:
        s = models.prepare_session(raw)
        d = models.session_descriptives(s)
        if d["n_valid_trials"] >= 300 and d["acc_high_contrast"] >= 0.8 and (s.pLeft != 0.5).sum() > 100:
            prep.append(s)
    if len(prep) < 2:
        return [], []
    m = hybrid.Mouse(prep)
    unb = m.pL == 0.5
    blk = ~unb
    # first N_MATCH biased trials of each session
    first_b = np.zeros(len(m.sc), bool)
    for a, b in zip(m.bounds[:-1], m.bounds[1:]):
        i = np.where(blk[a:b])[0][:N_MATCH] + a
        first_b[i] = True
    subsets = {"all": np.ones(len(m.sc), bool)}
    if m.n_sess >= 4:
        subsets.update({"h1": m.sid % 2 == 0, "h2": m.sid % 2 == 1})
    fits = []
    for name, r in subsets.items():
        for kind, rows in (("unbiased", unb), ("biased_first90", first_b)):
            if (rows & r).sum() < 150:
                continue
            f = hybrid.fit_model(m, "win+lose", rows & r)
            fits.append({"subject": subj, "subset": name, "kind": kind, "n_sessions": m.n_sess,
                         "n": f["n"], "nll": f["nll"], **{k: f[k] for k in KEYS}})
    a = np.abs(m.sc)
    out = []
    for lab, lev in (("low", a <= 0.0625), ("zero", a == 0)):
        for kind, rows in (("unbiased", unb), ("biased", blk), ("biased_first90", first_b)):
            out.append({"subject": subj, "contrast": lab, "kind": kind, **wsls(m, rows & lev)})
    return fits, out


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


def paired(x, y):
    d = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    if len(d) < 10:
        return {"n": len(d)}
    w = stats.wilcoxon(d.x, d.y)
    return {"n": len(d), "median_x": round(float(d.x.median()), 3), "median_y": round(float(d.y.median()), 3),
            "median_diff": round(float((d.x - d.y).median()), 3), "frac_x_gt_y": round(float((d.x > d.y).mean()), 3),
            "p_wilcoxon": float("%.2g" % w.pvalue)}


def reliability(a, b):
    d = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    if len(d) < 10:
        return {"n": len(d)}
    r = float(stats.spearmanr(d.a, d.b)[0])
    return {"n": len(d), "half": round(r, 3), "spearman_brown": round(2 * r / (1 + r), 3) if r > -1 else None}


def summarise(F, W, S, meta, out):
    wt = set(meta[meta.group == "wt"].index)
    F = F[F.subject.isin(wt)]
    W = W[W.subject.isin(wt)]
    B = pd.read_csv(Path(args_fits) / "model_fits.csv")
    B = B[(B.model == "win+lose") & B.subject.isin(wt)]

    def piv(D, kind=None):
        D = D if kind is None else D[D.kind == kind]
        return {k: D.pivot_table(index="subject", columns="subset", values=k) for k in KEYS}
    U, M, Bp = piv(F, "unbiased"), piv(F, "biased_first90"), piv(B)
    keep = U["w_r"]["all"].dropna().index  # every comparison on the mice with an unbiased fit
    Bp = {k: v.reindex(keep) for k, v in Bp.items()}
    S = S[S.subject.isin(keep)]
    Sa = S[S.subset == "all"].set_index("subject")
    Sh1, Sh2 = S[S.subset == "h1"].set_index("subject"), S[S.subset == "h2"].set_index("subject")
    R = {"n_mice_unbiased_fit": int(U["w_r"]["all"].notna().sum()),
         "n_mice_halves": int(U["w_r"].get("h2", pd.Series(dtype=float)).notna().sum())}
    # A. parameters: unbiased vs biased (all trials) and vs the trial-count control
    R["A_unbiased_vs_biased"] = {k: paired(U[k]["all"], Bp[k]["all"]) for k in KEYS}
    R["A_unbiased_vs_biased_first90"] = {k: paired(U[k]["all"], M[k]["all"]) for k in KEYS}
    R["A_medians"] = {lab: {k: round(float(D[k]["all"].median()), 3) for k in KEYS}
                      for lab, D in (("unbiased", U), ("biased_first90", M), ("biased_all", Bp))}
    # B. same trait? correlation across mice, and reliability of each estimate
    R["B_rho_unbiased_biased"] = {k: spear(U[k]["all"], Bp[k]["all"]) for k in KEYS}
    R["B_rho_first90_biased"] = {k: spear(M[k]["all"], Bp[k]["all"]) for k in KEYS}
    R["B_reliability"] = {lab: {k: reliability(D[k].get("h1"), D[k].get("h2")) for k in ("w_r", "w_e")}
                          for lab, D in (("unbiased", U), ("biased_first90", M), ("biased_all", Bp))}
    # cross-split: unbiased on one half vs biased on the other
    R["B_cross_split_unbiased_vs_biased_w_r"] = {"odd_vs_even": spear(U["w_r"].get("h1"), Bp["w_r"].get("h2")),
                                                 "even_vs_odd": spear(U["w_r"].get("h2"), Bp["w_r"].get("h1"))}
    # C. sensitivity
    C = {}
    for sk in ("s_logit", "s_model", "s_unbiased"):
        e = {"unbiased_w_r_raw": spear(U["w_r"]["all"], Sa[sk]),
             "first90_w_r_raw": spear(M["w_r"]["all"], Sa[sk]),
             "biased_w_r_raw": spear(Bp["w_r"]["all"], Sa[sk]),
             "biased_w_r_partial_unbiased_w_r": partial(Bp["w_r"]["all"], Sa[sk], [U["w_r"]["all"]]),
             "biased_w_r_partial_unbiased_w_r_w_e": partial(Bp["w_r"]["all"], Sa[sk],
                                                            [U["w_r"]["all"], U["w_e"]["all"]]),
             "unbiased_w_r_partial_biased_w_r": partial(U["w_r"]["all"], Sa[sk], [Bp["w_r"]["all"]])}
        if "h1" in U["w_r"]:
            e["unbiased_w_r_cross_split"] = {"sens_odd_vs_w_even": spear(Sh1[sk], U["w_r"]["h2"]),
                                             "sens_even_vs_w_odd": spear(Sh2[sk], U["w_r"]["h1"])}
        C[sk] = e
    R["C_sensitivity"] = C
    # D. win-stay / lose-shift
    D = {}
    for lab in ("low", "zero"):
        Wl = W[W.contrast == lab]
        ws = Wl.pivot_table(index="subject", columns="kind", values="win_stay")
        ls = Wl.pivot_table(index="subject", columns="kind", values="lose_shift")
        D[lab] = {"win_stay_unbiased_vs_biased": paired(ws["unbiased"], ws["biased"]),
                  "lose_shift_unbiased_vs_biased": paired(ls["unbiased"], ls["biased"]),
                  "win_stay_unbiased_vs_first90": paired(ws["unbiased"], ws["biased_first90"]),
                  "win_stay_unbiased_vs_s_logit": spear(ws["unbiased"], Sa["s_logit"]),
                  "lose_shift_unbiased_vs_s_logit": spear(ls["unbiased"], Sa["s_logit"]),
                  "win_stay_biased_vs_s_logit": spear(ws["biased"], Sa["s_logit"]),
                  "win_stay_unbiased_vs_unbiased_w_r": spear(ws["unbiased"], U["w_r"]["all"]),
                  "win_stay_biased_vs_biased_w_r": spear(ws["biased"], Bp["w_r"]["all"])}
    R["D_win_stay_lose_shift"] = D
    (out / "summary_unbiased_winlose.json").write_text(json.dumps(R, indent=2, default=str))
    txt = "\n".join(f"{k}: {json.dumps(v, default=str)}" for k, v in R.items())
    (out / "summary_unbiased_winlose.txt").write_text(txt)
    print(txt)


def main():
    global args_fits
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", nargs="+", help="trial parquet files (omit with --summary-only)")
    ap.add_argument("--meta", required=True)
    ap.add_argument("--fits", default="results/step03/winlose", help="dir with the main win+lose model_fits.csv")
    ap.add_argument("--sens", default="results/step14/sensitivity_logit/sensitivity_logit_measures.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    args_fits = args.fits
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(args.meta).set_index("subject")
    if not args.summary_only:
        T = pd.concat([pd.read_parquet(f) for f in sorted({f for p in args.trials for f in glob.glob(p)})])
        T = T.drop_duplicates(["eid", "trial"])
        order = T.groupby("eid")[["subject", "date", "number"]].first().sort_values(["subject", "date", "number"])
        by_eid = dict(tuple(T.groupby("eid")))
        items = [(s, [by_eid[e] for e in g.index]) for s, g in order.groupby("subject", sort=True)]
        items.sort(key=lambda it: -sum(len(x) for x in it[1]))
        res = pmap(job, items, desc="unbiased win+lose")
        pd.DataFrame([r for x in res for r in x[0]]).to_csv(out / "unbiased_winlose_fits.csv", index=False)
        pd.DataFrame([r for x in res for r in x[1]]).to_csv(out / "wsls.csv", index=False)
    F = pd.read_csv(out / "unbiased_winlose_fits.csv")
    W = pd.read_csv(out / "wsls.csv")
    S = pd.read_csv(args.sens)
    summarise(F, W, S, meta, out)


args_fits = "results/step03/winlose"

if __name__ == "__main__":
    main()

"""Step 09 (revision, behaviour): answers reviewer points 1, 3, 7 and 8. One job per mouse.

Per wild-type-or-other mouse with >= 4 good sessions:
  A. Noise ceiling: choices are simulated from the mouse's own all-session fit with
     parameters held FIXED across sessions (a perfectly stable trait), on its own
     trial sequence; the model is refitted on odd and even sessions. The split-half
     reliability of these refits across mice is the reliability ceiling set by
     estimation noise alone (REPS simulations per mouse).
  B. Unbiased trials (first ~90 trials of each session, p = 0.5, no hidden block):
     choice-history (perseveration) weight and rate fitted on those trials only,
     on all sessions and on each half.
  C. Covariates per subset: lapse (errors at 100% contrast), sensitivity (accuracy at
     6.25-12.5%), median RT, fraction of disengaged trials (rolling high-contrast
     accuracy < 0.7), number of trials.
  D. Early vs late sessions (first vs second half by date): temporal stability.
  E. Bayes model with a continuous hazard rate (all, halves).

Outputs: revision_fits.csv (long format), revision_cov.csv.
"""
import argparse
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from priorspeed.parallel import n_cores, pmap, shard  # noqa: E402  (sets thread env first)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from priorspeed import hybrid, models  # noqa: E402

MIN_VALID_TRIALS, MIN_ACC_HIGH = 300, 0.80
PRIMARY = ("action", "bayes", "win+lose", "bayes+action")
REPS = 2


def covariates(m: hybrid.Mouse, sel: np.ndarray, rt: np.ndarray) -> dict:
    a = np.abs(m.sc)
    full = sel & (a == 1)
    mid = sel & (a >= 0.0625) & (a <= 0.125)
    hi = (a >= 0.5).astype(float)
    corr = m.correct.astype(float)
    # disengagement proxy: rolling accuracy over the last 10 high-contrast trials < 0.7
    dis = np.zeros(len(a), bool)
    for s0, s1 in zip(m.bounds[:-1], m.bounds[1:]):
        idx = np.where(hi[s0:s1] > 0)[0] + s0
        if len(idx) >= 10:
            roll = pd.Series(corr[idx]).rolling(10).mean().to_numpy()
            bad = idx[np.nan_to_num(roll, nan=1) < 0.7]
            dis[bad] = True
    return {"lapse": 1 - corr[full].mean() if full.any() else np.nan,
            "sensitivity": corr[mid].mean() if mid.any() else np.nan,
            "median_rt": float(np.nanmedian(rt[sel])) if np.isfinite(rt[sel]).any() else np.nan,
            "frac_disengaged": float(dis[sel].mean()), "n_trials": int(sel.sum())}


def row(f, **k):
    return {**k, **{a: b for a, b in f.items() if not a.startswith("_")}}


def job(item):
    idx, subject, sessions, last_n = item
    prepared = []
    for eid, raw in sessions:
        s = models.prepare_session(raw)
        d = models.session_descriptives(s)
        if (d["n_valid_trials"] >= MIN_VALID_TRIALS and d["acc_high_contrast"] >= MIN_ACC_HIGH
                and (s.pLeft != 0.5).sum() > 100):
            prepared.append(s)
    if last_n:
        prepared = prepared[-last_n:]
    if len(prepared) < 4:
        return [], []
    m = hybrid.Mouse(prepared)
    rt = np.concatenate([s.rt.to_numpy() if "rt" in s else np.full(len(s), np.nan) for s in prepared])
    n = m.n_sess
    subsets = {"all": np.ones(len(m.cho), bool), "h1": m.sid % 2 == 0, "h2": m.sid % 2 == 1,
               "early": m.sid < n // 2, "late": m.sid >= n - n // 2}
    biased = m.fit_rows
    unb = m.pL == 0.5
    fits, cov = [], []
    for name, sel in subsets.items():
        cov.append({"subject": subject, "subset": name, **covariates(m, sel, rt)})
    # B. unbiased-trial perseveration (choice history without any hidden block)
    for name in ("all", "h1", "h2"):
        f = hybrid.fit_model(m, "action", unb & subsets[name])
        fits.append(row(f, subject=subject, kind="unbiased", subset=name, rep=0))
    # D. early / late on the primary models; E. continuous h
    for name in ("early", "late"):
        for model in PRIMARY:
            fits.append(row(hybrid.fit_model(m, model, biased & subsets[name]), subject=subject,
                            kind="real", subset=name, rep=0))
    for name in ("all", "h1", "h2"):
        fits.append(row(hybrid.fit_bayes_continuous(m, biased & subsets[name]), subject=subject,
                        kind="real", subset=name, rep=0))
    # A. noise ceiling
    rng = np.random.default_rng(10_000 + idx)
    for model in PRIMARY:
        full = hybrid.fit_model(m, model, biased)
        fits.append(row(full, subject=subject, kind="real", subset="all", rep=0))
        for rep in range(REPS):
            sim = m.with_choices(hybrid.simulate(m, full, rng))
            for name in ("h1", "h2"):
                fits.append(row(hybrid.fit_model(sim, model, sim.fit_rows & subsets[name]), subject=subject,
                                kind="ceiling", subset=name, rep=rep))
    return fits, cov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", nargs="+", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--max-subjects", type=int, default=None)
    ap.add_argument("--last-n", type=int, default=None, help="use only the last N good sessions per mouse")
    args = ap.parse_args()
    files = sorted({f for pat in args.trials for f in glob.glob(pat)})
    T = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).drop_duplicates(["eid", "trial"])
    order = T.groupby("eid")[["subject", "date", "number"]].first().sort_values(["subject", "date", "number"])
    by_eid = dict(tuple(T.groupby("eid")))
    items = [(i, s, [(e, by_eid[e]) for e in g.index], args.last_n)
             for i, (s, g) in enumerate(order.groupby("subject"))]
    items = shard(items, args.shard, args.n_shards)
    if args.max_subjects:
        items = items[: args.max_subjects]
    items.sort(key=lambda it: -sum(len(x[1]) for x in it[2]))
    print(f"{len(items)} mice; {n_cores()} cores", flush=True)
    res = pmap(job, items, desc="revision fits")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "" if args.n_shards == 1 else f"_shard{args.shard}"
    pd.DataFrame([r for x in res for r in x[0]]).to_csv(out / f"revision_fits{tag}.csv", index=False)
    pd.DataFrame([r for x in res for r in x[1]]).to_csv(out / f"revision_cov{tag}.csv", index=False)
    print("saved to", out)


if __name__ == "__main__":
    main()

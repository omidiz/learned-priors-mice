"""Step 2 (models): fit the full model family per mouse, with cross-validation,
split halves and parameter/model recovery. CPU-bound: one process per core.

Per mouse (sessions passing QC, date order):
  * every model in hybrid.MODELS fitted on all sessions and on odd/even halves
  * session-wise 5-fold cross-validated NLL of every model (mice with >= 2 sessions)
  * recovery (mice with >= 4 sessions): choices are simulated from one generating
    model (assigned round-robin) with the mouse's own fitted parameters and trial
    sequence, then every model is refitted (model recovery) and the generating
    model is refitted on all and on the first 4 sessions (parameter recovery).

Outputs (in --out): model_fits.csv, model_cv.csv, recovery.csv, mouse_info.csv

Example (Kaggle):
    python scripts/04_fit_models.py --trials /kaggle/working/data/all_trials.parquet \
        --out /kaggle/working/results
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

MIN_VALID_TRIALS = 300
MIN_ACC_HIGH = 0.80
GEN_MODELS = ("stim", "action", "bayes", "stim+action", "bayes+action", "win+lose")
PARAMS = ("alpha_s", "alpha_a", "alpha_r", "alpha_e", "h", "w_s", "w_a", "w_b", "w_r", "w_e")


def _row(fit, **extra):
    return {**extra, **{k: v for k, v in fit.items() if not k.startswith("_")}}


def fit_all_models(m, subject, subsets, model_list, do_cv=True):
    fits, cvs, full = [], [], {}
    for model in model_list:
        for sub, rows in subsets.items():
            f = hybrid.fit_model(m, model, rows)
            if sub == "all":
                full[model] = f
            fits.append(_row(f, subject=subject, subset=sub))
        if do_cv and m.n_sess >= 2:
            tot, n = 0.0, 0
            for tr, te in hybrid.cv_folds(m):
                f = hybrid.fit_model(m, model, tr)
                tot += hybrid.test_nll(m, f, te)
                n += int(te.sum())
            cvs.append({"subject": subject, "model": model, "cv_nll": tot, "n_test": n})
    return fits, cvs, full


def job(item):
    idx, subject, sessions, recovery, model_list, max_sessions = item
    prepared, desc = [], []
    for eid, meta, raw in sessions:
        s = models.prepare_session(raw)
        d = models.session_descriptives(s)
        if (d["n_valid_trials"] >= MIN_VALID_TRIALS and d["acc_high_contrast"] >= MIN_ACC_HIGH
                and (s.pLeft != 0.5).sum() > 100):
            prepared.append(s)
            desc.append(d)
    meta = sessions[0][1]
    info = {"subject": subject, "lab": meta["lab"], "bwm_subject": meta["bwm_subject"],
            "n_sessions_total": len(sessions), "n_sessions_included": len(prepared)}
    if max_sessions:  # positive: first N good sessions; negative: last N
        sl = slice(None, max_sessions) if max_sessions > 0 else slice(max_sessions, None)
        prepared, desc = prepared[sl], desc[sl]
        info["n_sessions_used"] = len(prepared)
    if not prepared:
        return [], [], [], info
    info.update(pd.DataFrame(desc).mean().add_prefix("mean_").to_dict())

    m = hybrid.Mouse(prepared)
    subsets = {"all": m.fit_rows}
    if m.n_sess >= 4:
        subsets["h1"] = m.fit_rows & (m.sid % 2 == 0)
        subsets["h2"] = m.fit_rows & (m.sid % 2 == 1)
    fits, cvs, full = fit_all_models(m, subject, subsets, model_list)

    rec = []
    gens = [g for g in GEN_MODELS if g in model_list]
    if recovery and gens and m.n_sess >= 4:
        gen = gens[idx % len(gens)]
        rng = np.random.default_rng(1000 + idx)
        sim = m.with_choices(hybrid.simulate(m, full[gen], rng))
        true = {f"true_{k}": full[gen].get(k, np.nan) for k in PARAMS}
        sfits, scvs, _ = fit_all_models(sim, subject, {"all": sim.fit_rows}, model_list)
        cvd = {c["model"]: c["cv_nll"] for c in scvs}
        for f in sfits:
            rec.append({**f, "gen": gen, "cv_nll": cvd.get(f["model"]), **true})
        f4 = hybrid.fit_model(sim, gen, sim.fit_rows & (sim.sid < 4))
        rec.append(_row(f4, subject=subject, subset="first4", gen=gen, **true))
    return fits, cvs, rec, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", nargs="+", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--no-recovery", action="store_true")
    ap.add_argument("--models", nargs="+", default=list(hybrid.MODELS), choices=hybrid.MODELS)
    ap.add_argument("--max-sessions", type=int, default=None,
                    help="use only each mouse's first N good sessions (equalises data per mouse)")
    ap.add_argument("--take", choices=("first", "last"), default="first",
                    help="with --max-sessions: take the first or the last N sessions")
    ap.add_argument("--max-subjects", type=int, default=None, help="for quick tests")
    args = ap.parse_args()

    files = sorted({f for pat in args.trials for f in glob.glob(pat)})
    T = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).drop_duplicates(["eid", "trial"])
    print(f"{len(T)} trials, {T.eid.nunique()} sessions, {T.subject.nunique()} mice; {n_cores()} cores")

    meta_cols = ["lab", "date", "number", "task", "bwm_subject"]
    order = T.groupby("eid")[["subject", "date", "number"]].first().sort_values(["subject", "date", "number"])
    by_eid = dict(tuple(T.groupby("eid")))
    items = []
    for i, (subject, g) in enumerate(order.groupby("subject", sort=True)):
        items.append((i, subject, [(e, by_eid[e].iloc[0][meta_cols].to_dict(), by_eid[e]) for e in g.index],
                      not args.no_recovery, tuple(args.models),
                      (args.max_sessions if args.take == "first" else -args.max_sessions)
                      if args.max_sessions else None))
    items = shard(items, args.shard, args.n_shards)
    if args.max_subjects:
        items = items[: args.max_subjects]
    items.sort(key=lambda it: -sum(len(s[2]) for s in it[2]))  # biggest first

    res = pmap(job, items, n_jobs=args.n_jobs, desc="fitting model family")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "" if args.n_shards == 1 else f"_shard{args.shard}"
    for k, name in enumerate(("model_fits", "model_cv", "recovery")):
        rows = [r for x in res for r in x[k]]
        pd.DataFrame(rows).to_csv(out / f"{name}{tag}.csv", index=False)
    pd.DataFrame([x[3] for x in res]).to_csv(out / f"mouse_info{tag}.csv", index=False)
    print("saved to", out)


if __name__ == "__main__":
    main()
